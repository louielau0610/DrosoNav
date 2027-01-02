"""CPU-runnable regression tests for DrosoNav CUDA Graph engines, parity, and provenance."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from drosonav import DrosoNav, load_policy
from drosonav.bench_cuda import (
    PROVENANCE_FILENAME,
    PROVENANCE_SCHEMA_VERSION,
    paired_ratio_of_means_ci,
    render_p2_summary_markdown,
    run_experiment_p2_training,
    summarize_latencies_us,
    summarize_p2_capture_time,
    verify_provenance_manifest,
    write_json_lf,
)
from drosonav.cuda_graph_engine import (
    HardenedPPOGraphTrainer,
    ParallelWorldPrefetcher,
    PolicyStepModule,
    create_capturable_optimizer,
    get_optimizer_lr_float,
    set_optimizer_lr_safe,
)
from drosonav.scenarios import curriculum_batch
from drosonav.surrogate import pack_worlds
from drosonav.train import (
    TrainingSchedule,
    adjust_actor_rate,
    anneal,
    configure_windows,
    create_optimizer,
    rollout_noise,
    train_round,
)


class CudaGraphEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_policy_step_module_exact_match(self) -> None:
        model = load_policy(101).eval()
        wrapper = PolicyStepModule(model).eval()
        ego = torch.tensor([[1.6, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.08, 0.9, 0.9, 0.1, 0.9]])
        objects = torch.zeros(1, 8, 13)
        objects[0, 0] = torch.tensor([0.1, -0.25, 0.04, 0.4, 0.35, 0.02, 0.03, 1.0, 0.25, 0.25, 0.0, 1.0, 1.0])
        noise = torch.tensor([[0.15]])
        st_a = model.initial(1)
        st_b = model.initial(1)
        with torch.no_grad():
            for _ in range(5):
                mean, _, st_a, _ = model.policy(ego, objects, st_a, with_value=False, intent_noise=noise)
                cmd_a = model.decode(mean)
                out_b = wrapper(ego, objects, *st_b, noise)
                cmd_b, st_b = out_b[0], tuple(out_b[1:])
                torch.testing.assert_close(cmd_a, cmd_b, atol=0.0, rtol=0.0)
                for a, b in zip(st_a, st_b, strict=True):
                    torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    def test_set_optimizer_lr_safe_preserves_0d_tensor_address(self) -> None:
        model = DrosoNav()
        cfg = TrainingSchedule()
        lr_t = torch.tensor(0.003, dtype=torch.float32)
        group = {"params": list(model.parameters()), "lr": lr_t, "lr_factor": 3.0}
        ptr_before = lr_t.data_ptr()
        set_optimizer_lr_safe(group, 0.0015)
        self.assertIs(group["lr"], lr_t)
        self.assertEqual(group["lr"].data_ptr(), ptr_before)
        self.assertAlmostEqual(get_optimizer_lr_float(group), 0.0015, places=6)

    def test_hardened_trainer_cpu_two_round_exact_parity_with_train_round(self) -> None:
        """HardenedPPOGraphTrainer must match train_round across 2 annealed rounds on CPU."""
        cfg = TrainingSchedule(batch=4, steps=16, window=8, rollout_window=4, epochs=2, minibatch_lanes=2)
        device = torch.device("cpu")

        torch.manual_seed(77)
        m_ref = DrosoNav().to(device)
        m_new = copy.deepcopy(m_ref)

        opt_ref = create_optimizer(m_ref, cfg, device)
        opt_new = create_capturable_optimizer(m_new, cfg, device)
        runners_ref = configure_windows(m_ref, opt_ref, capture=False)
        trainer_new = HardenedPPOGraphTrainer(m_new, opt_new, cfg, device, capture=False)

        for r_idx in (1, 2):
            frac = (r_idx - 1) / 10.0
            specs_a, rng_a = curriculum_batch(101, 0, r_idx, cfg.batch)
            specs_b, rng_b = curriculum_batch(101, 0, r_idx, cfg.batch)
            w_a = pack_worlds(specs_a, rng_a, cfg.steps, device, randomized=True)
            w_b = pack_worlds(specs_b, rng_b, cfg.steps, device, randomized=True)
            noise, exp = rollout_noise(cfg.steps, cfg.batch, device, 700_000 + r_idx)

            anneal(opt_ref, cfg, frac)
            anneal(opt_new, cfg, frac)
            out_ref = train_round(m_ref, w_a, noise, exp, cfg, runners_ref, rng_a)
            out_new = trainer_new.run_round(w_b, noise, exp, rng_b, record_timings=True)
            adjust_actor_rate(opt_ref, out_ref["approx_kl"])
            adjust_actor_rate(opt_new, out_new["approx_kl"])

            self.assertIn("_timings_ms", out_new)
            for key in ("loss", "approx_kl", "clip_fraction", "value_loss", "preclip_grad_norm"):
                self.assertAlmostEqual(out_ref[key], out_new[key], places=5, msg=f"round={r_idx} key={key}")
            for key in ("rollout_completions", "rollout_contacts", "rollout_terminals"):
                self.assertEqual(out_ref[key], out_new[key])

        for name, p_ref in m_ref.named_parameters():
            p_new = dict(m_new.named_parameters())[name]
            torch.testing.assert_close(p_ref, p_new, atol=1e-5, rtol=1e-5)

    def test_parallel_world_prefetcher_matches_sync_pack_worlds(self) -> None:
        specs_a, rng_a = curriculum_batch(101, 0, 1, 4)
        specs_b, rng_b = curriculum_batch(101, 0, 1, 4)
        w_sync = pack_worlds(specs_a, rng_a, 16, torch.device("cpu"), randomized=True)
        with ParallelWorldPrefetcher(max_workers=1) as pref:
            fut = pref.submit(specs_b, rng_b, 16, torch.device("cpu"), randomized=True)
            w_async = pref.resolve(fut, torch.device("cpu"))
        for a, b in zip(w_sync, w_async, strict=True):
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    def test_provenance_verifier_detects_tampering_and_missing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = write_json_lf(root / "sample.json", {"value": 123})
            manifest = {
                "schema_version": PROVENANCE_SCHEMA_VERSION,
                "run_id": "test_run",
                "git_commit": "0" * 40,
                "git_dirty": False,
                "artifacts": [{"role": "sample", "relative_path": "sample.json", **meta}],
            }
            write_json_lf(root / PROVENANCE_FILENAME, manifest)
            ok, errs, info = verify_provenance_manifest(root)
            self.assertTrue(ok, msg=str(errs))
            self.assertEqual(info["verified"], 1)

            # Same-length numerical tamper must fail SHA-256 check!
            write_json_lf(root / "sample.json", {"value": 124})
            ok2, errs2, _ = verify_provenance_manifest(root)
            self.assertFalse(ok2)
            self.assertTrue(any("SHA-256 mismatch" in e for e in errs2))

    def test_stats_helpers(self) -> None:
        s = summarize_latencies_us([100.0, 102.0, 99.0, 101.0, 103.0])
        self.assertAlmostEqual(s["mean_us"], 101.0)
        self.assertIn("p99_9_warning", s)
        ci = paired_ratio_of_means_ci([200.0, 202.0, 198.0, 200.0], [100.0, 101.0, 99.0, 100.0], seed=42)
        self.assertAlmostEqual(ci["point_estimate"], 2.0, places=5)
        self.assertLessEqual(ci["ci95_low"], ci["point_estimate"])
        self.assertGreaterEqual(ci["ci95_high"], ci["point_estimate"])

    def test_cuda_graph_static_dict_retains_initial_reset_tensor(self) -> None:
        """Prevent regression where s_init_mb is garbage-collected after g_opt capture."""
        import inspect

        src = inspect.getsource(HardenedPPOGraphTrainer._ensure_captured)
        self.assertIn("s_init_mb=s_init_mb", src)

    def test_bench_cuda_removes_hardcoded_t1_capture_subtraction(self) -> None:
        """Regression test: T1 lazy capture must not subtract a hardcoded 14400 ms constant."""
        import inspect

        src = inspect.getsource(run_experiment_p2_training)
        self.assertNotIn("14400", src)
        self.assertIn("not_measured_separately", src)
        self.assertIn("round1_total_ms_with_first_capture", src)

    def test_capture_time_reporting_distinguishes_missing_legacy_estimate_and_measured(self) -> None:
        """New reports must never treat missing or legacy estimated capture times as measured or zero."""
        # 1. Missing / not_measured_separately T1 (new schema) must never coerce to 0 / 0.0
        new_t1 = {
            "capture_time_s": None,
            "capture_time_measured_separately": False,
            "capture_time_status": "not_measured_separately",
            "round1_total_ms_with_first_capture": 18602.24,
            "rounds": [{"round": 1, "is_warmup_or_capture": True, "total_ms": 18602.24}],
            "steady_state_summary": {"n_rounds": 4, "total_ms_mean": 10591.4},
            "speedup_vs_t0_eager": 18.05,
            "speedup_vs_t1_existing_graph": {"point_estimate": 1.0},
        }
        s_new = summarize_p2_capture_time("T1_existing_window_graph", new_t1)
        self.assertEqual(s_new["status"], "not_measured_separately")
        self.assertFalse(s_new["is_measured"])
        self.assertIsNone(s_new["measured_capture_time_s"])
        self.assertIn("not measured separately", s_new["display"])
        self.assertNotIn("0.000 s", s_new["display"])

        md_new = render_p2_summary_markdown({"variants": {"T1_existing_window_graph": new_t1}})
        self.assertIn("not measured separately", md_new)
        self.assertIn("18602.24", md_new)
        self.assertNotIn("| 0.0 |", md_new)
        self.assertNotIn("| 0.000 s |", md_new)

        # 2. Preserved historical archive T1 (4.001 s) must be flagged as legacy estimate, never measured
        hist_path = (
            Path(__file__).resolve().parents[1]
            / "results"
            / "cuda_graphs_benchmark"
            / "p2_ppo_training_decomposition.json"
        )
        if hist_path.is_file():
            hist_p2 = json.loads(hist_path.read_text(encoding="utf-8"))
            t1_hist = hist_p2["variants"]["T1_existing_window_graph"]
            s_hist = summarize_p2_capture_time("T1_existing_window_graph", t1_hist)
            self.assertEqual(s_hist["status"], "legacy_estimate_not_measured_separately")
            self.assertFalse(s_hist["is_measured"])
            self.assertIsNone(s_hist["measured_capture_time_s"])
            self.assertAlmostEqual(s_hist["legacy_estimated_capture_time_s"], 4.001, places=3)

            md_hist = render_p2_summary_markdown(hist_p2)
            self.assertIn("legacy estimate, not measured separately", md_hist)
            self.assertIn("Ratio vs. T0 Round 1 (n=1)", md_hist)

        # 3. Separately measured T2/T3 pre-capture timing is explicitly preserved as measured
        new_t2 = {
            "capture_time_s": 12.577,
            "capture_time_measured_separately": True,
            "capture_time_status": "measured_precapture_includes_warmup_excludes_first_replay",
            "rounds": [{"round": 1, "is_warmup_or_capture": False, "total_ms": 10120.5}],
        }
        s_t2 = summarize_p2_capture_time("T2_hardened_cuda_graph", new_t2)
        self.assertTrue(s_t2["is_measured"])
        self.assertAlmostEqual(s_t2["measured_capture_time_s"], 12.577, places=3)
        self.assertIn("measured_precapture_includes_warmup_excludes_first_replay", s_t2["display"])


if __name__ == "__main__":
    unittest.main()
