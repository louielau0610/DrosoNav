"""Stage 3: execute only the frozen static decomposition and null comparisons."""
import argparse
import importlib.metadata
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from decomposition_math import fit_predict, design, measures, errors, bh_adjust, upper_tail

HERE = Path(__file__).resolve().parent


def execute(batch):
    config = json.loads((batch / "stage2/config.json").read_text(encoding="utf-8"))
    for name, field in [("freeze_status.json", "stage2"), ("implementation_checks.json", "status")]:
        if json.loads((batch / "stage2" / name).read_text(encoding="utf-8"))[field] != "PASS":
            raise ValueError("Stage 2 freeze and implementation checks must pass first.")
    out = batch / "stage3"; out.mkdir(exist_ok=False)
    code = out / "code"; code.mkdir()
    for name in ["freeze_stage2.py", "decomposition_math.py", "check_decomposition.py", "run_decomposition.py"]:
        shutil.copy2(HERE / name, code / name)
    shutil.copy2(batch / "stage2/config.json", out / "config.json")
    versions = dict(python=platform.python_version(), **{p: importlib.metadata.version(p) for p in ["numpy", "scipy", "pandas"]})
    (out / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    count = config["permutations"]["per_type_per_side"]; cases = 1 + 2*count
    case_type = ["observed"] + ["global"]*count + ["within_bin"]*count
    permutation_id = [-1] + list(range(count))*2
    case_table = pd.DataFrame(dict(case_index=range(cases), case_type=case_type, permutation_id=permutation_id))
    case_table.to_csv(out / "case_index.csv", index=False)
    all_metrics, all_folds, fit_records, observed_rows, stability_rows, tests, validations = [], [], [], [], [], [], []
    for side in config["sides"]:
        data = dict(np.load(batch / f"data/prepared_{side}.npz", allow_pickle=False))
        fixed = dict(np.load(batch / f"stage2/design/design_{side}.npz", allow_pickle=False))
        ids, q, raw = data["body_ids"], data["cell_q"], data["raw_weights"]
        np.testing.assert_array_equal(fixed["body_ids"], ids)
        np.testing.assert_array_equal(fixed["q"], q)
        normalized = raw / raw.sum(axis=0, keepdims=True)
        true_y = np.column_stack([raw, normalized[:, 1]-normalized[:, 0]])
        y = np.concatenate([true_y[:, :, None], true_y[fixed["global_permutations"]].transpose(1,2,0),
                            true_y[fixed["within_bin_permutations"]].transpose(1,2,0)], axis=2)
        n = len(q); flat_y = y.reshape(n, -1)
        columns = len(config["targets"]) * cases
        adjacency = fixed["adjacency"]
        full = np.empty((3, n, 3, cases))
        random = np.empty((3, config["cv"]["random_repeats"], n, 3, cases))
        spatial = np.empty_like(full)
        matrices = {}

        def append_metrics(prediction, model, scheme, repeat):
            calculated = measures(flat_y, prediction, q, adjacency)
            matrices[(model, scheme, repeat)] = {k: v.reshape(3, cases) for k, v in calculated.items()}
            frame = pd.DataFrame({k: v for k, v in calculated.items()})
            frame["visual_side"] = side; frame["model"] = model; frame["scheme"] = scheme; frame["repeat"] = repeat
            frame["target"] = np.repeat(config["targets"], cases)
            frame["case_index"] = np.tile(np.arange(cases), 3)
            frame["case_type"] = np.tile(case_type, 3); frame["permutation_id"] = np.tile(permutation_id, 3)
            all_metrics.append(frame)

        def fit(q_train, response, q_test, model, scheme, repeat, fold, test_index):
            prediction, coefficients, knots = fit_predict(q_train, response, q_test, model, config)
            assert np.isfinite(prediction).all()
            fit_records.append(dict(visual_side=side, model=model, scheme=scheme, repeat=repeat, fold=fold,
                                    training_cells=len(q_train), test_cells=len(q_test), training_q_min=float(q_train.min()), training_q_max=float(q_train.max()),
                                    test_q_min=float(q_test.min()), test_q_max=float(q_test.max()),
                                    extrapolated_test_cells=int(((q_test < q_train.min()) | (q_test > q_train.max())).sum()),
                                    parameters=coefficients.shape[0], knots=json.dumps(None if knots is None else knots.tolist()),
                                    observed_coefficients=json.dumps(coefficients[:, [0, cases, 2*cases]].tolist())))
            if scheme != "full":
                frame = pd.DataFrame(errors(flat_y[test_index], prediction))
                frame["visual_side"] = side; frame["model"] = model; frame["scheme"] = scheme
                frame["repeat"] = repeat; frame["fold"] = fold; frame["target"] = np.repeat(config["targets"], cases)
                frame["case_type"] = np.tile(case_type, 3); frame["permutation_id"] = np.tile(permutation_id, 3)
                all_folds.append(frame)
            return prediction, coefficients, knots

        for model_index, model in enumerate(config["models"]):
            pred, coefficients, knots = fit(q, flat_y, q, model, "full", -1, -1, np.ones(n, dtype=bool))
            full[model_index] = pred.reshape(n, 3, cases)
            append_metrics(pred, model, "full", -1)
            # Actual full-fit optimality and decomposition checks use all three observed responses.
            residual = flat_y-pred
            x = design(q, model, knots)
            scale = max(1., float(np.max(np.sum(np.abs(flat_y), axis=0))))
            orthogonal_error = float(np.max(np.abs(x.T @ residual)))
            assert orthogonal_error <= 1e-9 * scale
            validations.append(dict(visual_side=side, model=model, full_OLS_normal_equation_max_error=orthogonal_error,
                                    tolerance=1e-9*scale))
            for scheme, fold_sets in [("random", fixed["random_folds"]), ("spatial", fixed["spatial_folds"][None, :])]:
                for repeat, fold_ids in enumerate(fold_sets):
                    oof = np.full((n, columns), np.nan)
                    seen = np.zeros(n, dtype=int)
                    for fold in range(config["cv"]["folds"]):
                        test = fold_ids == fold; train = ~test
                        assert not np.any(train & test)
                        predicted, _, _ = fit(q[train], flat_y[train], q[test], model, scheme, repeat, fold, test)
                        oof[test] = predicted; seen[test] += 1
                    assert np.all(seen == 1) and np.isfinite(oof).all()
                    if scheme == "random":
                        random[model_index, repeat] = oof.reshape(n, 3, cases)
                    else:
                        spatial[model_index] = oof.reshape(n, 3, cases)
                    append_metrics(oof, model, scheme, repeat)
            mean_oof = random[model_index].mean(axis=0)
            append_metrics(mean_oof.reshape(n, -1), model, "random_mean_prediction", -1)
            for scheme, repeat, prediction in [("full",-1,full[model_index]),
                                               *[("random",r,random[model_index,r]) for r in range(config["cv"]["random_repeats"])],
                                               ("spatial",0,spatial[model_index])]:
                for target_index, target in enumerate(config["targets"]):
                    for i, body_id in enumerate(ids):
                        observed_rows.append(dict(visual_side=side, body_id=int(body_id), q=float(q[i]), target=target, model=model,
                                                   scheme=scheme, repeat=repeat, observed=float(true_y[i,target_index]),
                                                   prediction=float(prediction[i,target_index,0]), residual=float(true_y[i,target_index]-prediction[i,target_index,0])))
            if model == "M2":
                decomposition = true_y-full[model_index,:,:,0]
                np.testing.assert_allclose(full[model_index,:,:,0]+decomposition, true_y, atol=1e-12, rtol=1e-12)
                for target_index, target in enumerate(config["targets"]):
                    residual_maps = true_y[:,target_index][None,:]-random[model_index,:,:,target_index,0]
                    pairwise = [float(spearmanr(residual_maps[a],residual_maps[b]).statistic)
                                for a in range(len(residual_maps)) for b in range(a+1,len(residual_maps))]
                    values = [matrices[(model,"random",r)]["residual_moran_I"][target_index,0] for r in range(config["cv"]["random_repeats"])]
                    stability_rows.append(dict(visual_side=side,target=target,random_repeats=len(residual_maps),
                                               pairwise_residual_spearman_min=float(np.min(pairwise)), pairwise_residual_spearman_median=float(np.median(pairwise)),
                                               pairwise_residual_spearman_max=float(np.max(pairwise)),
                                               random_residual_I_min=float(np.min(values)), random_residual_I_max=float(np.max(values)),
                                               positive_residual_I_repeats=int(np.sum(np.array(values)>0))))
                    mean_r2 = np.mean([matrices[("M1","random",r)]["r2"][target_index] for r in range(config["cv"]["random_repeats"])],axis=0)
                    tests.append(dict(family="global_gradient", visual_side=side,target=target,model="M1",scheme="random_metric_mean",null_type="global",
                                      statistic="r2",observed=float(mean_r2[0]),null_mean=float(mean_r2[1:count+1].mean()),
                                      null_p025=float(np.quantile(mean_r2[1:count+1],.025)),null_p975=float(np.quantile(mean_r2[1:count+1],.975)),
                                      p_upper=upper_tail(mean_r2[0],mean_r2[1:count+1])))
                    for scheme, repeat in [("full",-1),("random_mean_prediction",-1),("spatial",0)]:
                        vector = matrices[(model,scheme,repeat)]["residual_moran_I"][target_index]
                        for null_type, start in [("global",1),("within_bin",count+1)]:
                            null = vector[start:start+count]
                            family = "primary_residual" if scheme=="full" and null_type=="within_bin" else "residual_diagnostic"
                            tests.append(dict(family=family,visual_side=side,target=target,model=model,scheme=scheme,null_type=null_type,
                                              statistic="residual_moran_I",observed=float(vector[0]),null_mean=float(null.mean()),
                                              null_p025=float(np.quantile(null,.025)),null_p975=float(np.quantile(null,.975)),
                                              p_upper=upper_tail(vector[0],null)))
        np.savez_compressed(out / f"predictions_{side}.npz", body_ids=ids,q=q,response_cases=y,
                            full=full,random_oof=random,spatial_oof=spatial)
        print(json.dumps(dict(side=side,status="all fixed fits and 200 null responses per target completed")),flush=True)
    metrics = pd.concat(all_metrics,ignore_index=True); metrics.to_csv(out / "all_metrics.csv",index=False)
    pd.concat(all_folds,ignore_index=True).to_csv(out / "fold_metrics.csv",index=False)
    pd.DataFrame(fit_records).to_csv(out / "fit_records.csv",index=False)
    pd.DataFrame(observed_rows).to_csv(out / "observed_predictions.csv",index=False)
    pd.DataFrame(stability_rows).to_csv(out / "residual_stability.csv",index=False)
    inference = pd.DataFrame(tests); inference["p_bh"]=np.nan
    for family in ["global_gradient","primary_residual"]:
        mask=inference.family==family
        assert mask.sum()==6 and np.isfinite(inference.loc[mask,"p_upper"]).all()
        inference.loc[mask,"p_bh"]=bh_adjust(inference.loc[mask,"p_upper"])
    inference.to_csv(out / "permutation_tests.csv",index=False)
    observed=metrics[metrics.case_type=="observed"].copy()
    observed.to_csv(out / "observed_metrics.csv",index=False)
    summaries=[]
    for (side,target,model),g in observed.groupby(["visual_side","target","model"],sort=False):
        for scheme in ["full","random","spatial"]:
            rows=g[g.scheme==scheme]
            summary=dict(visual_side=side,target=target,model=model,scheme=scheme,repeats=len(rows))
            for metric in ["r2","mae","rmse","residual_energy_ratio","trend_explained_fraction","residual_moran_I","residual_q_spearman"]:
                summary[metric]=float(rows[metric].mean())
                if scheme=="random":
                    summary[metric+"_min"]=float(rows[metric].min());summary[metric+"_max"]=float(rows[metric].max())
            summaries.append(summary)
    pd.DataFrame(summaries).to_csv(out / "summary_metrics.csv",index=False)
    # Do not count cells, folds, repeats or nulls as animal replicates.
    status=dict(stage3="PASS",scope="all 126 LC4, 6 side/target analyses, 3 predictive models; M3 decomposition only",
                fits_including_batched_responses=len(fit_records)*3*cases, observed_response_fits=len(fit_records)*3,
                stored_prediction_metrics=len(metrics), correspondence_maps=2*2*count,
                real_models=config["models"], nulls_per_type_per_side=count, no_old_B_or_collision_data=True,
                numerical_checks=validations)
    (out / "execution_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in status.items() if k!="numerical_checks"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,required=True)
    args=parser.parse_args()
    execute(args.batch)
