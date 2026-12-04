"""Run the Phase 1 delay, classical and frozen-lesion experiments sequentially."""
from channel_competition.paper_benchmark import SUPPLEMENT_LESIONS
from workstation.perfect_common import BLIND, CLASSICAL, HELD, RNN, SEEDS, benchmark, seeded


def main():
    for delay in (0, 5, 10, 12, 15):
        names = seeded("gru_m2_matched")
        if delay >= 12:
            names = [name for method in ("flynav_core_v2", *RNN) for name in seeded(method)]
            names.extend(seeded("flynav_core", SEEDS[:3]))
        if delay in (5, 10, 12):
            names.extend(CLASSICAL[:2])
        benchmark(f"t1/delay_{delay}", HELD, names, delay)
    for seed in BLIND:
        benchmark(f"t1/classical_{seed}", seed, CLASSICAL)
    benchmark("t1/lesions", HELD, [name for m in SUPPLEMENT_LESIONS for name in seeded(m)])
    from workstation.perfect_t1_analysis import summarize_phase1
    summarize_phase1()


if __name__ == "__main__":
    main()
