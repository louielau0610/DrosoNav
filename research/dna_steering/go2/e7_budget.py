"""Summarize explicit completed E7 runs without rerunning physics or training."""
import argparse
import json
from pathlib import Path
import pandas as pd


def summarize(out,collections,evaluations,models,validation):
    out = Path(out)
    rows = []
    wall = 0.
    for source in map(Path,collections):
        value = json.loads((source/"complete.json").read_text())
        rows.extend([
            dict(run=str(source),category="candidate_branch",count=value["branches"],
                 simulated_seconds=value["branch_simulated_seconds"],falls=value["falls"]),
            dict(run=str(source),category="source_episode",count=value["source_runs"],
                 simulated_seconds=value["source_simulated_seconds"],falls=value["source_falls"]),
            dict(run=str(source),category="source_settle",count=value["source_runs"],
                 simulated_seconds=value["settle_simulated_seconds"],falls=0)])
        wall += value["wall_seconds"]
    for source in map(Path,evaluations):
        value = json.loads((source/"complete.json").read_text())
        rows.extend([
            dict(run=str(source),category="evaluation_episode",count=value["episodes"],
                 simulated_seconds=value["episode_simulated_seconds"],falls=value["falls"]),
            dict(run=str(source),category="evaluation_settle",count=value["episodes"],
                 simulated_seconds=value["settle_simulated_seconds"],falls=0)])
        wall += value["wall_seconds"]
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"completed_budget.csv",index=False)
    training = pd.concat([pd.read_csv(Path(p)/"training.csv").assign(run=p) for p in models])
    training.to_csv(out/"completed_training.csv",index=False)
    check = json.loads(Path(validation).read_text())
    totals = frame.groupby("category")[["count","simulated_seconds","falls"]].sum()
    facts = dict(research_totals=totals.to_dict("index"),
        saved_research_simulated_seconds=float(frame.simulated_seconds.sum()),
        serial_collection_evaluation_wall_seconds=wall,
        completed_fits=len(training),validation=check,
        research_and_validation_branches=int(totals.loc["candidate_branch","count"]+check["branches"]),
        independent_confirmation_opened=False,
        note="Branches, source episodes, evaluation episodes, fits and time steps are different units; no sum is an independent sample count.")
    (out/"budget_facts.json").write_text(json.dumps(facts,indent=2),encoding="utf-8")
    print(json.dumps(facts,indent=2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--collections",nargs="+",required=True)
    p.add_argument("--evaluations",nargs="+",required=True)
    p.add_argument("--models",nargs="+",required=True)
    p.add_argument("--validation",required=True)
    a = p.parse_args()
    summarize(a.out,a.collections,a.evaluations,a.models,a.validation)
