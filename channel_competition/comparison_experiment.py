"""Run independent classical baselines and a frozen network in the same MuJoCo cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil

from common.experiment import save_json
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_simulation import navigate,protocol
from channel_competition.classical_navigation import BaselineParameters,REFERENCES
from channel_competition.evaluation import motion_metrics


def execute(folder,checkpoint,cases_file,methods,deadline=65.,workers=4,parameters_file=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    cases=json.loads(Path(cases_file).read_text(encoding='utf-8'))
    model=folder/'controller.pt';shutil.copy2(checkpoint,model)
    calibration=folder/'response.json'
    shutil.copy2(Path(__file__).with_name('models')/'response.json',calibration)
    parameters=asdict(BaselineParameters())
    if parameters_file is not None:
        parameters.update(json.loads(Path(parameters_file).read_text(encoding='utf-8')))
    plan=protocol()
    plan.update(deadline_s=deadline,bio_checkpoint=str(model.resolve()),sampling_mode='deployment',
                baseline_parameters=parameters,response_calibration=str(calibration.resolve()),
                authority='Only the selected independent controller issues body commands; neural runs have no classical planner.')
    save_json(folder/'protocol.json',dict(cases=cases,methods=methods,plan=plan,workers=workers,
        reference_sources=REFERENCES,
        scope='Viewed development comparison, not independent validation or an optimized benchmark of the method families.',
        shared='Same task, initial pose, body policy, friction, causal sensors/tracks, 10 Hz decisions, command limits and goal-marker arrival evaluation. No controller receives world objects or schedules.',
        sampling='Same environment seed; different paths change visibility and therefore observations. MPPI uses a separate controller RNG. No claim of identical sensory samples.',
        selection='All requested methods retained, including collisions, stalls and incomplete arrivals. No neural training.',
        currency_cost=None))
    snapshot(folder)
    jobs=[]
    for case in cases:
        for method in methods:
            current=deepcopy(plan);current['controller']=method
            jobs.append((folder,case['spec'],case['seed'],current,None,True))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(navigate,jobs):
            row['motion_quality']=motion_metrics(row)
            rows.append(row)
            save_json(Path(row['source']).with_suffix('.json'),row)
            save_json(folder/'episodes.json',rows)
    summary=dict(episodes=len(rows),methods=methods,
        physical_simulated_seconds=sum(row['simulated_seconds'] for row in rows),
        worker_wall_seconds=sum(row['wall_seconds'] for row in rows),new_optimizer_steps=0,
        neural_checkpoint=str(model),results=[{key:row[key] for key in
            ('method','task','completed','physical_event_free_completed','collision',
             'clearance_margin_warning','footprint_boundary_violation','tilt_violation','elapsed_s',
             'final_position_error_m','true_object_passages')} for row in rows])
    save_json(folder/'completion.json',summary)
    print(json.dumps(summary),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=Path('channel_competition/models/local_goal_cruise_candidate.pt'))
    parser.add_argument('--cases-file',type=Path,required=True)
    parser.add_argument('--methods',nargs='+',choices=('neural','apf','dwa','mppi'),default=['neural','apf','dwa','mppi'])
    parser.add_argument('--deadline',type=float,default=65.)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--parameters-file',type=Path)
    args=parser.parse_args()
    execute(args.output,args.checkpoint,args.cases_file,args.methods,args.deadline,args.workers,args.parameters_file)


if __name__=='__main__':main()
