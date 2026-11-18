"""Run the sole neural navigator with its bundled checkpoint and explicit case provenance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import shutil

from common.experiment import save_json
from channel_competition.bio_simulation import navigate, protocol
from channel_competition.evaluation import motion_metrics
from channel_competition.exploration import exploration_cases, turning_cases, exploration_summary

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = Path(__file__).with_name('models')/'navigation.pt'


def cases(prior_validation):
    if prior_validation:
        return [dict(seed=71611,spec=dict(name='frozen_persistent',dynamic=True,occlusion=True,
                    length=8.1,phase=.55,mirror=-1,second_motion='persistent')),
                dict(seed=71612,spec=dict(name='frozen_independent',dynamic=True,occlusion=True,
                    length=8.6,phase=1.35,mirror=1,second_motion='independent',second_phase=.9)),
                dict(seed=71613,spec=dict(name='frozen_static',dynamic=False,occlusion=True,
                    length=8.3,phase=0.,mirror=-1))]
    return [dict(seed=61501,spec=dict(name='reviewed_success_case',dynamic=True,occlusion=True,
                length=8.4,phase=.95,mirror=1,second_motion='persistent')),
            dict(seed=61502,spec=dict(name='reviewed_independent',dynamic=True,occlusion=True,
                length=7.9,phase=.65,mirror=-1,second_motion='independent',second_phase=1.6)),
            dict(seed=61504,spec=dict(name='static_development',dynamic=False,occlusion=True,
                length=8.,phase=0.,mirror=1))]


def snapshot(folder):
    for directory in ('common', 'common/go2', 'channel_competition'):
        for source in (ROOT/directory).glob('*.py'):
            target = folder/'source'/source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for name in ('pyproject.toml', 'requirements.txt'):
        shutil.copy2(ROOT/name, folder/'source'/name)


def execute(folder, checkpoint=DEFAULT_CHECKPOINT, case_set='reviewed', workers=2, limit=None,
            deadline=60., intervention=None, cases_file=None,sampling_mode='deployment',
            heading_cue='landmarks',align_start=False):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    model = folder/'controller.pt'; shutil.copy2(checkpoint, model)
    plan = protocol(heading_cue)
    plan.update(deadline_s=deadline, bio_checkpoint=str(model.resolve()),sampling_mode=sampling_mode,
                align_start_after_warmup=align_start)
    selected = (turning_cases() if case_set=='turning' else exploration_cases() if case_set=='exploration' else
                [cases(False)[0], cases(True)[1]] if case_set=='reviewed' else cases(case_set=='prior-validation'))
    if cases_file is not None:
        selected = json.loads(Path(cases_file).read_text(encoding='utf-8'))
        case_set = 'custom-development'
    if limit: selected = selected[:limit]
    save_json(folder/'protocol.json', dict(independent=False,
        sample_role=('New editable development tasks; capability exploration, not independent validation.'
                     if case_set in ('exploration', 'turning', 'custom-development') else
                     'Previously viewed conditions with current sensory interfaces; reproduction.'),
        case_set=case_set, workers=workers, plan=plan, cases=selected,
        primary=('Tail clears the initial obstacle-region exit and all current objects. Goal distance, speed and stopping do not count.' if plan['success_mode']=='obstacle_clearance' else
            'Robot center enters the goal-marker disk once; radius comes from plan.completion. No speed, heading or dwell requirement.'),
        safety_reporting='safe_completed and physical_event_free_completed exclude actual contact, map crossing and excessive tilt. The 5 cm envelope buffer is a warning; old buffered labels use legacy_buffered_* names.',
        stopping='End on the configured task completion event, physical fall or deadline. Evaluation truth and success labels never enter the controller.',
        model_selection='Checkpoint copied before execution; no training or retuning during this batch.',
        sampling='v5 deployment retains hold/reselect intention and omits motor exploration; older architectures use conditional means. Explicit modes sample intention and/or motor residual with separate generators. Same seed does not imply identical observations or visibility-dependent sensory draws.',
        intervention=intervention,
        intervention_scope='Inherited-weight causal intervention, not a retrained alternative' if intervention else None,
        currency_cost=None))
    snapshot(folder)
    jobs = [(folder, case['spec'], case['seed'], deepcopy(plan), intervention, True) for case in selected]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(navigate, jobs):
            row['motion_quality'] = motion_metrics(row)
            rows.append(row)
            save_json(Path(row['source']).with_suffix('.json'), row)
            save_json(folder/'episodes.json', rows)
    summary = dict(episodes=len(rows), expected=len(jobs),
        safety_metric_scope='safe_completed excludes contact, map crossing and excessive tilt; conservative margin warnings do not invalidate success.',
        safe_completed=sum(r['safe_completed'] for r in rows), collisions=sum(r['collision'] for r in rows),
        physical_event_free_completed=sum(r['physical_event_free_completed'] for r in rows),
        clearance_margin_warnings=sum(r['clearance_margin_warning'] for r in rows),
        footprint_boundary_violations=sum(r['footprint_boundary_violation'] for r in rows),
        tilt_violations=sum(r['tilt_violation'] for r in rows),
        physically_arrived=sum(r['physically_arrived'] for r in rows),
        safety_violations=sum(r['safety_violation'] for r in rows),
        observed_completions=sum(r['reported_complete'] for r in rows),
        neural_command_equality=all(r['neural']['motor_commands_equal_network'] for r in rows),
        public_planner_calls=sum(r['neural']['public_planner_calls'] for r in rows),
        physical_simulated_seconds=sum(r['simulated_seconds'] for r in rows),
        worker_wall_seconds=sum(r['wall_seconds'] for r in rows), gradient_updates=0, currency_cost=None)
    save_json(folder/'completion.json', summary)
    if case_set in ('exploration', 'turning', 'custom-development'):
        save_json(folder/'exploration_summary.json', exploration_summary(rows))
    print(json.dumps(summary), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--case-set', choices=('reviewed', 'development', 'prior-validation', 'exploration', 'turning'), default='reviewed',
                        help='Exploration: 24 per family. Turning: 14 paired layouts with longer Y extents and alternating passages.')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cases-file', type=Path,
                        help='JSON list of {seed, spec} for editable development tasks; overrides case-set.')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--deadline', type=float, default=60.)
    parser.add_argument('--intervention', choices=('no_gate', 'no_recurrence'))
    parser.add_argument('--sampling-mode',choices=('deployment','conditional_mean','intent_only','motor_only','joint'),default='deployment')
    parser.add_argument('--heading-cue',choices=('landmarks','object_axis'),default='landmarks',
                        help='Explicit heading perception profile; object_axis uses delayed relative box orientations, not world axes.')
    parser.add_argument('--align-start',action='store_true',help='Reset physical XY/yaw to the declared start after body warmup.')
    args = parser.parse_args()
    execute(args.output, args.checkpoint, args.case_set, args.workers, args.limit, args.deadline,
            args.intervention, args.cases_file,args.sampling_mode,args.heading_cue,args.align_start)


if __name__=='__main__': main()
