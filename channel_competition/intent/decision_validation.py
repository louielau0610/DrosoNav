"""Predeclared small full-episode check; no tuning after opening results."""
import argparse
import json
from pathlib import Path
import shutil
from channel_competition.dynamic_experiment import navigate
from .experiment import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='channel_competition/results/intent_decision_02')
    args = parser.parse_args()
    root = Path(args.root); output = root/'validation'; output.mkdir(exist_ok=False)
    selection = json.loads((root/'training/selection.json').read_text(encoding='utf-8'))
    model = selection['model']
    plan = json.loads(Path('channel_competition/repair_results.json').read_text(encoding='utf-8'))['protocol']
    plan.update(deadline_s=60., intent_model_folder=str((root/'training').resolve()))
    methods = list(dict.fromkeys(['cost_only', 'decision_split', model]))
    cases = [dict(seed=29121, spec=dict(name='phase_shift', dynamic=True, occlusion=True,
                                      length=8., phase=.65, mirror=1)),
             dict(seed=29122, spec=dict(name='opposite_crossing', dynamic=True, occlusion=True,
                                      length=8., phase=1.35, mirror=-1))]
    protocol = dict(plan=plan, methods=methods, cases=cases,
        selected_network=selection, scope='two new full navigation conditions; small independent check, not a reliability estimate',
        frozen='model weights, planner, PFL, estimator, body, thresholds and interface; no changes after results',
        measures=['collision', 'safe_completed', 'physically_arrived', 'reported_complete',
                  'elapsed_s', 'wait_seconds', 'mode_seconds', 'true_object_passages'],
        independent=True)
    write_json(output/'protocol.json', protocol)
    snapshot = output/'source'; snapshot.mkdir()
    paths = list(Path('channel_competition/intent').glob('*.py'))
    paths += [Path('common/go2w/dynamic_continuation.py'), Path('channel_competition/dynamic_experiment.py')]
    for path in paths:
        shutil.copy2(path, snapshot/path.name)
    for name in methods:
        path = root/'training'/f'{name}.pt'
        if path.exists(): shutil.copy2(path, snapshot/path.name)
    rows = []
    for case in cases:
        for name in methods:
            item = dict(backend='ordinary', contexts=2, steering='pfl', navigator='continuation', intent=name)
            rows.append(navigate((output, name, item, case['spec'], case['seed'], plan, True)))
            write_json(output/'episodes.json', rows)
    write_json(output/'completion.json', dict(completed_cases=len(rows), expected_cases=len(cases)*len(methods),
        tuning_after_results=False, simulated_seconds=sum(r['simulated_seconds'] for r in rows),
        wall_seconds=sum(r['wall_seconds'] for r in rows)))


if __name__ == '__main__':
    main()
