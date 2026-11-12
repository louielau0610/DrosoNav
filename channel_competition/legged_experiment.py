"""Archived legged migration diagnostic; direction two now runs on Go2-W."""
import argparse
from pathlib import Path

from common.experiment import save_json
from channel_competition.fusion_experiment import calibrate, calibration_table, navigate as ordinary_navigate
from channel_competition.mapping_experiment import navigate
from channel_competition.selective_recall import configuration


def run(root, seed=0):
    raise RuntimeError('Legged navigation migration is archived. Direction two uses Go2-W; '
                       'use common.go2.smoke for the retained legged base.')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    item = configuration('context_bank')
    options = dict(item['options'], record_video=True, label='legged_context_bank')
    spec = dict(name='clean', events=[])
    navigator = dict(cruise=.6, safety_factor=.85)
    save_json(root/'protocol.json', dict(platform='go2', seed=seed, calibration_efficiency=1.,
        task=spec, methods=['ordinary', item], options=options, navigator=navigator,
        purpose='Base migration integration, no parameter search or independent research validation',
        prior_results='Go2-W results and response calibration are frozen; not reused here',
        external_pretraining_cost='unknown', new_training_updates=0))
    folder = root/'calibration'; folder.mkdir()
    calibration = calibrate((folder, 1., seed))
    table = calibration_table([calibration])
    save_json(root/'calibration.json', dict(platform='go2', episodes=[calibration], table=table))
    folder = root/'navigation'; folder.mkdir()
    ordinary = ordinary_navigate((folder, 'ordinary', spec, seed, table, navigator), record_video=True)
    episode = navigate((folder, item['family'], spec, seed, table, item['parameters'], navigator), options)
    result = dict(platform='go2', calibration=calibration, ordinary_navigation=ordinary, mapping_navigation=episode,
                  new_physical_episodes=3, new_training_updates=0,
                  limitation='Nominal integration checks only; degraded leg authority and research performance need new validation')
    save_json(root/'results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    run(args.root, args.seed)


if __name__ == '__main__': main()
