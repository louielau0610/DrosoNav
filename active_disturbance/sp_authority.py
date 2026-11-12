"""Paired physical S/P response maps and explicitly privileged capacity probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from active_disturbance.sp_allocation import shift_geometry, realize_shift
from common.allocation import box_quadratic
from common.experiment import save_json
from active_disturbance.sp_feedback import EncoderStream
from active_disturbance.sp_roles import apply_toe_forces
from common.sp.control import Go2Plant, ReferencePolicy
from common.sp.sensory import SharedSensing

HERE = Path(__file__).parent
OUTPUTS = ['vx_mps', 'vy_mps', 'roll_rad', 'pitch_rad', 'yaw_rate_rps']
SCALES = np.array([.03, .03, .03, .03, .15])


def protocol():
    return dict(conditions=[dict(name='develop', speed=.14, phase0=.13, seed=811),
                            dict(name='transfer', speed=.17, phase0=.47, seed=812)],
        phases=[.15, .55, .85], amplitudes_mm=[2., 4.], horizons_s=[.04, .10, .25],
        pulse_duration_s=.06, duration_s=2.4, settle_s=.8, activity_limit=.15,
        force_n=12., force_duration_s=.04,
        interpretation='Effective physical response with the existing reference policy, gait and posture loop operating. Not an isolated muscle model or proof of global controllability.',
        identification='Central finite differences of development +/-2 mm probes, normalized by realized pulse area; +/-4 mm checks nonlinearity, new speed/initial phase checks transfer. Sensor and evaluation-truth maps are separate.',
        information='Probe input is a deliberately commanded pulse. Estimated outputs use existing delayed encoder/IMU interfaces. Common reference/PD/posture retain declared simulation-state dependencies.',
        privileged='Offline known-force correction uses the measured force-only response and a development response map at 100 ms. It knows force timing/sign and may act concurrently: capacity diagnosis only, never a deployable controller or fair policy advantage.',
        normalized_scales=SCALES.tolist(), scale_basis='Engineering output scales for a multi-output local feasibility calculation; raw physical components and realized closed-loop outcomes remain separate.',
        limits='Existing +/-0.15 S/P activity and exact reachable fore-aft shift bounds. No gait phase, height or torque authority added.',
        training='No gradient training or external policy. Finite-difference maps fitted from counted development probes.')


def pulse_time(phase, phase0):
    start = 1.2+((phase-(1.2*3.+phase0) % 1.) % 1.)/3.
    return round(start/.01)*.01


class Pulse:
    def __init__(self, amplitude_mm, onset):
        self.amplitude = np.asarray(amplitude_mm)*.001
        self.onset, self.time = onset, 0.
        self.applied = np.zeros(4)

    def correct(self, activity, qref, dqref, jacobian, cosine, scale):
        fraction = (self.time-self.onset)/.06
        envelope = np.sin(np.pi*fraction)**2 if 0 < fraction < 1 else 0.
        geometry = shift_geometry(activity, cosine, scale, .15)
        output = realize_shift(activity, self.amplitude*envelope, geometry)
        self.applied = np.sum(geometry[0]*(output-activity), axis=1)
        return output


def run(job):
    folder, item = job
    started = time.perf_counter(); condition = item['condition']
    plant = Go2Plant(); plant.reset(condition['phase0'])
    policy = ReferencePolicy(plant.c)
    encoder, sensor = EncoderStream(condition['seed']), SharedSensing(condition['seed'])
    onset = pulse_time(item['phase'], condition['phase0'])
    pulse = Pulse(item['amplitude_mm'], onset)
    activity = np.tile([1., 0.], (4, 1)); target = np.zeros(plant.model.nu)
    data = {k:[] for k in ('time', 'truth', 'estimated', 'shift', 'contact', 'phase')}
    upright = True
    for step in range(round(3.2/plant.c.dt)):
        t = step*plant.c.dt-.8
        if step % 10 == 0 and t >= 0:
            policy(plant.observe(0., condition['speed'], t)); activity = policy.activity[0].copy()
        if step % 5 == 0:
            phase = plant.gait(max(t, 0.))[0]
            q, dq = encoder.sample(plant.data.qpos[plant.qadr], plant.data.qvel[plant.vadr])
            packet = sensor.update(q, dq, plant.data.sensor('study_acc').data,
                plant.data.sensor('study_gyro').data, phase)
            pulse.time = t
            target, _, _ = plant.low_level(activity, max(t, 0.), standing=t < 0,
                feedback=pulse if t >= 0 else None)
            if t >= 0:
                _, angles, velocity, omega = plant.body_state()
                values = dict(time=t, truth=np.r_[velocity[:2], angles[:2], omega[2]],
                    estimated=np.r_[packet['velocity'][:2], packet['angles'], packet['gyro'][2]],
                    shift=pulse.applied.copy(), contact=plant.contact(), phase=phase)
                for key, value in values.items(): data[key].append(value)
                if plant.data.qpos[2] < .18 or np.linalg.norm(angles[:2]) > .8:
                    upright = False; break
        forces = np.zeros(4)
        if onset-1e-9 <= t < onset+.04-1e-9:
            forces[0 if item['phase'] < .7 else 1] = item.get('force_n', 0.)
        apply_toe_forces(plant, forces)
        plant.step(target)
    arrays = {k:np.asarray(v) for k,v in data.items()}
    path = folder/(item['name']+'.npz'); np.savez_compressed(path, **arrays)
    row = dict(item, source=str(path), onset_s=onset, upright=upright,
        realized_mm=(arrays['shift'].sum(0)*.01/.03*1000).tolist(),
        simulated_seconds=float(plant.data.time), wall_seconds=time.perf_counter()-started)
    return row


def batch(folder, items, workers):
    folder.mkdir(parents=True, exist_ok=False); save_json(folder/'protocol.json', items)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for row in executor.map(run, [(folder, item) for item in items]):
            rows.append(row)
            if len(rows) % 16 == 0 or len(rows) == len(items):
                print(folder.name, len(rows), '/', len(items), flush=True)
    save_json(folder/'episodes.json', rows)
    return rows


def probe_items(p):
    items = []
    for condition in p['conditions']:
        name = condition['name']
        items.append(dict(name=name+'_clean', kind='clean', condition=condition, phase=.15, amplitude_mm=[0.]*4))
        for phase in p['phases']:
            for leg in range(4):
                for amplitude in p['amplitudes_mm']:
                    for sign in (-1, 1):
                        pulse = np.zeros(4); pulse[leg] = sign*amplitude
                        items.append(dict(name=f'{name}_p{phase}_l{leg}_a{sign*amplitude}',
                            kind='pulse', condition=condition, phase=phase, leg=leg, amplitude_mm=pulse.tolist()))
            for sign in (-1, 1):
                items.append(dict(name=f'{name}_p{phase}_force{sign}', kind='force', condition=condition,
                    phase=phase, amplitude_mm=[0.]*4, force_n=sign*p['force_n']))
    return items


def responses(rows, p):
    clean = {r['condition']['name']:np.load(r['source']) for r in rows if r['kind'] == 'clean'}
    result = []
    for row in rows:
        if row['kind'] == 'clean': continue
        base = clean[row['condition']['name']]
        with np.load(row['source']) as data:
            values = dict(row, responses={})
            for channel in ('truth', 'estimated'):
                delta = data[channel]-base[channel]
                values['responses'][channel] = [delta[np.argmin(np.abs(data['time']-row['onset_s']-h))].tolist()
                    for h in p['horizons_s']]
            keep = (data['time'] >= row['onset_s']) & (data['time'] <= row['onset_s']+.30)
            delta = data['truth']-base['truth']
            values['horizontal_area_m'] = float(np.linalg.norm(delta[keep, :2], axis=1).sum()*.01)
            values['tilt_delta_peak_rad'] = float(np.linalg.norm(delta[keep, 2:4], axis=1).max())
            values['force_contact'] = float(data['contact'][(data['time'] >= row['onset_s']) &
                (data['time'] < row['onset_s']+.04), 0 if row['phase'] < .7 else 1].mean())
        result.append(values)
    for value in clean.values(): value.close()
    return result


def fit_maps(values, p):
    maps = []
    for phase in p['phases']:
        matrices = {}
        for channel in ('truth', 'estimated'):
            columns = []
            for leg in range(4):
                paired = [next(r for r in values if r['kind'] == 'pulse' and r['condition']['name'] == 'develop'
                    and r['phase'] == phase and r['leg'] == leg and r['amplitude_mm'][leg] == sign*2.) for sign in (-1, 1)]
                low, high = paired
                columns.append((np.asarray(high['responses'][channel])-np.asarray(low['responses'][channel]))/
                    (high['realized_mm'][leg]-low['realized_mm'][leg]))
            matrices[channel] = np.stack(columns, axis=-1).tolist()
        maps.append(dict(phase=phase, **matrices))
    return maps


def oracle_items(values, maps):
    items = []
    for row in values:
        if row['kind'] != 'force': continue
        matrix = np.asarray(next(m for m in maps if m['phase'] == row['phase'])['truth'])[1]
        error = np.asarray(row['responses']['truth'])[1]
        scaled, target = matrix/SCALES[:, None], -error/SCALES
        command = box_quadratic(scaled.T@scaled+.001*np.eye(4), scaled.T@target,
            np.full(4, -2.), np.full(4, 2.))
        items.append(dict(name=row['name']+'_oracle', kind='oracle', condition=row['condition'],
            phase=row['phase'], force_n=row['force_n'], amplitude_mm=command.tolist(),
            predicted_residual=(error+matrix@command).tolist(), force_reference=row['name']))
    return items


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = json.loads((root/'protocol.json').read_text())
    rows = json.loads((root/'probe/episodes.json').read_text())
    oracle = json.loads((root/'oracle/episodes.json').read_text())
    values = responses(rows+oracle, p); maps = fit_maps(values, p)
    prediction = []
    for row in values:
        if row['kind'] != 'pulse': continue
        matrix = next(m for m in maps if m['phase'] == row['phase'])
        prediction.append(dict(name=row['name'], condition=row['condition']['name'],
            amplitude_mm=row['amplitude_mm'][row['leg']], phase=row['phase'], leg=row['leg'],
            truth_prediction=(np.asarray(matrix['truth'])[:,:,row['leg']]*row['realized_mm'][row['leg']]).tolist(),
            observed=row['responses']['truth']))
    comparisons = []
    for row in values:
        if row['kind'] != 'oracle': continue
        force = next(r for r in values if r['name'] == row['force_reference'])
        before, after = np.array(force['responses']['truth'])[1], np.array(row['responses']['truth'])[1]
        comparisons.append(dict(condition=row['condition']['name'], phase=row['phase'], force_n=row['force_n'],
            before=before.tolist(), after=after.tolist(), predicted=row['predicted_residual'],
            normalized_before=float(np.linalg.norm(before/SCALES)), normalized_after=float(np.linalg.norm(after/SCALES)),
            horizontal_area_before_m=force['horizontal_area_m'], horizontal_area_after_m=row['horizontal_area_m'],
            tilt_peak_before_rad=force['tilt_delta_peak_rad'], tilt_peak_after_rad=row['tilt_delta_peak_rad'],
            requested_mm=row['amplitude_mm'], realized_mm=row['realized_mm']))
    all_rows = rows+oracle
    result = dict(protocol=p, maps=maps, responses=values, prediction=prediction, privileged_comparisons=comparisons,
        cost=dict(episodes=len(all_rows), simulated_seconds=sum(r['simulated_seconds'] for r in all_rows),
            episode_wall_seconds=sum(r['wall_seconds'] for r in all_rows), fallen=sum(not r['upright'] for r in all_rows)))
    result['prediction_summary'] = []
    for condition in ('develop', 'transfer'):
        for amplitude in p['amplitudes_mm']:
            group = [x for x in prediction if x['condition']==condition and abs(x['amplitude_mm'])==amplitude]
            observed = np.array([x['observed'][1] for x in group])/SCALES
            predicted = np.array([x['truth_prediction'][1] for x in group])/SCALES
            result['prediction_summary'].append(dict(condition=condition, amplitude_mm=amplitude,
                relative_normalized_error=float(np.linalg.norm(predicted-observed)/np.linalg.norm(observed))))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    limit = max(np.abs(np.asarray(m['truth'])[1]/SCALES[:,None]).max() for m in maps)
    for ax, matrix in zip(axes[:3], maps):
        im = ax.imshow(np.asarray(matrix['truth'])[1]/SCALES[:,None], aspect='auto', cmap='coolwarm', vmin=-limit, vmax=limit)
        ax.set(title=f"Phase {matrix['phase']}: response / mm at 100 ms", xticks=range(4), xticklabels=['FL','RL','FR','RR'],
            yticks=range(5), yticklabels=OUTPUTS)
        fig.colorbar(im, ax=ax, shrink=.8)
    for name in ('develop', 'transfer'):
        group = [c for c in comparisons if c['condition'] == name]
        axes[3].scatter([c['normalized_before'] for c in group], [c['normalized_after'] for c in group], label=name)
    top = max(max(c['normalized_before'],c['normalized_after']) for c in comparisons)
    axes[3].plot([0,top],[0,top],'k--'); axes[3].legend()
    axes[3].set(title='Privileged local capacity probe', xlabel='Force-only residual', ylabel='Actual corrected residual')
    fig.tight_layout(); fig.savefig(HERE/'sp_authority_comparison.png', dpi=160); plt.close(fig)
    save_json(HERE/'sp_authority_results.json', result)
    print(json.dumps(result['cost'], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('probe','oracle','report'), required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(); root = args.root
    if args.stage == 'probe':
        root.mkdir(parents=True, exist_ok=False); p = protocol(); save_json(root/'protocol.json', p)
        batch(root/'probe', probe_items(p), args.workers)
    elif args.stage == 'oracle':
        p = json.loads((root/'protocol.json').read_text()); rows = json.loads((root/'probe/episodes.json').read_text())
        values = responses(rows, p); maps = fit_maps(values, p); save_json(root/'maps.json', maps)
        batch(root/'oracle', oracle_items(values, maps), args.workers)
    else:
        report(root)


if __name__ == '__main__': main()
