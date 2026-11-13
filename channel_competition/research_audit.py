"""Reproduce cost/capacity accounting and a bounded MaleCNS anatomy query.

This reads retained results and the local v1.0 cache. It runs no simulation,
changes no model, and does not infer functional synaptic signs from anatomy.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

from common.experiment import save_json
from transient_persistent.heading import HeadingState


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TYPES = (r'^(?:EPG|EPGt|ER\d[^ ]*|PEN_a\(PEN1\)|PEN_b\(PEN2\)|PEG|Delta7|'
         r'FC2[ABC]|PFL[123]|DNa0[23]|DNg60|DNg97|DNg100|DNge050|DNge053|'
         r'DNg55|IN09A012)$')
FILES = dict(annotations='body-annotations-male-cns-v1.0-minconf-0.5.feather',
             neurotransmitters='body-neurotransmitters-male-cns-v1.0.feather',
             weights='connectome-weights-male-cns-v1.0-minconf-0.5.feather')


def cost_capacity():
    """Keep external pretraining, retained development and new validation apart."""
    costs = {}
    for name in ('screening_results', 'state_results', 'fusion_results', 'fusion_fixed_results'):
        result = json.loads((HERE / f'{name}.json').read_text(encoding='utf-8'))
        stages = {key: len(stage['episodes']) for key, stage in result.get('stages', {}).items()}
        costs[name] = dict(source=f'channel_competition/{name}.json',
                           **result['cost'], stage_episodes=stages)
    joint_path = HERE / 'joint_results.json'
    if joint_path.exists():
        joint = json.loads(joint_path.read_text(encoding='utf-8'))
        costs['joint_results'] = dict(source='channel_competition/joint_results.json',
            **joint['cost'], episodes=joint['cost']['new_episodes'],
            stage_episodes={key: len(joint[key]['episodes'])
                            for key in ('develop', 'refinement', 'separated', 'validation')})
    mapping_path = HERE / 'mapping_results.json'
    mapping_capacity = None
    if mapping_path.exists():
        mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
        cost = mapping['cost']
        physical = [row for stage in ('pilot', 'validate', 'parallax') for row in mapping['stages'].get(stage, [])]
        costs['mapping_results'] = dict(source='channel_competition/mapping_results.json',
            episodes=cost['new_physical_episodes'], simulated_seconds=cost['physical_simulated_seconds'],
            control_samples=cost['physical_control_samples'], episode_wall_seconds=cost['episode_wall_seconds'],
            fallen=sum(row['fallen'] for row in physical),
            stage_episodes={stage: len(mapping['stages'].get(stage, [])) for stage in ('pilot', 'validate', 'parallax')},
            model_only_cost={key: value for key, value in cost.items() if 'model' in key or 'unsaved' in key},
            new_calibration_episodes=0, gradient_updates=0)
        mapping_capacity = {row['method']: row['budget'] for row in mapping['stages'].get('validate', [])}
    revision_path = HERE / 'mapping_revision_results.json'
    revision_capacity = None
    if revision_path.exists():
        revision = json.loads(revision_path.read_text(encoding='utf-8'))
        cost = revision['cost']
        physical = [r for rows in revision['stages'].values() for r in rows if 'simulated_seconds' in r]
        costs['mapping_revision_results'] = dict(source='channel_competition/mapping_revision_results.json',
            episodes=cost['new_physical_episodes'], simulated_seconds=cost['physical_simulated_seconds'],
            control_samples=cost['physical_control_samples'], episode_wall_seconds=cost['episode_wall_seconds'],
            fallen=sum(r['fallen'] for r in physical),
            stage_episodes={stage: len([r for r in rows if 'simulated_seconds' in r])
                            for stage, rows in revision['stages'].items() if any('simulated_seconds' in r for r in rows)},
            model_only_cost={key: value for key, value in cost.items() if 'model' in key or 'replay' in key},
            new_calibration_episodes=0, gradient_updates=0)
        revision_capacity = {r['method']: r['budget'] for r in revision['stages']['validate_physics']}
    reliability_capacity = None
    reliability_path = HERE / 'navigation_reliability_results.json'
    if reliability_path.exists():
        reliability = json.loads(reliability_path.read_text(encoding='utf-8'))
        cost = reliability['cost']
        physical = [r for rows in reliability['stages'].values() for r in rows if 'simulated_seconds' in r]
        costs['navigation_reliability_results'] = dict(source='channel_competition/navigation_reliability_results.json',
            episodes=cost['new_physical_episodes'], simulated_seconds=cost['physical_simulated_seconds'],
            control_samples=cost['physical_control_samples'], episode_wall_seconds=cost['episode_wall_seconds'],
            fallen=sum(r['fallen'] for r in physical),
            stage_episodes={stage: len(rows) for stage, rows in reliability['stages'].items()
                            if rows and 'simulated_seconds' in rows[0]},
            offline_replay_cost={k: v for k, v in cost.items() if 'replay' in k},
            new_calibration_episodes=0, gradient_updates=0)
        reliability_capacity = {r['method']: dict(estimator=r['budget'], course=r['course_budget'])
                                for r in reliability['stages']['validate']}
    recall_capacity = None
    recall_path = HERE / 'selective_recall_results.json'
    if recall_path.exists():
        recall = json.loads(recall_path.read_text(encoding='utf-8'))
        cost = recall['cost']
        physical = [r for rows in recall['stages'].values() for r in rows if 'simulated_seconds' in r]
        costs['selective_recall_results'] = dict(source='channel_competition/selective_recall_results.json',
            episodes=cost['new_physical_episodes'], simulated_seconds=cost['physical_simulated_seconds'],
            control_samples=cost['physical_control_samples'], episode_wall_seconds=cost['episode_wall_seconds'],
            fallen=sum(r['fallen'] for r in physical),
            stage_episodes={stage:len(rows) for stage,rows in recall['stages'].items()
                            if rows and 'simulated_seconds' in rows[0]},
            offline_replay_cost={k:v for k,v in cost.items() if 'replay' in k},
            compatibility=recall['compatibility'], new_calibration_episodes=0, gradient_updates=0)
        recall_capacity = {r['method']:r['budget'] for r in physical}
    dynamic_capacity = None
    dynamic_path = HERE / 'dynamic_navigation_results.json'
    if dynamic_path.exists():
        dynamic = json.loads(dynamic_path.read_text(encoding='utf-8'))
        cost = dynamic['costs']
        physical = [r for rows in dynamic['stages'].values() for r in rows]
        costs['dynamic_navigation_results'] = dict(source='channel_competition/dynamic_navigation_results.json',
            episodes=cost['physical_episodes'], simulated_seconds=cost['simulated_seconds'],
            control_samples=cost['control_samples'], episode_wall_seconds=cost['episode_wall_seconds'],
            fallen=sum(r['fallen'] for r in physical),
            stage_episodes={stage:len(rows) for stage,rows in dynamic['stages'].items()},
            new_calibration_episodes=0, gradient_updates=0,
            offline_diagnostic_frames=cost['diagnostic_replay_frames'],
            angular_model_samples=cost['mechanism_angles']*cost['mechanism_variants'])
        dynamic_capacity = {r['method']:dict(estimator=r['estimator_budget'],planner=r['planner_budget'],tracks=r['track_budget'])
                            for r in dynamic['stages'].get('validate',[])}
    continuation_capacity = None
    continuation_path = HERE / 'continuation_results.json'
    if continuation_path.exists():
        continuation = json.loads(continuation_path.read_text(encoding='utf-8'))
        cost = continuation['costs']
        physical = [r for rows in continuation['stages'].values() for r in rows]
        costs['continuation_results'] = dict(source='channel_competition/continuation_results.json',
            episodes=cost['physical_episodes'], simulated_seconds=cost['simulated_seconds'],
            control_samples=cost['control_samples'], episode_wall_seconds=cost['episode_wall_seconds'],
            fallen=sum(r['fallen'] for r in physical),
            stage_episodes={stage:len(rows) for stage,rows in continuation['stages'].items()},
            new_calibration_episodes=0, gradient_updates=0,
            offline_diagnostic_frames=cost['diagnostic_replay_frames'])
        continuation_capacity = {r['method']:dict(estimator=r['estimator_budget'],planner=r['planner_budget'],tracks=r['track_budget'])
                                 for r in continuation['stages'].get('validate',[])}
    totals = {key: sum(c[key] for c in costs.values())
              for key in ('episodes', 'simulated_seconds', 'episode_wall_seconds', 'fallen')}
    fusion = {key: sum(costs[name][key] for name in
                      ('fusion_results', 'fusion_fixed_results', 'joint_results', 'mapping_results', 'mapping_revision_results', 'navigation_reliability_results', 'selective_recall_results', 'dynamic_navigation_results', 'continuation_results') if name in costs)
              for key in ('episodes', 'simulated_seconds', 'control_samples', 'fallen')}
    sources = json.loads((ROOT / 'common/go2w/sources.json').read_text(encoding='utf-8'))
    policy_path = ROOT / 'common/go2w/vendor/policy/policy.pt'
    policy = torch.jit.load(str(policy_path), map_location='cpu').eval()
    policy_source = next(f for f in sources['files'] if f['local_path'] == 'vendor/policy/policy.pt')
    layers = [dict(name=name, shape=list(p.shape), parameters=p.numel())
              for name, p in policy.named_parameters()]
    h = HeadingState('adaptive')
    buffers = {key: dict(shape=list(value.shape), bytes=value.nbytes)
               for key, value in vars(h).items() if isinstance(value, np.ndarray)}
    return dict(
        external_pretraining=dict(origin=sources['policy_origin'], url=policy_source['url'],
            retrieved_utc=sources['retrieved_utc'], checkpoint_bytes=policy_path.stat().st_size,
            parameters=sum(p['parameters'] for p in layers), layers=layers,
            episodes=None, interaction_samples=None, gpu_hours=None,
            limitation='Training history is not available in the retained artifact; unknown is not zero.'),
        retained_stages=costs, retained_direction2_3_total=totals, fusion_total=fusion,
        this_audit=dict(new_navigation_episodes=0, new_calibration_episodes=0, gradient_updates=0),
        monetary_cost=dict(amount=None, currency=None,
            status='No retained billing or energy-cost measurement. Monetary expense is unknown, '
                'not zero; runtime and sample counts are reported separately.'),
        accounting='Totals cover retained direction 2/3 batches, not all historical direction 1 work. '
            'Six body-calibration episodes are reused, not recounted. Episode wall times are summed '
            'across workers, not elapsed batch time. Prior heading selection also consumed the state batch.',
        capacity=dict(
            plastic_sensory_mapping=mapping_capacity,
            registered_mapping=revision_capacity,
            navigation_reliability=reliability_capacity,
            selective_recall=recall_capacity,
            dynamic_navigation=dynamic_capacity,
            dynamic_continuation=continuation_capacity,
            information_value_five_groups='Same adaptive heading estimator, tracker, PI and frozen policy; '
                'truth assistance changes information, not learned model capacity. No new neural candidate.',
            adaptive=dict(active_state_scalars=2, covariance_stored_scalars=4,
                covariance_unique_scalars=3, source_inconsistency_scalars=2,
                effective_tuned_fields=['process_variance', 'reliability_tau']),
            prior_ring=dict(activity_scalars=32, activity_independent_degrees=31,
                source_inconsistency_scalars=2, gyro_bias_estimated=False,
                fixed_recurrence_entries=1024, learned_recurrence_entries=0,
                effective_tuned_fields=['cue_strength', 'reliability_tau']),
            shared_heading_time_alignment=dict(gyro_integral_scalars=1,
                maximum_history_values=10, maximum_history_timestamps=10),
            allocated_numpy_buffers=buffers,
            allocated_numpy_bytes=sum(v['bytes'] for v in buffers.values()),
            allocation_note='The unified class allocates the same arrays for adaptive and ring, '
                'including unused arrays. This is NumPy payload, not total RAM or active state capacity. '
                'Derived weights/heading readouts are not independent states. Shared navigation, sensor, '
                'PI and policy last-action buffers are outside these estimator counts.',
            capability_table=dict(knots=3, measured_values_per_knot=5, measured_values=15,
                information_value_online_capability_states=0, training_episodes=6,
                assistance='In the information-value experiments, current motor gain chooses/interpolates '
                    'the shared table; ordinary uses the nominal row. Joint-stage controllers instead '
                    'use online mode scores when capability readout is enabled.'),
            joint_ordinary=dict(modes=3, continuous_states_per_mode=8,
                active_state_scalars=24, covariance_stored_scalars=192,
                mode_probability_scalars=3, mode_probability_degrees=2,
                fitted_arx_coefficients=12, fitted_process_variances=5,
                gradient_trained_parameters=0),
            separated_ordinary=dict(active_state_scalars=5, covariance_stored_scalars=25,
                source_inconsistency_scalars=2, mode_probability_scalars=3,
                mode_probability_degrees=2, previous_twist_scalars=2,
                fitted_arx_coefficients=12, fitted_process_variances=5,
                gradient_trained_parameters=0),
            motion_only=dict(active_state_scalars=5, covariance_stored_scalars=25,
                source_inconsistency_scalars=2, mode_probability_scalars=0,
                previous_twist_scalars=0, fitted_arx_coefficients=0,
                inherited_process_variances_used=4, gradient_trained_parameters=0,
                new_physical_episodes=0,
                scope='Shared perception core extracted from the separated observer. State and '
                    'nominal-capability navigation outputs match in the targeted synthetic contract. '
                    'No claim of new physical validation, measured latency reduction, or less calibration.'),
            joint_alignment='Joint and separated filters also retain three timestamped snapshots and '
                'recent sensor/input values for a two-tick delay. Counts above exclude this replay '
                'storage and shared navigation/policy state; they are not whole-process RAM.',
            joint_comparison='The separated filter changes state count, cue-bias parameterization, '
                'kinematics and weighting together. Its advantage over this IMM is not an isolated '
                'state-separation ablation or evidence against all joint Bayesian estimators. '
                'The observer and planner-readout separated pair share capacity and parameters.',
            confounds='The prior 32-unit ring and two-state Kalman are not capacity matched; Kalman '
                'also estimates gyro bias. Their search budgets differed. Time-scale matching explains '
                'the main source-swap benefit, but does not establish equal-budget superiority of either.'))


def anatomy(cache, output):
    """Stream the full weight table once; retain edges between declared cell types."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.ipc as ipc

    started = time.perf_counter()
    annotations = pd.read_feather(cache / FILES['annotations'])
    columns = ['bodyId', 'type', 'instance', 'somaSide', 'somaNeuromere', 'statusLabel',
               'synonyms', 'hemibrainType', 'flywireType', 'mancType']
    neurons = annotations.loc[annotations['type'].str.match(TYPES, na=False), columns].copy()
    neurons = neurons.sort_values('bodyId').reset_index(drop=True)
    nt = pd.read_feather(cache / FILES['neurotransmitters'])
    nt_columns = ['body', 'predicted_nt', 'predicted_nt_confidence', 'ground_truth',
                  'celltype_predicted_nt', 'celltype_predicted_nt_confidence', 'consensus_nt']
    neurons = neurons.merge(nt[nt_columns], left_on='bodyId', right_on='body',
                            how='left', validate='one_to_one').drop(columns='body')
    ids = neurons['bodyId'].to_numpy()
    values = pa.array(ids)
    incoming = np.zeros(len(ids), dtype=np.int64)
    outgoing = np.zeros(len(ids), dtype=np.int64)
    selected = []
    rows_scanned = 0
    with pa.memory_map(str(cache / FILES['weights']), 'r') as source:
        reader = ipc.open_file(source)
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            pre, post, weight = (batch.column(k) for k in range(3))
            pre_mask, post_mask = pc.is_in(pre, value_set=values), pc.is_in(post, value_set=values)
            for bodies, mask, total in ((pre, pre_mask, outgoing), (post, post_mask, incoming)):
                matched = bodies.filter(mask).to_numpy()
                strength = weight.filter(mask).to_numpy()
                np.add.at(total, np.searchsorted(ids, matched), strength)
            both = pc.and_(pre_mask, post_mask)
            filtered = batch.filter(both)
            if filtered.num_rows:
                selected.append(filtered)
            rows_scanned += batch.num_rows
            if (i + 1) % 500 == 0:
                print(f'Connectivity: {i + 1}/{reader.num_record_batches} batches', flush=True)
    neurons['all_incoming_weight'] = incoming
    neurons['all_outgoing_weight'] = outgoing
    edges = pa.Table.from_batches(selected).to_pandas()
    types = neurons.set_index('bodyId')['type']
    edges['type_pre'] = edges['body_pre'].map(types)
    edges['type_post'] = edges['body_post'].map(types)
    edges = edges.sort_values(['body_pre', 'body_post']).reset_index(drop=True)
    grouped = edges.groupby(['type_pre', 'type_post']).agg(
        weight=('weight', 'sum'), edges=('weight', 'size'),
        connected_pre=('body_pre', 'nunique'), connected_post=('body_post', 'nunique')).reset_index()
    type_counts = neurons['type'].value_counts().sort_index().to_dict()
    in_by_type = neurons.groupby('type')['all_incoming_weight'].sum()
    out_by_type = neurons.groupby('type')['all_outgoing_weight'].sum()
    grouped['pre_count'] = grouped['type_pre'].map(type_counts)
    grouped['post_count'] = grouped['type_post'].map(type_counts)
    grouped['pre_output_fraction'] = grouped['weight'] / grouped['type_pre'].map(out_by_type)
    grouped['post_input_fraction'] = grouped['weight'] / grouped['type_post'].map(in_by_type)
    neurons.to_csv(output / 'malecns_neurons.csv', index=False)
    edges.to_csv(output / 'malecns_edges.csv', index=False)
    grouped.to_csv(output / 'malecns_type_edges.csv', index=False)
    existing = pd.read_csv(HERE / 'evidence/bluebell_to_named_walking_dns.csv')
    # Existing extract names are retained verbatim; compare only biological IDs/weights.
    old_keys = existing[['body_pre', 'body_post', 'weight']]
    comparison = old_keys.merge(edges[['body_pre', 'body_post', 'weight']],
                                on=['body_pre', 'body_post'], how='left', suffixes=('_old', '_current'))
    matched = int((comparison['weight_old'] == comparison['weight_current']).sum())
    return dict(dataset='male-cns:v1.0; minconf 0.5 flat connectome',
        selection_regex=TYPES, annotated_bodies=len(annotations), selected_bodies=len(neurons),
        rows_scanned=rows_scanned, selected_edges=len(edges), type_counts=type_counts,
        source_files={key: dict(name=name, bytes=(cache / name).stat().st_size,
            url='https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/' + name)
            for key, name in FILES.items()},
        old_bluebell_extract=dict(edges=len(old_keys), exact_weight_matches=matched),
        elapsed_seconds=time.perf_counter()-started,
        boundaries=['Anatomical weights are synapse counts at the release confidence threshold, '
            'not functional strengths, delays, plasticity, reliability or fault labels.',
            'Neurotransmitter ground_truth is a release annotation, not a new per-cell measurement. '
            'Predicted transmitter and confidence are retained separately; receptor-specific signs are unknown.',
            'Flat edges contain no neuropil or synapse location; this query cannot identify compartment-specific pathways.',
            'Only declared types are retained. Fractions use all incoming/outgoing edges for those bodies, '
            'including partners outside this selection. Missing direct edges do not rule out indirect paths.',
            'Annotations include incompletely reviewed neurons; statusLabel is preserved. EPGt is not pooled with EPG.',
            'These anatomical data are not wired into the existing cosine ring or the navigation controllers.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT.parent / 'data_cache/male_cns_v1_0')
    parser.add_argument('--output', type=Path, default=HERE / 'evidence/fusion_audit')
    parser.add_argument('--cost-only', action='store_true',
                        help='Refresh cost/capacity from results; preserve any existing anatomy query.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'audit.json'
    if args.cost_only and path.exists():
        result = json.loads(path.read_text(encoding='utf-8'))
    else:
        result = dict(created_utc=datetime.now(timezone.utc).isoformat())
    result.update(cost_capacity(), cost_updated_utc=datetime.now(timezone.utc).isoformat())
    if not args.cost_only:
        result['anatomy'] = anatomy(args.cache, args.output)
    save_json(args.output / 'audit.json', result)
    print(json.dumps(dict(parameters=result['external_pretraining']['parameters'],
        retained_episodes=result['retained_direction2_3_total']['episodes'],
        fusion_episodes=result['fusion_total']['episodes'],
        anatomy_bodies=result.get('anatomy', {}).get('selected_bodies')), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
