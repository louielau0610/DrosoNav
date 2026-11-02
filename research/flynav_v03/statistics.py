"""Scene-paired uncertainty; frames and repeated training seeds are not subjects."""
import numpy as np


def paired_scene_interval(rows, arm_a, arm_b, metric, arm_key='model', replicates=500, seed=303):
    """Caller filters stage/condition; seed replicas are averaged within each scene."""
    means=[]
    for arm in (arm_a,arm_b):
        grouped={}
        for row in rows:
            if row[arm_key]==arm:
                grouped.setdefault(int(row['scene']),[]).append(float(row[metric]))
        means.append({scene:np.mean(values) for scene,values in grouped.items()})
    if set(means[0])!=set(means[1]) or not means[0]:
        raise ValueError('Paired inference requires the same nonempty set of independent scenes.')
    scenes=sorted(means[0])
    difference=np.array([means[0][s]-means[1][s] for s in scenes])
    rng=np.random.default_rng(seed)
    samples=difference[rng.integers(len(scenes),size=(replicates,len(scenes)))].mean(1)
    return dict(arm_a=arm_a,arm_b=arm_b,metric=metric,scenes=len(scenes),
        mean_difference=float(difference.mean()),lower=float(np.quantile(samples,.025)),
        upper=float(np.quantile(samples,.975)),interpretation='descriptive_scene_bootstrap_95_percent')
