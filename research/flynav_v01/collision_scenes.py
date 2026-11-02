"""Physical sphere contacts and pinhole images; geometry never enters the model."""
import numpy as np


def contact_time(position, velocity, radius, horizon):
    """First sphere contact in [0, horizon], or infinity (continuous time)."""
    p, v = np.asarray(position, float), np.asarray(velocity, float)
    c = p @ p - radius * radius
    if c <= 0:
        return 0.
    a, b = v @ v, p @ v
    discriminant = b * b - a * c
    if a == 0 or discriminant < 0:
        return float('inf')
    t = (-b - np.sqrt(discriminant)) / a
    return float(t) if 0 <= t <= horizon else float('inf')


def label_scene(scene, config):
    times = [contact_time(o['position'], o['velocity'], o['radius'] + config['robot_radius_m'],
                          config['horizon_seconds']) for o in scene['objects']]
    first = min(times)
    return int(np.isfinite(first)), float(first) if np.isfinite(first) else None


def make_scenes(config):
    """Disjoint base groups, each containing contact and near-miss trajectories."""
    rng = np.random.default_rng(config['seed'])
    scenes, gid = [], 0
    conditions = config['conditions']
    for split, count in config['split_groups'].items():
        for i in range(count):
            condition = conditions[i % len(conditions)]
            radius = float(rng.uniform(*config['object_radius_m']))
            speed = float(rng.uniform(*config['speed_mps']))
            tca = float(rng.uniform(*config['closest_time_seconds']))
            phase = rng.uniform(0, 2 * np.pi, 3).tolist()
            seed = int(rng.integers(0, 2**31))
            side = -1 if (i // len(conditions)) % 2 else 1
            summed_radius = radius + config['robot_radius_m']
            impacts = [summed_radius + float(rng.uniform(*config['negative_clearance_m'])),
                       summed_radius * float(rng.uniform(*config['positive_impact_fraction']))]
            for expected, impact in enumerate(impacts):
                objects = [dict(position=[side * impact, 0., speed * tca], velocity=[0., 0., -speed],
                                radius=radius, phase=phase)]
                if condition == 'occlusion':
                    objects.append(dict(position=[side * .25, 0., .65], velocity=[0., 0., 0.],
                                        radius=.13, phase=[1., 2., 3.]))
                if condition == 'multi_object':
                    objects.append(dict(position=[-side * .7, .2, 1.5], velocity=[side * .15, 0., -.1],
                                        radius=.2, phase=[2., 1., 0.]))
                scene = dict(id=f'{split}_{gid:04d}_{expected}', group=gid, split=split,
                             condition=condition, texture_seed=seed, objects=objects)
                label, time = label_scene(scene, config)
                if label != expected:
                    raise ValueError('Generated contact/near-miss geometry disagrees with intended pair.')
                scene.update(label=label, contact_seconds=time)
                scenes.append(scene)
            gid += 1
    return scenes


def render_scene(scene, config, image_shape):
    """Yield causal frames with real depth occlusion; no oracle optical flow."""
    h, w = image_shape
    yy, xx = np.mgrid[:h, :w]
    focal = w / (2 * np.tan(np.deg2rad(config['fov_degrees']) / 2))
    rays = np.stack([(xx - (w - 1) / 2) / focal, (yy - (h - 1) / 2) / focal,
                     np.ones((h, w))], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rng = np.random.default_rng(scene['texture_seed'])
    phase = rng.uniform(0, 2 * np.pi, 3)
    times = (np.arange(config['frames']) - config['frames'] + 1) / config['fps']
    for t in times:
        yaw = config['yaw_radians_per_second'] * t if scene['condition'] == 'camera_yaw' else 0.
        rotation = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0],
                             [-np.sin(yaw), 0, np.cos(yaw)]])
        direction = rays @ rotation.T
        bg = direction * (8. / direction[..., 2])[..., None]
        drift = config['background_speed_mps'] * t if scene['condition'] == 'background_motion' else 0.
        frame = .55 + .10 * np.sin(5 * (bg[..., 0] - drift) + phase[0]) * np.cos(5 * bg[..., 1] + phase[1])
        depth = 8. / direction[..., 2]
        if scene['condition'] == 'low_texture':
            frame[:] = .55
        for obj in scene['objects']:
            center = np.asarray(obj['position']) + t * np.asarray(obj['velocity'])
            dot = direction @ center
            disc = dot * dot - (center @ center - obj['radius'] ** 2)
            distance = dot - np.sqrt(np.maximum(disc, 0))
            hit = (disc >= 0) & (distance > 0) & (distance < depth)
            local = (direction * distance[..., None] - center) / obj['radius']
            ph = obj['phase']
            texture = .35 + .13 * np.sin(5 * local[..., 0] + ph[0]) * np.cos(5 * local[..., 1] + ph[1])
            texture += .06 * np.sin(7 * local[..., 2] + ph[2])
            if scene['condition'] == 'low_texture':
                texture[:] = .35
            frame[hit] = texture[hit]
            depth[hit] = distance[hit]
        if scene['condition'] == 'darkening':
            frame -= config['darkening_per_second'] * (t - times[0])
        if scene['condition'] == 'noise':
            frame += rng.normal(0, config['noise_std'], frame.shape)
        yield np.clip(frame, 0, 1)
