"""Matched initial appearance; future contact changed by velocity, not position."""
import numpy as np

from research.flynav_v01.collision_scenes import label_scene, render_scene


def make_counterfactuals(config):
    rng = np.random.default_rng(config['scene_seed'])
    scenes, gid = [], 0
    duration = (config['frames'] - 1) / config['fps']
    for split, count in config['split_groups'].items():
        for i in range(count):
            condition = config['conditions'][i % 10]
            side = 1 if (i // 10) % 2 else -1
            x = side * rng.uniform(0., .1) if condition == 'frontal' else side * rng.uniform(.2, .5)
            start = np.array([x, rng.uniform(-.1, .1), rng.uniform(*config['start_z_m'])])
            radius = float(rng.uniform(*config['object_radius_m']))
            tca = duration + rng.uniform(*config['plane_crossing_seconds_after_observation'])
            impact = side * rng.uniform(0., .5 * (radius + config['robot_radius_m']))
            positive_velocity = (np.array([impact, 0, 0]) - start) / tca
            negative_velocity = (np.array([side*(radius+config['robot_radius_m']+rng.uniform(.3,.6)), 0, 0]) - start) / tca
            if condition == 'receding':
                negative_velocity = np.array([0., 0., abs(positive_velocity[2])])
            if condition in ('pass_by', 'partial_occlusion'):
                negative_velocity = np.array([side*rng.uniform(.5, .9), 0., 0.])
            phase = rng.uniform(0, 2*np.pi, 3).tolist()
            texture_seed = int(rng.integers(0, 2**31))
            for expected, velocity in enumerate([negative_velocity, positive_velocity]):
                objects = [dict(position=(start + duration * velocity).tolist(), velocity=velocity.tolist(),
                                radius=radius, phase=phase)]
                if condition == 'partial_occlusion':
                    foreground = start * (.8 / start[2]) + np.array([side*.08, 0, 0])
                    objects.append(dict(position=foreground.tolist(), velocity=[0,0,0], radius=.13, phase=[1,2,3]))
                if condition == 'multiple_obstacles':
                    objects.append(dict(position=[-side*.7,.25,1.7], velocity=[0,0,-.05], radius=.2, phase=[2,1,0]))
                render_condition = {'background_translation':'background_motion', 'camera_rotation':'camera_yaw',
                                    'partial_occlusion':'occlusion', 'multiple_obstacles':'multi_object'}.get(condition, condition)
                scene = dict(id=f'{split}_{gid:04d}_{expected}', group=gid, split=split, condition=render_condition,
                             category=condition, texture_seed=texture_seed, objects=objects)
                label, contact = label_scene(scene, config)
                if label != expected:
                    raise ValueError('Counterfactual geometry failed contact/clearance construction.')
                scene.update(label=label, contact_seconds=contact)
                scenes.append(scene)
            gid += 1
    return scenes


def frames(scene, config, shape):
    return render_scene(scene, config, shape)
