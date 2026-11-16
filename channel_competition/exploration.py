"""Small editable development suite, not an independent paper benchmark."""
import numpy as np


def exploration_cases():
    """24 cases per family: four layouts/events and six geometry/noise variants."""
    patterns = {
        'static': ('staggered', 'narrow_passage', 'two_routes', 'offset_goal'),
        'dynamic': ('crossing', 'head_on', 'opposing_crossings', 'stop_restart'),
        'mixed': ('corridor_crossing', 'occluded_crossing', 'blocked_reopen', 'chain_head_on')}
    cases = []
    for variant in range(6):
        for pattern_index in range(4):
            for family_index, (family, names) in enumerate(patterns.items()):
                seed = 85100+family_index*100+pattern_index*10+variant
                rng = np.random.default_rng(seed)
                pattern = names[pattern_index]
                length = float(rng.uniform(7.2, 9.))
                start_y = float(rng.uniform(-.25, .25))
                goal_y = float(rng.uniform(-.8, .8))
                mirror = 1 if variant % 2 == 0 else -1
                if pattern == 'offset_goal': goal_y = mirror*1.3
                count = 3+variant % 2
                objects = []

                def path_y(x):
                    return start_y+(goal_y-start_y)*x/length

                def add(x, y, half=(.23, .28), motion=None):
                    obj = dict(name=f'object_{len(objects)}', center=[float(x), float(y)],
                               half_size=list(half))
                    if motion is not None: obj['motion'] = motion
                    objects.append(obj)

                def motion(times, offsets, repeat=False):
                    return dict(times=list(map(float, times)), offsets=offsets, repeat=repeat)

                def crossing(x, side, delay):
                    duration = float(rng.uniform(5., 8.))
                    span = side*1.7
                    add(x, path_y(x)+span, motion=motion(
                        [0, delay, delay+duration, delay+2*duration],
                        [[0, 0], [0, 0], [0, -2*span], [0, 0]], True))

                xs = np.linspace(2., length-1.6, count)+rng.uniform(-.18, .18, count)
                if family == 'static':
                    if pattern in ('staggered', 'offset_goal'):
                        for j, x in enumerate(xs):
                            add(x, path_y(x)+mirror*(-1)**j*float(rng.uniform(.2, .5)))
                    elif pattern == 'narrow_passage':
                        x = length*.46
                        gap = float(rng.uniform(.95, 1.5))
                        for side in (-1, 1):
                            add(x, path_y(x)+side*(gap/2+.16), (.55, .16))
                        add(length*.76, path_y(length*.76)+mirror*.45)
                        if count == 4: add(length*.24, path_y(length*.24)-mirror*.65)
                    else:
                        for dx, dy in ((-.3, 0), (.25, -.55), (.25, .55)):
                            x = length*.48+dx
                            add(x, path_y(x)+dy, (.2, .22))
                        if count == 4: add(length*.78, path_y(length*.78)+mirror*.6)
                elif family == 'dynamic':
                    for j, x in enumerate(xs):
                        if pattern == 'crossing':
                            crossing(x, mirror, .8+j*1.3+float(rng.uniform(0., 1.5)))
                        elif pattern == 'opposing_crossings':
                            crossing(x, mirror*(-1)**j, .5+j*2.+float(rng.uniform(0., 1.)))
                        elif pattern == 'head_on':
                            x = length*.48+j*.85
                            delay = .5+j*1.5
                            add(x, path_y(x)+mirror*(j-(count-1)/2)*.5, motion=motion(
                                [0, delay, delay+7., delay+14.],
                                [[0, 0], [0, 0], [-3., 0], [0, 0]], True))
                        else:
                            side = mirror*(-1)**j
                            delay = 1.+j*2.
                            pause = float(rng.uniform(2., 4.))
                            add(x, path_y(x)+side*1.6, motion=motion(
                                [0, delay, delay+3., delay+3.+pause, delay+6.+pause],
                                [[0, 0], [0, 0], [0, -side*1.6], [0, -side*1.6], [0, -side*3.2]]))
                elif pattern == 'corridor_crossing':
                    x = length*.45
                    gap = float(rng.uniform(1.2, 1.6))
                    for side in (-1, 1): add(x, path_y(x)+side*(gap/2+.12), (.65, .12))
                    crossing(length*.62, mirror, 2.+float(rng.uniform(0., 2.)))
                    if count == 4: add(length*.82, path_y(length*.82)-mirror*.6)
                elif pattern == 'occluded_crossing':
                    x = length*.33
                    add(x, path_y(x)+mirror*.5, (.3, .5))
                    crossing(length*.51, mirror, 2.+float(rng.uniform(0., 2.)))
                    add(length*.76, path_y(length*.76)-mirror*.4)
                    if count == 4: crossing(length*.83, -mirror, 7.)
                elif pattern == 'blocked_reopen':
                    x = length*.5
                    for side in (-1, 1): add(x, path_y(x)+side*1.1, (.5, .15))
                    reopen = float(rng.uniform(7., 12.))
                    add(x, path_y(x), (.25, .35), motion(
                        [0, reopen, reopen+3.], [[0, 0], [0, 0], [0, mirror*1.8]]))
                    if count == 4: add(length*.8, path_y(length*.8)-mirror*.5)
                else:
                    for fraction, side in ((.3, mirror), (.65, -mirror)):
                        x = length*fraction
                        add(x, path_y(x)+side*.35)
                    x = length*.82
                    add(x, path_y(x)+mirror*.15, motion=motion(
                        [0, 2., 10., 13., 21.], [[0, 0], [0, 0], [-3., 0], [-3., 0], [0, 0]], True))
                    if count == 4: add(length*.5, path_y(length*.5)+mirror*.9)
                spec = dict(name=f'explore_{family}_{pattern}_v{variant+1:02d}', family=family,
                    pattern=pattern, variant=variant+1, length=length, occlusion=True,
                    start=[0., start_y, float(rng.uniform(-.18, .18))], goal=[length, goal_y, 0.],
                    limits=[-1., length+1.3, -2.8, 2.8], objects=objects)
                cases.append(dict(seed=seed, spec=spec))
    return cases


def mixed_sequence_cases():
    """24 editable tasks: four/five static walls plus two moving obstacles."""
    cases=[]
    for pattern_index,pattern in enumerate(('crossing_pair','opposing_pair','stop_restart','head_on_pair')):
        for variant in range(6):
            seed=94100+pattern_index*10+variant
            rng=np.random.default_rng(seed)
            side=1 if variant%2==0 else -1
            count=5 if variant<4 else 4
            length=2.8*(count+1)
            objects=[dict(name=f'barrier_{j+1}',center=[2.8*(j+1),side*(-1)**j*1.35],
                          half_size=[.22,1.45]) for j in range(count)]
            speed=(.35,.55,.75)[variant//2]
            for j,x in enumerate((4.2,9.8)):
                direction=side*(-1 if pattern=='opposing_pair' and j else 1)
                encounter=(8.,18.)[j]+float(rng.uniform(-1.,1.))
                if pattern=='head_on_pair':
                    duration=1.2/speed;delay=max(.2,encounter-duration/2.)
                    times=[0.,delay,delay+duration,delay+2*duration]
                    offsets=[[.6,0.],[.6,0.],[-.6,0.],[.6,0.]]
                    center=[x,-side*(-1)**j*.3]
                else:
                    duration=3.4/speed;delay=max(.2,encounter-duration/2.)
                    center=[x,direction*1.7]
                    times=[0.,delay,delay+duration,delay+2*duration]
                    offsets=[[0.,0.],[0.,0.],[0.,-direction*3.4],[0.,0.]]
                    if pattern=='stop_restart':
                        pause=1.5+.5*j
                        times=[0.,delay,delay+duration/2.,delay+duration/2.+pause,
                               delay+duration+pause,delay+2*duration+pause]
                        offsets=[[0.,0.],[0.,0.],[0.,-direction*1.7],[0.,-direction*1.7],
                                 [0.,-direction*3.4],[0.,0.]]
                objects.append(dict(name=f'moving_{j+1}',center=center,half_size=[.22,.28],
                    motion=dict(times=times,offsets=offsets,repeat=True)))
            spec=dict(name=f'mixed_sequence_{pattern}_v{variant+1:02d}',family='mixed',pattern=pattern,
                variant=variant+1,mirror=side,length=length,occlusion=True,
                start=[0.,float(rng.uniform(-.12,.12)),float(rng.uniform(-.12,.12))],
                goal=[length,float(rng.uniform(-.12,.12)),0.],limits=[-1.,length+1.3,-2.8,2.8],
                objects=objects)
            cases.append(dict(seed=seed,spec=spec))
    return cases


def separated_motion_cases():
    """Four development probes separating motion response from static passages.

    Reuse the first crossing/head-on motion schedules and sensor seeds. Each
    pair has the same start, goal and bounds; only five later static walls differ.
    Different visibility/trajectories need not produce identical sensor noise.
    """
    from copy import deepcopy
    cases=[]
    for source in mixed_sequence_cases():
        original=source['spec']
        if original['variant']!=1 or original['pattern'] not in ('crossing_pair','head_on_pair'):
            continue
        for static in (False,True):
            spec=deepcopy(original)
            spec['name']=f"separated_{original['pattern']}_{'mixed' if static else 'dynamic'}"
            spec['family']='mixed' if static else 'dynamic'
            spec['length']=27.2;spec['goal'][0]=27.2;spec['limits'][1]=28.5
            spec['objects']=[o for o in spec['objects'] if 'motion' in o]
            if static:
                spec['objects'] += [dict(name=f'barrier_{j+1}',center=[13.2+2.8*j,(-1)**j*1.35],
                                        half_size=[.22,1.45]) for j in range(5)]
            cases.append(dict(seed=source['seed'],spec=spec))
    return cases


def progressive_motion_cases():
    """Eight authored development cases, one change from the spaced crossing pair.

    Each condition has a reflected counterpart. Keep the existing motion speed,
    goal, body interface and five-wall count; vary spacing, motion or mover count.
    """
    from copy import deepcopy
    base=separated_motion_cases()[1]
    cases=[]
    for change in ('near_static','opposing','pause','third_mover'):
        for mirror in (1,-1):
            case=deepcopy(base);spec=case['spec']
            case['seed']=94100+(mirror<0)
            spec.update(name=f"progressive_{change}_{'right' if mirror==1 else 'left'}",
                        pattern=change,mirror=mirror)
            if change=='near_static':
                for obj in spec['objects']:
                    if 'motion' not in obj:obj['center'][0]-=1.2
            elif change=='opposing':
                obj=spec['objects'][1]
                obj['center'][1]*=-1
                for offset in obj['motion']['offsets']:offset[1]*=-1
            elif change=='pause':
                motion=spec['objects'][0]['motion'];_,delay,end,returned=motion['times']
                halfway=(delay+end)/2.
                motion['times']=[0.,delay,halfway,halfway+1.5,end+1.5,returned+1.5]
                motion['offsets']=[[0.,0.],[0.,0.],[0.,-1.7],[0.,-1.7],[0.,-3.4],[0.,0.]]
            else:
                duration=3.4/.35;delay=12.-duration/2.
                spec['objects'].append(dict(name='moving_3',center=[7.,-1.7],half_size=[.22,.28],
                    motion=dict(times=[0.,delay,delay+duration,delay+2*duration],
                                offsets=[[0.,0.],[0.,0.],[0.,3.4],[0.,0.]],repeat=True)))
            if mirror<0:
                spec['start'][1]*=-1;spec['start'][2]*=-1;spec['goal'][1]*=-1
                for obj in spec['objects']:
                    obj['center'][1]*=-1
                    if 'motion' in obj:
                        for offset in obj['motion']['offsets']:offset[1]*=-1
            cases.append(case)
    return cases


def turning_cases():
    """Paired development layouts: stretch Y, then force alternating passages.

    The short and elongated blocks permit an outer bypass. Alternating barriers
    meet the map boundary, so a safe traversal must change passage side. Longer
    chains also change travel distance; they are exploration, not a count ablation.
    The final pair adds physical sidewalls to expose attempts to leave the area.
    """
    layouts = (
        ('short_3', 3, .30, .28),
        ('elongated_3', 3, .45, .85),
        ('alternating_3', 3, 1.50, 1.30),
        ('deep_3', 3, 1.25, 1.55),
        ('deep_4', 4, 1.25, 1.55),
        ('deep_6', 6, 1.25, 1.55),
        ('walled_3', 3, 1.25, 1.55))
    cases = []
    for index, (pattern, count, offset, half_y) in enumerate(layouts):
        length = 2.5*(count+1)
        for mirror, label in ((1, 'lower_first'), (-1, 'upper_first')):
            objects = [dict(name=f'barrier_{j}', center=[2.5*(j+1), mirror*(-1)**(j+1)*offset],
                            half_size=[.22, half_y]) for j in range(count)]
            if pattern == 'walled_3':
                objects += [dict(name=f'sidewall_{label}', center=[length/2, side*2.95],
                                 half_size=[length/2+1., .15])
                            for side, label in ((-1, 'lower'), (1, 'upper'))]
            spec = dict(name=f'turning_{pattern}_{label}', family='static', pattern=pattern,
                mirror=mirror, length=length, occlusion=True, start=[0., 0., 0.],
                goal=[length, 0., 0.], limits=[-1., length+1.3, -2.8, 2.8], objects=objects)
            cases.append(dict(seed=87100+index, spec=spec))
    return cases


def exploration_summary(rows):
    """Descriptive development results; overlapping failure categories stay separate."""
    groups = {}
    for key in ('family', 'pattern'):
        for name in sorted({row[key] for row in rows}):
            subset = [row for row in rows if row[key] == name]
            safe = [row for row in subset if row['safe_completed']]
            groups[f'{key}/{name}'] = dict(episodes=len(subset),
                safe_completed=len(safe), physically_arrived=sum(r['physically_arrived'] for r in subset),
                collisions=sum(r['collision'] for r in subset),
                safety_violations=sum(r['safety_violation'] for r in subset),
                falls=sum(r['fallen'] for r in subset),
                incomplete=sum(not r['reported_complete'] for r in subset),
                safe_time_median_s=float(np.median([r['elapsed_s'] for r in safe])) if safe else None,
                safe_path_median_m=float(np.median([r['path_length_m'] for r in safe])) if safe else None,
                rotation_without_progress_median_s=float(np.median(
                    [r['motion_quality'].get('rotating_without_progress_s', 0.) for r in subset])))
    return dict(role='Capability exploration with one existing checkpoint; no baseline or causal advantage claim.',
                groups=groups)
