"""Independent numerical check of the published split direction-attractor.

Not a rerun of the authors' saved random compass or their figure. The cell
counts, circular connectivity and gated-demo constants follow their public
notebook; our piecewise compass is declared in the output configuration.
"""
import numpy as np


def run(folder):
    dt = .001
    h_angles = np.linspace(-np.pi, np.pi, 30, endpoint=False)
    p_angles = np.linspace(0, 2*np.pi, 18, endpoint=False)
    separation = np.arccos(np.cos(h_angles[:, None]-p_angles[None]))
    hp = np.exp(-separation**2/(2*.25**2))
    hp /= hp.max()
    ph = hp.T.copy()
    time = np.arange(0., 24., dt)
    compass = np.where(time < 8., -.7, np.where(time < 16., .9, -1.6))
    inhibition = np.where((time >= 4.) & (time < 14.), 0., -5.)
    inhibition[time >= 20.] = 0.
    r, velocity, synapse = [np.zeros(49) for _ in range(3)]
    a = np.r_[np.full(30, 4.63), np.full(18, .64), 4.63]
    recorded = []
    for k, t in enumerate(time):
        drive = 2*(np.cos(p_angles-compass[k])+1)/2
        update = np.r_[7*hp@synapse[30:48]-synapse[-1]+inhibition[k],
                       7*ph@synapse[:30]-synapse[-1]+drive,
                       4*(synapse[:30].sum()+synapse[30:48].sum())]
        new_r = np.maximum(0., r+dt*(-10*r+update))
        new_r[:48] = np.minimum(1., new_r[:48])
        new_velocity = velocity+dt*(-(a+25)*velocity+a*25*(r-synapse))
        synapse = synapse+dt*velocity
        r, velocity = new_r, new_velocity
        if k % 20 == 0:
            recorded.append(np.r_[t, compass[k], inhibition[k], r])
    trace = np.array(recorded)
    pred = p_angles[np.argmax(trace[:, 3+30:3+48], axis=1)]
    error = lambda a, b: abs(np.arctan2(np.sin(a-b), np.cos(a-b)))
    metrics = {
        "following_error_rad": float(np.mean(error(pred[(trace[:, 0]>2)&(trace[:, 0]<4)], -.7))),
        "held_old_direction_error_rad": float(np.mean(error(pred[(trace[:, 0]>11)&(trace[:, 0]<14)], -.7))),
        "rewritten_direction_error_rad": float(np.mean(error(pred[trace[:, 0]>22], -1.6))),
        "max_activity": float(trace[:, 3:].max()),
        "seconds": 24., "dt_s": dt,
        "source": "https://github.com/nagellab/Lanzetal2025/blob/main/model_code/recurrent_python_clean.ipynb",
        "changes": "Own compass/gate schedule; no figure replication; independent implementation."
    }
    np.savez_compressed(folder/"author_mechanism.npz", trace=trace, decoded=pred)
    return metrics
