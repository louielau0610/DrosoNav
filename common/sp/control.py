"""Go2 joint dynamics, analytic IK and a goal-blind common posture controller."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

LEGS = ("FL", "RL", "FR", "RR")
SIDE = np.array([1., 1., -1., -1.])
HIP = np.array([[.1934, .0465, 0.], [-.1934, .0465, 0.],
                [.1934, -.0465, 0.], [-.1934, -.0465, 0.]])
ASSETS = Path(__file__).parent/"assets"


@dataclass
class Settings:
    dt: float = .002
    control_dt: float = .01
    policy_dt: float = .02
    height: float = .30
    frequency: float = 3.0
    duty: float = .70
    lift: float = .055
    scale: float = 1.5
    kp: float = 65.
    kd: float = 2.0
    motor_tau: float = .008
    friction: float = .8


def make_model(settings, visual=False, obstacles=()):
    tree = ET.parse(ASSETS/"go2.xml")
    root = tree.getroot()
    if not visual:
        for body in root.findall(".//body"):
            for geom in list(body.findall("geom")):
                if geom.get("class") == "visual": body.remove(geom)
        for mesh in list(root.find("asset").findall("mesh")): root.find("asset").remove(mesh)
    root.find("compiler").set("meshdir", str((ASSETS/"assets").resolve()))
    option = root.find("option"); option.set("timestep", str(settings.dt)); option.set("integrator", "implicitfast")
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="20 20 .1", rgba=".65 .7 .75 1",
                  friction=f"{settings.friction} .02 .001", condim="3")
    ET.SubElement(world, "light", pos="0 -3 5", dir="0 .5 -1", directional="true")
    for obstacle in obstacles:
        ET.SubElement(world, "geom", name=obstacle["name"], type="box",
                      pos=" ".join(map(str, obstacle["pos"])),
                      size=" ".join(map(str, obstacle["size"])),
                      rgba=".8 .3 .2 1", margin="0.001", condim="3")
    for leg in LEGS:
        body = root.find(f".//body[@name='{leg}_calf']")
        ET.SubElement(body, "site", name=f"{leg}_toe", pos="-.002 0 -.213", size=".006", rgba="1 .2 .1 1")
    ET.SubElement(root.find(".//body[@name='base']"), "site", name="study_imu", size=".001")
    sensors = ET.SubElement(root, "sensor")
    ET.SubElement(sensors, "accelerometer", name="study_acc", site="study_imu")
    ET.SubElement(sensors, "gyro", name="study_gyro", site="study_imu")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def ik(feet):
    """Go2 MJCF geometry: lateral .0955, thigh .213, calf endpoint(-.002,0,-.213)."""
    v = feet-HIP
    x, y, z = v.T
    down = -np.sqrt(np.maximum(y*y+z*z-.0955**2, .01**2))
    abduction = np.arctan2(z, y)-np.arctan2(down, SIDE*.0955)
    abduction = np.arctan2(np.sin(abduction), np.cos(abduction))
    calf = np.hypot(.213, .002)
    c = np.clip((x*x+down*down-.213**2-calf**2)/(2*.213*calf), -.9999, .9999)
    knee_eff = -np.arccos(c)
    thigh = np.arctan2(-x, -down)-np.arctan2(calf*np.sin(knee_eff), .213+calf*np.cos(knee_eff))
    return np.stack([abduction, thigh, knee_eff-np.arctan2(.002, .213)], -1)


def rpy(rotation):
    return np.array([np.arctan2(rotation[2, 1], rotation[2, 2]),
                     np.arcsin(np.clip(-rotation[2, 0], -1., 1.)),
                     np.arctan2(rotation[1, 0], rotation[0, 0])])


class Go2Plant:
    """All base motion is simulated; no external torso support or root pose writes."""
    def __init__(self, settings=None, visual=False, obstacles=()):
        self.c = settings or Settings()
        self.model = make_model(self.c, visual, obstacles); self.data = mujoco.MjData(self.model)
        m = self.model
        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.sites = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{l}_toe") for l in LEGS])
        self.geoms = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, l) for l in LEGS])
        m.geom_friction[self.geoms, 0] = self.c.friction
        self.joints = np.array([[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{j}_joint")
                                for j in ("hip", "thigh", "calf")] for l in LEGS])
        self.qadr, self.vadr = m.jnt_qposadr[self.joints], m.jnt_dofadr[self.joints]
        self.act = np.array([[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{l}_{j}")
                             for j in ("hip", "thigh", "calf")] for l in LEGS])
        self.mass = float(m.body_mass.sum())
        self.jac = np.zeros((3, m.nv)); self.velocity = np.zeros(6)
        self.torque = np.zeros(m.nu); self.phase0 = 0.
        self.last_qref = None
        self.filtered_activity = np.tile([1., 0.], (4, 1))

    def reset(self, phase0=0.):
        mujoco.mj_resetData(self.model, self.data)
        self.model.geom_friction[self.geoms, 0] = self.c.friction
        self.phase0 = phase0
        self.data.qpos[2] = self.c.height
        self.data.qpos[3] = 1.
        feet = HIP.copy(); feet[:, 0] -= .025; feet[:, 1] += SIDE*.0955; feet[:, 2] = -.278
        self.data.qpos[self.qadr] = ik(feet)
        self.torque[:] = 0.; self.last_qref = self.data.qpos[self.qadr].copy()
        self.last_nominal_qref = self.last_qref.copy()
        self.filtered_activity[:] = [1., 0.]
        mujoco.mj_forward(self.model, self.data)

    def body_state(self):
        rotation = self.data.xmat[self.base].reshape(3, 3)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base, self.velocity, 0)
        return rotation, rpy(rotation), rotation.T@self.velocity[3:], rotation.T@self.velocity[:3]

    def gait(self, time):
        u = (time*self.c.frequency+np.array([0., .5, .5, 0.])+self.phase0) % 1.
        stance = u < self.c.duty
        swing = np.clip((u-self.c.duty)/(1-self.c.duty), 0., 1.)
        smooth = 10*swing**3-15*swing**4+6*swing**5
        cosine = np.where(stance, 1-2*u/self.c.duty, -1+2*smooth)
        lift = self.c.lift*np.sin(np.pi*swing)**2
        return u, stance, cosine, lift

    def feet(self):
        rotation = self.data.xmat[self.base].reshape(3, 3)
        return (self.data.site_xpos[self.sites]-self.data.xpos[self.base])@rotation

    def contact(self):
        touch = np.zeros(4)
        for con in self.data.contact:
            for j, geom in enumerate(self.geoms):
                if geom == con.geom1 or geom == con.geom2: touch[j] = 1.
        return touch

    def observe(self, heading, speed, time):
        rotation, angles, velocity, omega = self.body_state()
        u, _, cosine, _ = self.gait(time)
        error = heading-angles[2]
        global_obs = np.array([np.sin(error), np.cos(error), velocity[0]/.5,
                              velocity[1]/.5, omega[2], speed/.5, (speed-velocity[0])/.5], np.float32)
        q = (self.feet()[:, 0]-HIP[:, 0]-.02)/self.c.scale
        slip = []
        for site in self.sites:
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, int(site), self.velocity, 0)
            slip.append((rotation.T@self.velocity[3:])[0]/.6)
        local = np.stack([q/.06, slip, self.contact(), np.sin(2*np.pi*u), cosine], -1).astype(np.float32)
        return global_obs[None], local[None]

    def low_level(self, activity, time, standing=False, feedback=None):
        """Receives S/P intent and measured state only, never heading/speed demand."""
        c, m, d = self.c, self.model, self.data
        rotation, angles, velocity, omega = self.body_state()
        _, stance, cosine, lift = self.gait(time)
        if standing:
            stance[:], cosine[:], lift[:] = True, 0., 0.
        self.filtered_activity += (1-np.exp(-c.control_dt/.08))*(activity-self.filtered_activity)
        short, extend = self.filtered_activity.T
        longitudinal = c.scale*(-.03*short+(.03-.03*short+.04*extend)*cosine)
        feet = HIP.copy()
        feet[:, 0] += .02+.04*velocity[0]+longitudinal
        feet[:, 1] += SIDE*.0955+.05*velocity[1]
        feet[:, 2] = -c.height+.022+lift
        # Remove measured roll/pitch from the desired ground-aligned foot geometry.
        yaw = angles[2]
        yaw_rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        leveling = yaw_rotation.T@rotation
        feet = feet@leveling
        qref = ik(feet)
        qref = np.clip(qref, m.jnt_range[self.joints, 0]+.02, m.jnt_range[self.joints, 1]-.02)
        nominal_qref = qref.copy()
        nominal_feet = feet.copy()
        nominal_dqref = np.clip((qref-self.last_nominal_qref)/c.control_dt, -15., 15.)
        self.last_nominal_qref = nominal_qref.copy()
        applied_activity = self.filtered_activity.copy()
        if feedback is not None:
            # Numeric kinematic projection along the same fore/aft direction
            # used by S/P. No contact, external force or event label is passed.
            direction = leveling[0]
            epsilon = 1e-5
            jacobian = (ik(feet+epsilon*direction)-ik(feet-epsilon*direction))/(2*epsilon)
            applied_activity = feedback.correct(self.filtered_activity, nominal_qref,
                                                nominal_dqref, jacobian, cosine, c.scale)
            delta = applied_activity-self.filtered_activity
            shift = c.scale*(-.03*(1+cosine)*delta[:, 0]+.04*cosine*delta[:, 1])
            feet = feet+shift[:, None]*direction
            qref = np.clip(ik(feet), m.jnt_range[self.joints, 0]+.02, m.jnt_range[self.joints, 1]-.02)
        dqref = np.clip((qref-self.last_qref)/c.control_dt, -15., 15.)
        self.last_qref = qref.copy()
        self.reference_trace = dict(nominal_qref=nominal_qref, nominal_dqref=nominal_dqref,
                                    nominal_feet=nominal_feet, applied_feet=feet.copy(),
                                    qref=qref.copy(), dqref=dqref.copy(),
                                    nominal_activity=self.filtered_activity.copy(),
                                    applied_activity=applied_activity.copy())
        tau = c.kp*(qref-d.qpos[self.qadr])+c.kd*(dqref-d.qvel[self.vadr])+d.qfrc_bias[self.vadr]
        # Upright/height support wrench only: no x/y velocity or yaw target wrench.
        active = np.flatnonzero(stance)
        offsets = d.site_xpos[self.sites]-d.subtree_com[self.base]
        matrix = np.stack([np.ones(len(active)), offsets[active, 1], -offsets[active, 0]])
        vertical = self.mass*(9.81+60*(c.height-d.qpos[2])-8*self.velocity[5])
        moments = -100*angles[:2]-8*omega[:2]
        forces = np.linalg.lstsq(matrix, np.r_[vertical, moments], rcond=None)[0]
        forces = np.clip(forces, 0., self.mass*9.81)
        for j, force in zip(active, forces):
            mujoco.mj_jacSite(m, d, self.jac, None, int(self.sites[j]))
            tau[j] -= self.jac[2, self.vadr[j]]*force
        target = np.zeros(m.nu); target[self.act] = tau
        return np.clip(target, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]), feet, stance

    def step(self, target):
        a = 1-np.exp(-self.c.dt/self.c.motor_tau)
        self.torque += a*(target-self.torque)
        self.data.ctrl[:] = self.torque
        mujoco.mj_step(self.model, self.data)


class ReferencePolicy:
    """Explicit high-level engineering reference, separate from the goal-blind low level."""
    def __init__(self, settings=None):
        self.c = settings or Settings()

    def reset(self, n): pass

    def __call__(self, obs):
        g, _ = obs; g = g[0]
        demand = .5*g[5]; error = .5*g[6]
        yaw = np.clip(1.8*g[0]-.3*g[4], -1.2, 1.2)
        # One feedforward calibration from development motion, not a low-level goal path.
        feedforward = .046*np.tanh(demand/.05)
        foot_speed = np.clip(demand+feedforward+.3*error-SIDE*.16*yaw, 0., .65)
        amplitude = np.clip(foot_speed*self.c.duty/(2*self.c.frequency*self.c.scale), 0., .07)
        short = np.clip(1-amplitude/.03, 0., 1.)
        extend = np.clip((amplitude-.03)/.04, 0., 1.)
        self.activity = np.stack([short, extend], -1)[None]
        return self.activity
