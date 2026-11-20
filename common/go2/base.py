"""Headless legged-Go2 adapter for rl_sar's pretrained go2/robot_lab policy.

Observation, action ordering/scales and PD semantics follow vendor/reference.
Physics is synchronized at 1 kHz, PD at 200 Hz, policy at 50 Hz. No ROS/DDS.
This adapter never commands hardware. Navigation receives causal estimates;
the frozen body policy uses its declared proprioceptive observation contract.
"""

from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
LEGS = ("FR", "FL", "RR", "RL")


def require_go2_record(record):
    """Prevent replaying old wheel configurations with the twelve-joint body."""
    if record.get("platform") != "Go2":
        raise ValueError(
            "This tool requires a legged Go2 record; use the archived runtime for Go2-W recordings."
        )


def scene_xml(payload_kg=0.0, obstacles=None):
    """Keep upstream robot geometry/inertia. Replace obstacle demo by flat ground."""
    root = ET.parse(VENDOR / "model/go2.xml").getroot()
    root.find("compiler").set("meshdir", str(VENDOR / "model/assets"))
    option = root.find("option")
    option.set("timestep", "0.001")
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 0 5", dir="0 0 -1", directional="true")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 0.1",
        rgba="0.28 0.32 0.36 1",
        friction="1 0.005 0.0001",
    )
    for obstacle in obstacles or []:
        # Optional physical task geometry; legacy flat-floor runs are identical.
        moving = obstacle.get("moving", False)
        parent = (
            ET.SubElement(
                world,
                "body",
                name=obstacle["name"] + "_body",
                mocap="true",
                pos=f"{obstacle['center'][0]} {obstacle['center'][1]} 0.25",
            )
            if moving
            else world
        )
        ET.SubElement(
            parent,
            "geom",
            name=obstacle["name"],
            type="box",
            pos="0 0 0" if moving else f"{obstacle['center'][0]} {obstacle['center'][1]} 0.25",
            size=f"{obstacle['half_size'][0]} {obstacle['half_size'][1]} 0.25",
            euler=f"0 0 {obstacle['yaw']}",
            rgba="0.65 0.3 0.2 1",
            friction="0.8 0.005 0.0001",
        )
    if payload_kg:
        # Rigid, centered payload box on the trunk; XML computes its inertia.
        body = ET.SubElement(world.find("body"), "body", name="payload", pos="0 0 0.12")
        ET.SubElement(
            body,
            "geom",
            name="payload_box",
            type="box",
            size="0.12 0.08 0.04",
            mass=str(payload_kg),
            rgba="0.9 0.6 0.2 1",
            contype="0",
            conaffinity="0",
        )
    ET.SubElement(root, "visual")
    return ET.tostring(root, encoding="unicode")


class Go2Base:
    def __init__(self, payload_kg=0.0, timestep=0.001, obstacles=None):
        self.config = yaml.safe_load((VENDOR / "policy/config.yaml").read_text())["go2/robot_lab"]
        self.base_config = yaml.safe_load((VENDOR / "policy/base.yaml").read_text())["go2"]
        self.model = mujoco.MjModel.from_xml_string(scene_xml(payload_kg, obstacles))
        self.model.opt.timestep = timestep
        self.data = mujoco.MjData(self.model)
        self.pd_steps = round(0.005 / timestep)
        self.policy_steps = round(0.02 / timestep)
        if abs(self.pd_steps * timestep - 0.005) > 1e-10:
            raise ValueError("timestep must divide the 5 ms PD period")
        self.names = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")]
        self.jids = np.array([self.model.joint(n).id for n in self.names])
        self.qadr = self.model.jnt_qposadr[self.jids]
        self.vadr = self.model.jnt_dofadr[self.jids]
        self.aids = np.array([np.flatnonzero(self.model.actuator_trnid[:, 0] == j)[0] for j in self.jids])
        assert np.array_equal(self.aids, np.arange(12)), "upstream actuator order changed"
        self.base_id = self.model.body("base_link").id
        self.foot_geoms = {self.model.geom(name).id: leg for leg, name in enumerate(LEGS)}
        self.foot_ids = [int(self.model.geom_bodyid[self.model.geom(name).id]) for name in LEGS]
        self.floor_id = self.model.geom("floor").id
        self.default_q = np.array(self.config["default_dof_pos"])
        self.scale = np.array(self.config["action_scale"])
        self.kp = np.array(self.config["rl_kp"])
        self.kd = np.array(self.config["rl_kd"])
        self.limits = self.model.actuator_ctrlrange[self.aids].copy()
        torch.set_num_threads(1)
        self.policy = torch.jit.load(str(VENDOR / "policy/policy.pt"), map_location="cpu").eval()
        self.parameter_count = sum(p.numel() for p in self.policy.parameters())
        self.last_action = np.zeros(12, dtype=np.float32)
        self.target_q = self.default_q.copy()
        self.target_v = np.zeros(12)
        self.inference_ms = []
        self.tick = 0
        self.last_raw_tau = np.zeros(12)
        self.last_obs = np.zeros(45)

    def set_friction(self, mu):
        # Foot colliders have upstream priority 1, so set their friction too.
        self.model.geom_friction[self.floor_id, 0] = mu
        for gid in self.foot_geoms:
            self.model.geom_friction[gid, 0] = mu

    def observation(self, command):
        q = self.data.qpos[self.qadr] - self.default_q
        rot = self.data.xmat[self.base_id].reshape(3, 3)
        obs = np.concatenate(
            [
                self.data.sensor("imu_gyro").data * self.config["ang_vel_scale"],
                rot.T @ np.array([0.0, 0.0, -1.0]),
                np.asarray(command) * self.config["commands_scale"],
                q * self.config["dof_pos_scale"],
                self.data.qvel[self.vadr] * self.config["dof_vel_scale"],
                self.last_action,
            ]
        )
        assert obs.shape == (45,)
        return np.clip(obs, -self.config["clip_obs"], self.config["clip_obs"]).astype(np.float32)

    def infer(self, command):
        self.last_obs = self.observation(command)
        start = time.perf_counter()
        with torch.inference_mode():
            action = self.policy(torch.from_numpy(self.last_obs).unsqueeze(0)).squeeze(0).numpy()
        self.inference_ms.append(1000 * (time.perf_counter() - start))
        self.last_action = np.clip(
            action, self.config["clip_actions_lower"], self.config["clip_actions_upper"]
        ).astype(np.float32)
        self.target_q = self.default_q + self.last_action * self.scale
        self.target_v[:] = 0

    def pd(self, fixed=False):
        kp = np.array(self.base_config["fixed_kp"]) if fixed else self.kp
        kd = np.array(self.base_config["fixed_kd"]) if fixed else self.kd
        self.last_raw_tau = kp * (self.target_q - self.data.qpos[self.qadr]) + kd * (
            self.target_v - self.data.qvel[self.vadr]
        )
        # RLFSMState::RLControl uses q/dq PD with tau feedforward=0.
        # ComputeOutput's diagnostic torque array is NOT the commanded torque.
        self.data.ctrl[self.aids] = self.last_raw_tau

    def prepare(self, seed=0, start_pose=None, align_after_warmup=False):
        rng = np.random.default_rng(seed)
        self.data.qpos[self.qadr] = self.base_config["default_dof_pos"]
        self.data.qpos[self.qadr[:12]] += rng.normal(0, 0.002, 12)
        x, y, yaw = [0.0, 0.0, 0.0] if start_pose is None else start_pose
        self.data.qpos[:3] = [x, y, 0.45]
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.target_q = np.array(self.base_config["default_dof_pos"])
        mujoco.mj_forward(self.model, self.data)
        # Acceptance starts from standing, not a lying-down/get-up benchmark.
        for i in range(round(1.5 / self.model.opt.timestep)):
            if i % self.pd_steps == 0:
                self.pd(fixed=True)
            mujoco.mj_step(self.model, self.data)
        self.tick = 0
        for _ in range(100):
            self.step([0.0, 0.0, 0.0])
        state = self.measure()
        if state["tilt_rad"] > 0.5 or state["height_m"] < 0.22:
            raise RuntimeError(f"standing initialization failed: {state}")
        if align_after_warmup:
            self.align_start_pose([x, y, yaw])
            state = self.measure()
        self.inference_ms.clear()
        return state

    def align_start_pose(self, pose):
        """Set the task's XY/yaw after settling, preserving body-relative state.

        This is an environment reset before sensor collection, not an absolute
        heading observation supplied to the navigator. Both position samples
        are transformed so MuJoCo transports free-joint velocity consistently.
        """
        mujoco.mj_forward(self.model, self.data)
        rot = self.data.xmat[self.base_id].reshape(3, 3)
        delta = pose[2] - np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(delta), np.sin(delta)
        rotation = np.array([[c, -s], [s, c]])
        quaternion = np.array([np.cos(delta / 2), 0.0, 0.0, np.sin(delta / 2)])
        origin = self.data.qpos[:2].copy()
        positions = [self.data.qpos.copy(), self.data.qpos.copy()]
        mujoco.mj_integratePos(self.model, positions[1], self.data.qvel, 1e-4)
        for qpos in positions:
            qpos[:2] = np.asarray(pose[:2]) + rotation @ (qpos[:2] - origin)
            result = np.empty(4)
            mujoco.mju_mulQuat(result, quaternion, qpos[3:7])
            qpos[3:7] = result
        self.data.qpos[:] = positions[0]
        mujoco.mj_differentiatePos(self.model, self.data.qvel, 1e-4, *positions)
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def step(
        self, command, delay_steps=0, noise_std=0.0, rng=None, target_adapter=None, step_observer=None
    ):
        # Delay/noise experiments should be explicit; not silently applied here.
        if delay_steps or noise_std:
            raise NotImplementedError("sensor delay/noise belongs to a declared later experiment")
        self.infer(command)
        if target_adapter is not None:
            # Explicit post-policy targets. last_action remains the raw policy
            # action used by its trained observation contract; applied targets
            # are independently available through target_q/target_v.
            self.target_q, self.target_v = target_adapter.apply(self.target_q, self.target_v)
        for _ in range(self.policy_steps):
            if self.tick % self.pd_steps == 0:
                self.pd()
            mujoco.mj_step(self.model, self.data)
            self.tick += 1
            if step_observer is not None:
                step_observer(self)

    def measure(self):
        d, m = self.data, self.model
        rot = d.xmat[self.base_id].reshape(3, 3)
        velocity_body = rot.T @ d.qvel[:3]  # evaluation only, excluded from policy obs
        forces = np.zeros(4)
        slip_sq = np.zeros(4)
        force_sum = np.zeros(4)
        mu_actual = []
        other_ground = 0
        for i in range(d.ncon):
            con = d.contact[i]
            a, b = int(con.geom1), int(con.geom2)
            if self.floor_id not in (a, b):
                continue
            gid = b if a == self.floor_id else a
            force = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, force)
            fn = max(0.0, float(force[0]))
            if gid not in self.foot_geoms:
                other_ground += int(fn > 1.0)
                continue
            leg = self.foot_geoms[gid]
            forces[leg] += fn
            mu_actual.append(float(con.friction[0]))
            # Jacobian gives velocity of the robot's material point at contact;
            # horizontal magnitude includes both longitudinal and lateral slip.
            jac = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jac, None, con.pos, self.foot_ids[leg])
            slip_sq[leg] += fn * float(np.sum((jac @ d.qvel)[:2] ** 2))
            force_sum[leg] += fn
        slip = np.sqrt(np.divide(slip_sq, force_sum, out=np.zeros(4), where=force_sum > 0))
        active = forces > 1.0
        saturation = (self.last_raw_tau < self.limits[:, 0]) | (self.last_raw_tau > self.limits[:, 1])
        return {
            "x_m": float(d.qpos[0]),
            "y_m": float(d.qpos[1]),
            "height_m": float(d.qpos[2]),
            "yaw_rad": float(np.arctan2(rot[1, 0], rot[0, 0])),
            "vx_mps": float(velocity_body[0]),
            "vy_mps": float(velocity_body[1]),
            "speed_mps": float(np.linalg.norm(d.qvel[:2])),
            "yaw_rate_rps": float(d.sensor("imu_gyro").data[2]),
            "tilt_rad": float(np.arccos(np.clip(rot[2, 2], -1, 1))),
            "contact_count": int(active.sum()),
            "nonfoot_contacts": other_ground,
            "contact_slip_mps": float(np.mean(slip[active])) if active.any() else 0.0,
            "saturation_fraction": float(saturation.mean()),
            "joint_rms_rps": float(np.sqrt(np.mean(d.qvel[self.vadr] ** 2))),
            "contact_mu_min": min(mu_actual) if mu_actual else None,
            "contact_mu_max": max(mu_actual) if mu_actual else None,
            **{f"normal_{leg}_n": float(forces[i]) for i, leg in enumerate(LEGS)},
        }

    def audit(self):
        return {
            "platform": "Go2",
            "locomotion": "legged",
            "policy_origin": "rl_sar go2/robot_lab",
            "policy_parameters": self.parameter_count,
            "policy_observations": 45,
            "policy_actions": 12,
            "joint_order": self.names,
            "qpos_addresses": self.qadr.tolist(),
            "velocity_addresses": self.vadr.tolist(),
            "actuator_ids": self.aids.tolist(),
            "model_mass_kg": float(self.model.body_mass.sum()),
            "actuator_limits_nm": self.limits.tolist(),
            "policy_hz": 50,
            "pd_hz": 200,
            "physics_hz": 1 / self.model.opt.timestep,
            "foot_colliders": len(self.foot_geoms),
            "body_linear_velocity_policy_input": False,
            "initialization": "1.5 s fixed standing PD, 2 s zero-command pretrained policy",
            "new_training_updates": 0,
            "hardware_runs": 0,
            "mujoco_version": mujoco.__version__,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
        }
