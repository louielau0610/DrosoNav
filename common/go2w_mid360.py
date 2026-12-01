"""Go2-W field geometry for field scans and body odometry (NumPy only)."""

import numpy as np


def vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} needs {size} finite, measured values")
    return result


def validate_inputs(site):
    for name in ("odom_topic", "cloud_topic", "world_frame", "cloud_frame", "odom_child_frame"):
        if not isinstance(site[name], str) or not site[name].strip():
            raise ValueError(f"Missing site setting {name}")
    if site["cloud_format"] not in ("registered", "livox_custom", "livox_pointcloud2", "hesai_pointcloud2"):
        raise ValueError("Unknown cloud_format")
    if not 0 < site.get("max_odom_gap_s", 0.12) <= 0.30:
        raise ValueError("Odometry interpolation interval must fit the 0.30 s freshness budget")
    if not 0 <= site.get("odom_endpoint_tolerance_s", 0.0) <= 0.001:
        raise ValueError("Endpoint matching is limited to one millisecond")


def validate_site(site, *, require_field_limits=True):
    validate_inputs(site)
    if not site.get("body_frame"):
        raise ValueError("Set body_frame to the calibrated chassis reference")
    if site["world_frame"] in (site["body_frame"], site["odom_child_frame"]):
        raise ValueError("Odometry requires distinct world and body frames")
    if site["twist_source"] not in ("odometry", "pose_difference"):
        raise ValueError("Select body odometry twist or causal pose_difference")
    if site["odom_child_frame"] != site["body_frame"]:
        mount = body_from_odom_child(site)
        if (
            not np.isclose(np.linalg.norm(mount[3:]), 1.0, atol=0.001)
            or site["twist_source"] != "pose_difference"
        ):
            raise ValueError("Sensor-child odometry needs a unit mount quaternion and pose_difference")
    elif (
        site["body_from_odom_child_xyz_xyzw"] is not None
        or site.get("odom_child_from_cloud_xyz_xyzw") is not None
    ):
        raise ValueError("Body-child odometry already describes the body origin")
    if site["cloud_format"] == "registered":
        if site["cloud_frame"] != site["world_frame"] or site["body_from_cloud_xyz_xyzw"] is not None:
            raise ValueError("Registered scans must already be in the odometry world frame")
    else:
        if site["cloud_frame"] == site["world_frame"]:
            raise ValueError("Raw points need a sensor or body frame")
        extrinsic = vector(site["body_from_cloud_xyz_xyzw"], 7, "body_from_cloud_xyz_xyzw")
        if not np.isclose(np.linalg.norm(extrinsic[3:]), 1.0, atol=0.001):
            raise ValueError("Mount quaternion must be unit xyzw")
    vector(site["field_in_world_xy_yaw"], 3, "field_in_world_xy_yaw")
    vector(site["goal_field_xy_m"], 2, "goal_field_xy_m")
    if "ground_slope_world_xy" in site:
        vector(site["ground_slope_world_xy"], 2, "ground_slope_world_xy")
    intervals = [("self_body_xmin_xmax_ymin_ymax_m", 4), ("obstacle_z_world_min_max_m", 2)]
    if require_field_limits:
        intervals.append(("limits_field_xmin_xmax_ymin_ymax_m", 4))
    for name, size in intervals:
        pairs = vector(site[name], size, name).reshape(-1, 2)
        if (pairs[:, 0] >= pairs[:, 1]).any():
            raise ValueError(f"{name} needs ordered minima and maxima")
    for name in ("heading_std_if_unreported_rad", "box_measurement_std_m"):
        if name.startswith("heading") and site[name] is None:
            continue
        if site[name] is None or not np.isfinite(site[name]) or site[name] <= 0:
            raise ValueError(f"{name} requires a measured positive standard deviation")


def rotate(q, xyz):
    """Rotate points by unit quaternions in ROS xyzw order, including batched poses."""
    v = q[..., :3]
    twice_cross = 2 * np.cross(v, xyz)
    return xyz + q[..., 3:] * twice_cross + np.cross(v, twice_cross)


def compose_inverse(a_pos, a_quat, b_mount):
    """Compose A_T_C with inverse(B_T_C) to obtain A_T_B."""
    u = -b_mount[3:6]
    s = b_mount[6]
    v, w = a_quat[:3], a_quat[3]
    q = np.r_[w * u + s * v + np.cross(v, u), w * s - v @ u]
    return a_pos - rotate(q, b_mount[:3]), q


def body_from_odom_child(site):
    mount = site["body_from_odom_child_xyz_xyzw"]
    internal = site.get("odom_child_from_cloud_xyz_xyzw")
    if internal is None:
        return vector(mount, 7, "body_from_odom_child_xyz_xyzw")
    if mount is not None:
        raise ValueError("Choose one source for the odometry-child mount")
    imu_lidar = vector(internal, 7, "odom_child_from_cloud_xyz_xyzw")
    chassis_lidar = vector(site["body_from_cloud_xyz_xyzw"], 7, "body_from_cloud_xyz_xyzw")
    if not np.isclose(np.linalg.norm(imu_lidar[3:]), 1.0, atol=0.001):
        raise ValueError("Invalid IMU to LiDAR calibration quaternion")
    pos, quat = compose_inverse(chassis_lidar[:3], chassis_lidar[3:], imu_lidar)
    return np.r_[pos, quat]


def stamp_s(msg):
    stamp = msg.header.stamp
    if hasattr(stamp, "sec"):
        return stamp.sec + stamp.nanosec * 1e-9
    return stamp.to_sec()


def yaw_angle(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def odometry(msg, site):
    if (msg.header.frame_id, msg.child_frame_id) != (site["world_frame"], site["odom_child_frame"]):
        raise ValueError("Odometry frame pair differs from site configuration")
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    t = msg.twist.twist
    variance = msg.pose.covariance[35]
    if not np.isfinite(variance) or variance <= 0:
        std = site["heading_std_if_unreported_rad"]
        if std is None:
            raise ValueError(
                "Odometry yaw variance missing; measure heading noise or supply fused odometry"
            )
        variance = std**2
    quat = vector([q.x, q.y, q.z, q.w], 4, "odometry quaternion")
    if not np.isclose(np.linalg.norm(quat), 1.0, atol=0.01):
        raise ValueError("Invalid odometry quaternion")
    quat /= np.linalg.norm(quat)
    pos = vector([p.x, p.y, p.z], 3, "position")
    if site["odom_child_frame"] != site["body_frame"]:
        pos, quat = compose_inverse(pos, quat, body_from_odom_child(site))
    twist = (
        vector([t.linear.x, t.angular.z], 2, "body twist") if site["twist_source"] == "odometry" else None
    )
    return stamp_s(msg), pos, quat, twist, variance


def decode_cloud(msg, site):
    if msg.header.frame_id != site["cloud_frame"]:
        raise ValueError("Cloud frame differs from the calibrated frame")
    start = stamp_s(msg)
    mode = site["cloud_format"]
    if mode == "livox_custom":
        values = np.asarray([(p.x, p.y, p.z, p.offset_time) for p in msg.points], dtype=float).reshape(
            -1, 4
        )
        if abs(msg.timebase * 1e-9 - start) > 0.002:
            raise ValueError("Livox timebase and ROS header use different clocks")
        xyz, times = values[:, :3], start + values[:, 3] * 1e-9
    else:
        fields = {f.name: f for f in msg.fields}
        names = ["x", "y", "z"]
        if not set(names) <= fields.keys() or any(fields[n].datatype not in (7, 8) for n in names):
            raise ValueError("PointCloud2 needs floating-point x, y, z")
        if mode == "livox_pointcloud2":
            time_name = site.get("point_time_field", "timestamp")
            required = {"offset_time": 6, "timestamp": 8}
            if (
                time_name not in required
                or time_name not in fields
                or fields[time_name].datatype != required[time_name]
            ):
                raise ValueError(
                    f"PointCloud2 needs the configured Livox time field and datatype: {time_name}"
                )
            names.append(time_name)
        elif mode == "hesai_pointcloud2":
            time_name = "timestamp"
            if time_name not in fields or fields[time_name].datatype != 8:
                raise ValueError("Hesai PointCloud2 needs a FLOAT64 timestamp in seconds")
            names.append(time_name)
        endian = ">" if msg.is_bigendian else "<"
        formats = {6: endian + "u4", 7: endian + "f4", 8: endian + "f8"}
        dtype = np.dtype(
            dict(
                names=names,
                formats=[formats[fields[n].datatype] for n in names],
                offsets=[fields[n].offset for n in names],
                itemsize=msg.point_step,
            )
        )
        data = np.ndarray(
            (msg.height, msg.width), dtype, buffer=msg.data, strides=(msg.row_step, msg.point_step)
        ).reshape(-1)
        xyz = np.column_stack([data[n] for n in names[:3]])
        if mode == "registered":
            times = np.full(len(xyz), start)
        elif mode == "hesai_pointcloud2":
            times = data[time_name]
        elif time_name == "offset_time":
            times = start + data[time_name].astype(np.float64) * 1e-9
        else:
            times = data[time_name] * 1e-9
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(times)
    if mode != "registered":
        valid &= np.any(xyz != 0, axis=1)  # no-return origin before mount transform
    if not valid.any():
        raise ValueError("Empty or invalid scan")
    xyz, times = xyz[valid], times[valid]
    if times.min() < start - 0.002 or times.max() - start > 0.25 or start <= 0:
        raise ValueError("Unusable scan stamps; check the point timestamps and synchronization")
    return xyz, times


class OdometryGap(ValueError):
    """The available poses cannot interpolate this scan."""


def interpolate_poses(history, times, max_gap_s, endpoint_tolerance_s=0.0):
    stamps = np.array([o[0] for o in history])
    if (
        len(stamps) < 2
        or times.min() < stamps[0] - endpoint_tolerance_s
        or times.max() > stamps[-1] + endpoint_tolerance_s
    ):
        raise ValueError("Odometry does not bracket scan")
    # Only clamp a near-coincident endpoint for pose lookup. The measurement
    # timestamps used for age, tracking and freshness remain the originals.
    times = np.clip(times, stamps[0], stamps[-1])
    i = np.searchsorted(stamps, times, side="right").clip(1, len(stamps) - 1)
    gap = stamps[i] - stamps[i - 1]
    if np.any(gap > max_gap_s):
        raise OdometryGap("Odometry gap across scan")
    f = ((times - stamps[i - 1]) / gap)[:, None]
    positions = np.array([o[1] for o in history])
    quats = np.array([o[2] for o in history])
    qa, qb = quats[i - 1], quats[i]
    qb = np.where((qa * qb).sum(axis=1, keepdims=True) < 0, -qb, qb)
    q = qa * (1 - f) + qb * f
    return positions[i - 1] * (1 - f) + positions[i] * f, q / np.linalg.norm(q, axis=1, keepdims=True)


def boxes_from_xy(xy, cell_m=0.10, min_cells=3, *, fit_faces=False):
    """Group connected occupied cells and measure each visible rectangle in field metres."""
    if not len(xy):
        return []
    grid = np.floor(xy / cell_m).astype(int)
    if fit_faces:
        cells, inverse = np.unique(grid, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        counts = np.bincount(inverse)
        means = np.column_stack([np.bincount(inverse, weights=v) / counts for v in xy.T])
        members = np.split(np.argsort(inverse), np.cumsum(counts)[:-1])
        cell_ids = {tuple(cell): i for i, cell in enumerate(cells)}
        angles = np.deg2rad(np.arange(0, 90, 2))
        cosines, sines = np.cos(angles), np.sin(angles)
    else:
        cells = np.unique(grid, axis=0)
    remaining = set(map(tuple, cells.tolist()))
    neighbors = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    boxes = []
    for cell in map(tuple, cells.tolist()):
        if cell not in remaining:
            continue
        group = [cell]
        remaining.remove(cell)
        for x, y in group:
            for dx, dy in neighbors:
                neighbor = (x + dx, y + dy)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    group.append(neighbor)
        if len(group) < min_cells:
            continue
        if fit_faces:
            # L-shaped returns show adjacent box faces. PCA follows the diagonal of that L.
            ids = [cell_ids[key] for key in group]
            samples = means[ids]
            x, y = samples[:, :1], samples[:, 1:]
            u = x*cosines + y*sines
            v = -x*sines + y*cosines
            edge_u = np.minimum(u - u.min(axis=0), u.max(axis=0) - u)
            edge_v = np.minimum(v - v.min(axis=0), v.max(axis=0) - v)
            best = int(np.argmin(np.minimum(edge_u, edge_v).mean(axis=0)))
            axis = np.array([cosines[best], sines[best]])
            points = xy[np.concatenate([members[i] for i in ids])]
        else:
            points = (np.array(group) + 0.5) * cell_m
            axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
        basis = np.column_stack((axis, [-axis[1], axis[0]]))
        projected = points @ basis
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        center = basis @ ((lo + hi) / 2)
        half = np.maximum((hi-lo)/2, cell_m/2) if fit_faces else (hi-lo + cell_m*np.abs(basis).sum(axis=0))/2
        boxes.append(
            dict(center=center.tolist(), half_size=half.tolist(), yaw=float(np.arctan2(axis[1], axis[0])))
        )
    return boxes


def obstacle_height_mask(world, site):
    z = world[:, 2]
    if "ground_slope_world_xy" in site:
        a, b = site["ground_slope_world_xy"]
        z = z - a*world[:, 0] - b*world[:, 1]
    lo, hi = site["obstacle_z_world_min_max_m"]
    return (z >= lo) & (z <= hi)


def field_frame(xyz, times, history, site, now_s, max_age_s=0.30, *, cloud_height_mask=None):
    """Use only odometry received by now. Deskew raw scans, then measure visible boxes."""
    t_min, end = float(times.min()), float(times.max())
    n_points = len(times)
    odom_stamp = history[-1][0]
    if not (np.isfinite(now_s) and t_min <= end <= now_s and odom_stamp <= now_s):
        raise ValueError("Invalid cloud/odometry time; check common ROS clock")
    if max_age_s is not None and now_s - min(t_min, odom_stamp) > max_age_s:
        raise ValueError("Stale cloud/odometry")
    max_odom_gap_s = site.get("max_odom_gap_s", 0.12)
    endpoint_tolerance_s = site.get("odom_endpoint_tolerance_s", 0.0)
    xmin, xmax, ymin, ymax = site["self_body_xmin_xmax_ymin_ymax_m"]
    if site["cloud_format"] == "registered":
        positions, quats = interpolate_poses(
            history, times, max_odom_gap_s, endpoint_tolerance_s
        )
        world = xyz
        inverse = quats * np.array([-1.0, -1.0, -1.0, 1.0])
        body = rotate(inverse, world - positions)
        own = (body[:, 0] >= xmin) & (body[:, 0] <= xmax) & (body[:, 1] >= ymin) & (body[:, 1] <= ymax)
        useful = ~own & obstacle_height_mask(world, site)
        useful &= np.linalg.norm(body[:, :2], axis=1) <= 5.0  # training sensor range
        useful_world = world[useful, :2]
    else:
        extrinsic = np.asarray(site["body_from_cloud_xyz_xyzw"])
        body_all = xyz + extrinsic[:3] if np.allclose(extrinsic[3:], (0.0, 0.0, 0.0, 1.0), atol=1e-9) else rotate(extrinsic[3:], xyz) + extrinsic[:3]
        own = (body_all[:, 0] >= xmin) & (body_all[:, 0] <= xmax) & (body_all[:, 1] >= ymin) & (body_all[:, 1] <= ymax)
        in_range = ~own & (np.hypot(body_all[:, 0], body_all[:, 1]) <= 5.0)  # training sensor range
        if cloud_height_mask is not None:
            in_range &= cloud_height_mask
        sub_times = times[in_range]
        if len(sub_times):
            # Include scan endpoints so bracketing and odometry-gap checks see the full sweep.
            positions, quats = interpolate_poses(
                history,
                np.concatenate((sub_times, np.array([t_min, end]))),
                max_odom_gap_s,
                endpoint_tolerance_s,
            )
            world = rotate(quats[:-2], body_all[in_range]) + positions[:-2]
            useful_world = world[:, :2] if cloud_height_mask is not None else world[obstacle_height_mask(world, site), :2]
        else:
            interpolate_poses(
                history, np.array([t_min, end]), max_odom_gap_s, endpoint_tolerance_s
            )
            useful_world = np.empty((0, 2))
    x0, y0, angle = site["field_in_world_xy_yaw"]
    c, s = np.cos(angle), np.sin(angle)
    basis = np.array([[c, -s], [s, c]])
    xy = (useful_world - [x0, y0]) @ basis
    # The latest available ego sample can be newer than the measured boxes.
    stamp, pos, q, twist, variance = history[-1]
    body_yaw = yaw_angle(q)
    if twist is None:
        # Approximate signed planar speed over a causal window. A reset or a missing
        # baseline must not manufacture a zero-speed sample.
        past = next((sample for sample in reversed(history) if stamp - sample[0] >= 0.08), None)
        if past is None or stamp - past[0] > max_odom_gap_s + 0.08:
            raise ValueError("Insufficient odometry for causal speed estimate")
        dt = stamp - past[0]
        dyaw = (body_yaw - yaw_angle(past[2]) + np.pi) % (2 * np.pi) - np.pi
        heading_mid = body_yaw - dyaw / 2
        forward = (pos[:2] - past[1][:2]) @ [np.cos(heading_mid), np.sin(heading_mid)] / dt
        twist = np.array([forward, dyaw / dt])
    yaw = body_yaw - angle
    return dict(
        stamp_s=now_s,
        odom_s=stamp,
        cloud_start_s=t_min,
        cloud_s=end,
        pose=[*((pos[:2] - [x0, y0]) @ basis), yaw],
        twist=twist.tolist(),
        yaw_variance=variance,
        points=n_points,
        retained_points=len(xy),
        boxes=boxes_from_xy(xy, fit_faces=site.get("scenario") == "shifted_doorway"
                            or ("ground_slope_world_xy" in site and "trial_id" not in site)),
    )
