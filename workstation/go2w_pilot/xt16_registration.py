"""Run the pilot's KISS-ICP registration on the measured XT-16 scan clock."""
import numpy as np
from pyquaternion import Quaternion


class OdometryFault(ValueError):
    pass


class UnverifiedScan(OdometryFault):
    """No pose observation for this sweep; the last accepted fit is still usable."""


def check_planar_step(distance_m, interval_s):
    # Pilot commands reach 0.9 m/s. Allow twice that plus 5 cm for pose noise.
    limit_m = 1.8 * interval_s + 0.05
    if distance_m > limit_m:
        raise OdometryFault(
            f"XT-16 odometry jump: {distance_m:.3f} m in {interval_s:.4f} s "
            f"(pilot limit {limit_m:.3f} m)"
        )


def scaled_delta(delta, ratio):
    """Extrapolate local translation and shortest-arc rotation independently."""
    rotation = Quaternion(matrix=delta[:3, :3])
    if rotation.w < 0:
        rotation = -rotation
    result = np.eye(4)
    result[:3, :3] = (rotation ** ratio).rotation_matrix
    result[:3, 3] = delta[:3, 3] * ratio
    return result


def check_surface_alignment(reference, aligned, cell_m):
    """Verify the scan match against local planes using points withheld from ICP."""
    if min(len(reference), len(aligned)) < 100:
        raise OdometryFault("Too few returns for XT-16 pair review")
    cells = np.floor(np.vstack((reference, aligned)) / cell_m).astype(np.int64)
    cells -= cells.min(axis=0)
    keys = np.ravel_multi_index(cells.T, cells.max(axis=0) + 1)
    unique, groups = np.unique(keys, return_inverse=True)
    ref, cur = np.split(groups, [len(reference)])
    n = len(unique)
    counts = np.bincount(ref, minlength=n)
    current_counts = np.bincount(cur, minlength=n)
    centers = np.column_stack([np.bincount(ref, weights=v, minlength=n) for v in reference.T])
    centers /= np.maximum(counts, 1)[:, None]
    offset = reference - centers[ref]
    covariance = np.empty((n, 3, 3))
    for i in range(3):
        for j in range(i + 1):
            total = np.bincount(ref, weights=offset[:, i] * offset[:, j], minlength=n)
            covariance[:, i, j] = covariance[:, j, i] = total / np.maximum(counts, 1)
    values, axes = np.linalg.eigh(covariance)
    normals = axes[:, :, 0]
    planar = (counts >= 6) & (values[:, 1] > .04**2) & (values[:, 0] < .1 * values[:, 1])
    distance = np.einsum("ij,ij->i", aligned - centers[cur], normals[cur])
    rms = np.sqrt(np.bincount(cur, weights=distance**2, minlength=n) / np.maximum(current_counts, 1))
    visible = current_counts >= 3
    good = visible & planar & (rms <= .08)
    supported = np.count_nonzero(good)
    overlap = np.count_nonzero(visible & (counts >= 3)) / max(1, np.count_nonzero(visible))
    plane_fraction = supported / max(1, np.count_nonzero(planar))
    if supported < 24:
        raise OdometryFault(f"Insufficient XT-16 pair overlap ({supported} supported planes)")
    # A floor alone can agree with many translations. Require constraints on all six axes.
    xyz, normal = centers[good], normals[good]
    radius = np.sqrt(np.mean(np.sum(xyz**2, axis=1)))
    design = np.column_stack((normal, np.cross(xyz, normal) / radius))
    strength = np.linalg.svd(design, compute_uv=False)[-1] / np.sqrt(supported)
    if strength < .07:
        raise OdometryFault(f"Underconstrained XT-16 pair geometry ({strength:.3f})")
    return dict(supported_cells=supported, occupied_overlap=overlap, supported_plane_fraction=plane_fraction,
                median_plane_rms_m=float(np.median(rms[good])), weakest_axis=float(strength))


class TimedRegistration:
    def __init__(self, estimator, body_origin_in_sensor=None):
        self.icp = estimator
        self.body_origin = body_origin_in_sensor
        self.previous_end = None
        self.previous_interval = None
        self.previous_scan = None
        self.last_review = None
        self.review_anchor = None

    def review_pair(self, points, times, interval, stride):
        icp = self.icp
        previous, previous_times = self.previous_scan
        if min(len(previous), len(points)) < 100:
            raise OdometryFault("Too few returns for XT-16 pair review")
        from kiss_icp.mapping import get_voxel_hash_map
        # Disjoint fitting and verification returns, also for callers using stride one.
        stride = max(2, stride)
        fit = slice(None, None, stride)
        identity = np.eye(4)
        def prepare(cloud, stamps, indices, motion):
            return icp.preprocessor.preprocess(cloud[indices], stamps[indices], motion)

        pair_map = get_voxel_hash_map(icp.config)
        def fit_points(cloud):
            sample = cloud[fit]
            squared = np.einsum("ij,ij->i", sample, sample)
            return sample[(squared > icp.config.data.min_range**2) & (squared < icp.config.data.max_range**2)]

        _, reference = icp.voxelize(fit_points(previous))
        source, _ = icp.voxelize(fit_points(points))
        if min(len(reference), len(source)) < 24:
            raise OdometryFault("Too few occupied voxels for XT-16 pair review")
        pair_map.update(reference, identity)
        delta = icp.registration.align_points_to_map(
            points=source, voxel_map=pair_map, initial_guess=identity,
            max_correspondance_distance=2 * icp.config.mapping.voxel_size,
            kernel=icp.config.mapping.voxel_size,
        )
        if not np.isfinite(delta).all():
            raise OdometryFault("Nonfinite XT-16 pair registration")
        pose = icp.last_pose @ delta
        distance = float(np.linalg.norm(((pose - icp.last_pose) @ self.body_origin)[:2]))
        check_planar_step(distance, interval)
        angle = abs(Quaternion(matrix=delta[:3, :3]).radians)
        if np.linalg.norm(delta[:3, 3]) > 1.8 * interval + .05 or angle > 2.2 * interval + .06:
            raise OdometryFault("XT-16 pair motion exceeds the pilot envelope")
        verify_stride = stride // 2 if stride >= 4 and stride % 2 == 0 else stride
        verify = slice(1, None, verify_stride)
        def sweep(stamps):
            return scaled_delta(delta, float(np.ptp(stamps)) / interval)
        motion = sweep(times)
        ref = prepare(previous, previous_times, verify, sweep(previous_times))
        cur = prepare(points, times, verify, motion)
        quality = check_surface_alignment(ref, cur @ delta[:3, :3].T + delta[:3, 3],
                                          2 * icp.config.mapping.voxel_size)
        # Verify the motion independently in the reverse direction on withheld returns.
        # Compare the closure error with the measured surface residual of this pair.
        reverse_map = get_voxel_hash_map(icp.config)
        _, current_target = icp.voxelize(cur)
        reverse_map.update(current_target, identity)
        previous_source, _ = icp.voxelize(ref)
        reverse = icp.registration.align_points_to_map(
            points=previous_source, voxel_map=reverse_map, initial_guess=identity,
            max_correspondance_distance=2 * icp.config.mapping.voxel_size,
            kernel=icp.config.mapping.voxel_size,
        )
        closure = delta @ reverse
        residual = previous_source @ (closure[:3, :3] - np.eye(3)).T + closure[:3, 3]
        closure_error = float(np.median(np.linalg.norm(residual, axis=1)))
        if not np.isfinite(closure_error) or closure_error > quality["median_plane_rms_m"]:
            raise OdometryFault(f"Independent XT-16 fits disagree by {closure_error:.3f} m "
                                f"(measured plane residual {quality['median_plane_rms_m']:.3f} m)")
        quality["median_closure_error_m"] = closure_error
        anchor = self.review_anchor
        if anchor is None:
            anchor = (icp.last_pose.copy(), ref)
        else:
            anchor_pose, anchor_points = anchor
            relative = np.linalg.solve(anchor_pose, pose)
            evidence = check_surface_alignment(anchor_points, cur @ relative[:3, :3].T + relative[:3, 3],
                                               2 * icp.config.mapping.voxel_size)
            quality["anchor_supported_cells"] = evidence["supported_cells"]
        quality.update(corrected_body_step_m=distance)
        _, downsampled = icp.voxelize(prepare(points, times, fit, motion))
        return pose, downsampled, quality, anchor

    def register(self, points, times, start, end, stride=1):
        icp = self.icp
        duration = end - start
        interval = end - self.previous_end if self.previous_end is not None else duration
        predicted_delta = sweep_delta = icp.last_delta
        if self.previous_interval is not None:
            predicted_delta = scaled_delta(icp.last_delta, interval / self.previous_interval)
            if icp.config.data.deskew:
                sweep_delta = scaled_delta(icp.last_delta, duration / self.previous_interval)
        frame = icp.preprocessor.preprocess(points[::stride], times[::stride], sweep_delta)
        source, downsampled = icp.voxelize(frame)
        guess = icp.last_pose @ predicted_delta
        sigma = icp.adaptive_threshold.get_threshold()
        pose = icp.registration.align_points_to_map(
            points=source, voxel_map=icp.local_map, initial_guess=guess,
            max_correspondance_distance=3 * sigma, kernel=sigma,
        )
        if not np.isfinite(pose).all():
            raise OdometryFault("XT-16 odometry returned a nonfinite pose")
        review = anchor = None
        if self.body_origin is not None and self.previous_end is not None:
            step = (pose - icp.last_pose)[:2] @ self.body_origin
            distance = float(np.linalg.norm(step))
            try:
                check_planar_step(distance, interval)
            except OdometryFault as jump:
                try:
                    pose, downsampled, review, anchor = self.review_pair(points, times, interval, stride)
                except OdometryFault as error:
                    raise UnverifiedScan(f"{jump}; review failed: {error}") from error
                review.update(cloud_end_s=end, rejected_body_step_m=distance)

        # Match KISS-ICP 1.3's update, committing only accepted registrations.
        if review is None:
            icp.adaptive_threshold.update_model_deviation(np.linalg.inv(guess) @ pose)
        icp.local_map.update(downsampled, pose)
        icp.last_delta = np.linalg.inv(icp.last_pose) @ pose
        icp.last_pose = pose
        self.previous_end, self.previous_interval = end, interval
        if self.body_origin is not None:
            self.previous_scan = points, times
        self.last_review = review
        self.review_anchor = anchor
        return pose
