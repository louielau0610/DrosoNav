"""Directional range and motion fields from tracked rectangular surfaces."""

import torch


def directional_field(
    ego,
    objects,
    directions,
    maximum_range=5.0,
    include_motion=False,
    measured_half_size=None,
    use_margin_uncertainty=False,
    box_yaw=None,
    receptive_half_size=None,
    boundary_limits=None,
):
    """Nearest tracked rectangle / known boundary along each body-frame bearing.

    Range, radial relative velocity, age, uncertainty, hit and object-source flag.
    Full tracked box extents remain the existing simulated perception assumption;
    this is not a LiDAR driver, optical flow model, TTC or collision predictor.
    include_motion appends geometric retinal angular velocity (rad/s) and
    projected object angular width (rad); the original six fields are unchanged.
    """
    angle = box_yaw
    if angle is None:
        angle = 0.5 * torch.atan2(objects[..., 10], objects[..., 11] + (objects[..., 7] == 0))
    c, s = angle.cos(), angle.sin()
    center = objects[..., :2] * 4.0
    origin = torch.stack(
        (-center[..., 0] * c - center[..., 1] * s, center[..., 0] * s - center[..., 1] * c), -1
    )
    dx, dy = directions[:, 0], directions[:, 1]
    rays = torch.stack(
        (c[..., None] * dx + s[..., None] * dy, -s[..., None] * dx + c[..., None] * dy), -1
    )
    parallel = rays.abs() < 1e-6
    denominator = torch.where(parallel, torch.ones_like(rays), rays)
    half = objects[..., 8:10] if receptive_half_size is None else receptive_half_size
    a = (-half[:, :, None] - origin[:, :, None]) / denominator
    b = (half[:, :, None] - origin[:, :, None]) / denominator
    entry, leave = torch.minimum(a, b), torch.maximum(a, b)
    inside = origin.abs() <= half
    entry = torch.where(parallel, torch.where(inside[:, :, None], -torch.inf, torch.inf), entry)
    leave = torch.where(parallel, torch.where(inside[:, :, None], torch.inf, -torch.inf), leave)
    entry, leave = entry.amax(-1).clamp_min(0.0), leave.amin(-1)
    valid = (leave >= entry) & (objects[..., 7, None] > 0)
    distance = torch.where(valid, entry, torch.full_like(entry, maximum_range))
    if measured_half_size is not None:
        # Inside the body's expanded box, entry distance is zero for every ray.
        # Retain zero on inward bearings; outward bearings can still see another
        # surface. The closest point of the measured box determines the normal.
        toward = origin.clamp(-measured_half_size, measured_half_size) - origin
        in_margin = inside.all(-1) & (toward != 0.0).any(-1)
        outward = (rays * toward[..., None, :]).sum(-1) <= 0.0
        release = in_margin[..., None] & outward
        outward_range = maximum_range
        if use_margin_uncertainty:
            depth = (half - origin.abs()).amin(-1)
            sigma = objects[..., 6].clamp_min(1e-6)
            fraction = ((depth - sigma) / (2.0 * sigma)).clamp(0.0, 1.0)
            outward_range = maximum_range * (fraction.square() * (3.0 - 2.0 * fraction))[..., None]
        distance = torch.where(release, outward_range, distance)
    nearest, index = distance.min(1)
    radial = (objects[..., 2, None] * 1.2 - ego[:, 4, None, None] * 0.75) * dx + objects[
        ..., 3, None
    ] * 1.2 * dy
    attributes = torch.stack(
        (
            radial / 1.2,
            objects[..., 5, None].expand_as(radial) * 2.0 / 1.2,
            objects[..., 6, None].expand_as(radial),
        ),
        -1,
    )
    selected = attributes.gather(1, index[:, None, :, None].expand(-1, 1, -1, 3)).squeeze(1)
    # Map limits are already available to every current navigator.
    wx = ego[:, 3, None] * dx - ego[:, 2, None] * dy
    wy = ego[:, 2, None] * dx + ego[:, 3, None] * dy
    limits = ego[:, 9:13] if boundary_limits is None else boundary_limits
    bx = torch.where(wx >= 0, limits[:, 3, None] * 10.0, limits[:, 2, None] * 10.0) / wx.abs().clamp_min(1e-6)
    by = torch.where(wy >= 0, limits[:, 0, None] * 3.0, limits[:, 1, None] * 3.0) / wy.abs().clamp_min(1e-6)
    boundary = torch.minimum(bx, by).clamp_min(0.0)
    object_first = (nearest < boundary) & (nearest < maximum_range)
    ranges = torch.minimum(nearest, boundary).clamp(0.0, maximum_range)
    selected = selected * object_first[..., None]
    # Stationary boundaries also have retinal/radial motion during ego travel.
    boundary_radial = -ego[:, 4, None] * 0.75 * dx / 1.2
    selected = torch.cat(
        (torch.where(object_first, selected[..., 0], boundary_radial)[..., None], selected[..., 1:]), -1
    )
    hit = ranges < maximum_range
    field = torch.cat(
        (
            ranges[..., None] / maximum_range,
            selected * hit[..., None],
            hit[..., None],
            object_first[..., None],
        ),
        -1,
    )
    if include_motion:
        # Analytic motion of tracked surfaces, not optical flow measured by a camera.
        tangent = (
            -(objects[..., 2, None] * 1.2 - ego[:, 4, None, None] * 0.75) * dy
            + objects[..., 3, None] * 1.2 * dx
        )
        tangent = tangent.gather(1, index[:, None]).squeeze(1)
        tangent = torch.where(object_first, tangent, ego[:, 4, None] * 0.75 * dy)
        retinal_flow = tangent / ranges.clamp_min(0.05) - ego[:, 5, None] * 1.1
        # Only the nearest object contributes a width to each retinal column.
        hx = half[..., 0].gather(1, index)
        hy = half[..., 1].gather(1, index)
        bc, bs = c.gather(1, index), s.gather(1, index)
        support = hx * (-bc * dy + bs * dx).abs() + hy * (bs * dy + bc * dx).abs()
        distance_to_center = center.norm(dim=-1).gather(1, index).clamp_min(0.05)
        width = (2.0 * torch.atan2(support, distance_to_center)) * object_first
        field = torch.cat((field, (retinal_flow * hit)[..., None], width[..., None]), -1)
    return field.transpose(1, 2)
