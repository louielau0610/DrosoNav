"""Learned bilateral motor correction for stationary Go2-W obstacle regions."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn


class RegionMotorReadout(nn.Module):
    """Project measured surfaces and whole-body finish geometry onto travel and turn drives."""

    def __init__(self, route):
        super().__init__()
        self.route = route
        self.register_buffer(
            "probes",
            torch.cartesian_prod(torch.linspace(-1.2, 3.6, 17), torch.linspace(-2.4, 2.4, 17)),
            persistent=False,
        )
        self.net = nn.Sequential(
            nn.Linear(17 * 17 + 15, 192), nn.SiLU(),
            nn.Linear(192, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 2),
        )
        self.exit_net = deepcopy(self.net)

    @classmethod
    def from_checkpoint(cls, route):
        layer = cls(route)
        weights = Path(__file__).with_name("models") / "region_readout.pt"
        layer.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return layer.eval()

    def observation(self, pose, ego, objects):
        """Rotate tracks into route axes. Ranges are measured from the current body position."""
        axis_x, axis_y = self.route.along
        (xmin, xmax), (ymin, ymax) = self.route.limits
        px, py = pose[:, 0], pose[:, 1]
        cosine = ego[:, 3] * axis_x + ego[:, 2] * axis_y
        sine = ego[:, 2] * axis_x - ego[:, 3] * axis_y

        def boundary_range(dx, dy):
            x = xmax - px if dx >= 0 else px - xmin
            y = ymax - py if dy >= 0 else py - ymin
            if abs(dx) < 1e-7:
                return y / abs(dy)
            if abs(dy) < 1e-7:
                return x / abs(dx)
            return torch.minimum(x / abs(dx), y / abs(dy))

        remaining = self.route.far_edge - px * axis_x - py * axis_y
        context = torch.stack((
            cosine, sine, ego[:, 4], ego[:, 5], remaining / 3,
            boundary_range(axis_x, axis_y) / 4, boundary_range(-axis_x, -axis_y) / 4,
            boundary_range(-axis_y, axis_x) / 2, boundary_range(axis_y, -axis_x) / 2, ego[:, 7],
        ), -1)
        x, y = 4 * objects[..., 0], 4 * objects[..., 1]
        along = x * cosine[:, None] - y * sine[:, None]
        left = x * sine[:, None] + y * cosine[:, None]
        angle = 0.5 * torch.atan2(objects[..., 10], objects[..., 11]) + torch.atan2(sine, cosine)[:, None]
        half_x, half_y = objects[..., 8], objects[..., 9]
        field_x = px[:, None] + axis_x * along - axis_y * left
        field_y = py[:, None] + axis_y * along + axis_x * left
        c = angle.cos() * axis_x - angle.sin() * axis_y
        s = angle.sin() * axis_x + angle.cos() * axis_y
        extent_x = half_x * c.abs() + half_y * s.abs()
        extent_y = half_x * s.abs() + half_y * c.abs()
        visible = ((objects[..., 7] > 0) & (field_x + extent_x >= xmin) & (field_x - extent_x <= xmax)
                   & (field_y + extent_y >= ymin) & (field_y - extent_y <= ymax))
        boxes = torch.stack((along, left, half_x, half_y, angle, visible), -1)
        return context, boxes

    def surface_grid(self, boxes):
        delta = self.probes[None, :, None, :] - boxes[:, None, :, :2]
        cosine, sine = boxes[..., 4].cos()[:, None], boxes[..., 4].sin()[:, None]
        dx = (delta[..., 0] * cosine + delta[..., 1] * sine).abs() - boxes[:, None, :, 2]
        dy = (-delta[..., 0] * sine + delta[..., 1] * cosine).abs() - boxes[:, None, :, 3]
        distance = (dx.relu().square() + dy.relu().square() + 1e-8).sqrt() + torch.maximum(dx, dy).clamp_max(0)
        nearest = distance.masked_fill(boxes[:, None, :, 5] == 0, 5).amin(-1)
        return nearest.clamp(-0.5, 1.2).reshape(-1, 17, 17)

    def exit_corridor(self, objects, travel):
        """Conservative clearance of the translating body in its current heading."""
        length, width = self.route.body["half_size"]
        ox, oy = self.route.body["center"]
        angle = 0.5 * torch.atan2(objects[..., 10], objects[..., 11])
        c, s = angle.cos().abs(), angle.sin().abs()
        hx = objects[..., 8] * c + objects[..., 9] * s
        hy = objects[..., 8] * s + objects[..., 9] * c
        # Inflate the body along its fore-aft axis over the required travel.
        dx = (4 * objects[..., 0] - ox - 0.5 * travel[:, None]).abs()
        dy = (4 * objects[..., 1] - oy).abs()
        separation = torch.maximum(dx - hx - length - 0.5 * travel[:, None].abs(), dy - hy - width)
        return (separation.masked_fill(objects[..., 7] == 0, width).amin(-1) / width).clamp(0, 1)

    def forward(self, pose, ego, objects, native_logits):
        context, boxes = self.observation(pose, ego, objects)
        grid = self.surface_grid(boxes)
        # Mirroring swaps the lateral limits and reverses each signed angular quantity.
        mirror = context.clone()
        mirror[:, 1] = -context[:, 1]
        mirror[:, 3] = -context[:, 3]
        mirror[:, 7] = context[:, 8]
        mirror[:, 8] = context[:, 7]
        mirror[:, 9] = -context[:, 9]

        length, width = self.route.body["half_size"]
        offset_x, offset_y = self.route.body["center"]
        extent = length * context[:, 0].abs() + width * context[:, 1].abs()
        offset = offset_x * context[:, 0] - offset_y * context[:, 1]
        remaining = 3 * context[:, 4]
        runway = 4 * context[:, 5] - remaining
        finish = torch.stack((remaining + extent - offset, runway - 2 * extent,
                              (2 * length - runway).relu() * 5), -1)
        native = native_logits.clamp(-3, 3)
        left_inputs = torch.cat((grid.flatten(1), context, native, finish), -1)
        right_inputs = torch.cat((grid.flip(-1).flatten(1), mirror,
                                  native * native.new_tensor([1.0, -1.0]), finish), -1)
        left, right = self.net(left_inputs), self.net(right_inputs)
        # In a short exit strip the rectangular body must reach the line obliquely.
        # The terminal projection is trained on noisy detections of that manoeuvre.
        strength = ((3 * length - remaining) / length).clamp(0, 1) * (runway < 2 * length)
        if strength.any():
            left = torch.lerp(left, self.exit_net(left_inputs), strength[:, None])
            right = torch.lerp(right, self.exit_net(right_inputs), strength[:, None])
        travel = 0.5 * (left[:, 0] + right[:, 0])
        turn = 0.5 * (left[:, 1] - right[:, 1])
        # With the centre past the station, translate the remaining rear extent in
        # a clear corridor. The command still receives the learned opponent drive.
        alignment = context[:, 0]
        shortfall = (remaining + extent - offset).clamp_min(0)
        sweep = alignment.sign() * (shortfall / alignment.abs().clamp_min(0.1)).clamp(max=2 * length)
        across_line = ((offset - remaining) / extent).clamp(0, 1)
        room = ((runway - 2 * extent) / width).clamp(0, 1)
        travel = travel + across_line * room * self.exit_corridor(objects, sweep) * alignment
        # Once rotation alone can clear the rear, encode the line's transverse
        # heading. This signed projection vanishes at either transverse heading.
        margin = offset - remaining - width
        rotation = (margin / (extent - width).clamp_min(1e-6)).clamp(0, 1)
        turn = turn + 3.0 * strength * rotation * context[:, 0] * context[:, 1]
        return native + torch.stack((travel, turn), -1)
