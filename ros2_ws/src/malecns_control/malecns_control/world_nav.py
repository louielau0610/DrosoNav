"""Collision-aware waypoints for the original TurtleBot3 arena.

The posts and wall mesh come from the same SDF / COLLADA files used by Gazebo
and RViz. A small clearance covers the four-wheel chassis.
"""

import heapq
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def wall_polygon(model_sdf, root):
    wall = next(c for c in root.findall('./model/link/collision')
                if c.find('./geometry/mesh') is not None and c.get('name') == 'body')
    mesh = wall.find('./geometry/mesh')
    mesh_file = model_sdf.parent / 'meshes' / mesh.findtext('uri').rsplit('/', 1)[1]
    dae = ET.parse(mesh_file).getroot()
    unit = float(dae.find('.//{*}unit').get('meter'))
    scale = float(mesh.findtext('scale').split()[0]) * unit
    values = [float(v) for v in dae.find('.//{*}source/{*}float_array').text.split()]
    vertices = {(round(values[i], 4), round(values[i + 1], 4))
                for i in range(0, len(values), 3)}
    inner_radius = min(math.hypot(*p) for p in vertices if math.hypot(*p) > 1)
    inner = [p for p in vertices if abs(math.hypot(*p) - inner_radius) < 0.02]
    yaw = float(wall.findtext('pose').split()[5])
    points = [(scale * (x * math.cos(yaw) - y * math.sin(yaw)),
               scale * (x * math.sin(yaw) + y * math.cos(yaw))) for x, y in inner]
    return tuple(sorted(points, key=lambda p: math.atan2(p[1], p[0])))


def segment_distance(point, a, b):
    vx, vy = b[0] - a[0], b[1] - a[1]
    u = max(0.0, min(1.0, ((point[0] - a[0]) * vx + (point[1] - a[1]) * vy)
                     / max(vx * vx + vy * vy, 1e-12)))
    return math.hypot(point[0] - a[0] - u * vx, point[1] - a[1] - u * vy)


class WorldGuide:
    def __init__(self, model_sdf, resolution=0.1, clearance=0.19):
        model_sdf = Path(model_sdf)
        root = ET.parse(model_sdf).getroot()
        self.wall = wall_polygon(model_sdf, root)
        self.posts = []
        for item in root.findall('./model/link/collision'):
            cylinder = item.find('./geometry/cylinder')
            if cylinder is not None:
                pose = [float(v) for v in item.findtext('pose').split()]
                self.posts.append((pose[0], pose[1], float(cylinder.findtext('radius'))))
        self.res = resolution
        self.clearance = clearance
        self.origin = (-3.0, -2.7)
        self.width, self.height = 61, 55

    def free(self, point):
        x, y = point
        for a, b in zip(self.wall, self.wall[1:] + self.wall[:1]):
            # The vertices are counter-clockwise. Keep the car inside each edge.
            dx, dy = b[0] - a[0], b[1] - a[1]
            if dx * (y - a[1]) - dy * (x - a[0]) < self.clearance * math.hypot(dx, dy):
                return False
        return all(math.hypot(x - px, y - py) >= radius + self.clearance
                   for px, py, radius in self.posts)

    def clear_segment(self, a, b):
        distance = math.dist(a, b)
        steps = max(1, math.ceil(distance / (self.res / 2)))
        return all(self.free((a[0] + (b[0] - a[0]) * i / steps,
                              a[1] + (b[1] - a[1]) * i / steps))
                   for i in range(steps + 1))

    def cell(self, point):
        return (round((point[0] - self.origin[0]) / self.res),
                round((point[1] - self.origin[1]) / self.res))

    def point(self, cell):
        return (self.origin[0] + cell[0] * self.res,
                self.origin[1] + cell[1] * self.res)

    def plan(self, start, goal):
        start, goal = tuple(map(float, start)), tuple(map(float, goal))
        if not self.free(start) or not self.free(goal):
            return []
        if self.clear_segment(start, goal):
            return [goal]
        source, target = self.cell(start), self.cell(goal)
        frontier = [(0.0, 0.0, source)]
        previous = {source: None}
        cost = {source: 0.0}
        neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1),
                     (1, 1), (1, -1), (-1, 1), (-1, -1))
        while frontier:
            _, current_cost, current = heapq.heappop(frontier)
            if current == target:
                break
            if current_cost > cost[current] + 1e-8:
                continue
            for dx, dy in neighbors:
                next_cell = (current[0] + dx, current[1] + dy)
                if not (0 <= next_cell[0] < self.width and 0 <= next_cell[1] < self.height):
                    continue
                next_point = self.point(next_cell)
                if not self.free(next_point) or not self.clear_segment(self.point(current), next_point):
                    continue
                new_cost = current_cost + math.hypot(dx, dy) * self.res
                if new_cost >= cost.get(next_cell, math.inf):
                    continue
                cost[next_cell] = new_cost
                previous[next_cell] = current
                heapq.heappush(frontier, (new_cost + math.dist(next_point, goal), new_cost, next_cell))
        if target not in previous:
            return []
        route = []
        cell = target
        while cell != source:
            route.append(self.point(cell))
            cell = previous[cell]
        route.reverse()
        route.append(goal)
        reduced = []
        anchor = start
        while route:
            index = max(i for i, point in enumerate(route) if self.clear_segment(anchor, point))
            anchor = route[index]
            reduced.append(anchor)
            route = route[index + 1:]
        return reduced

    def waypoint(self, position, route):
        for point in reversed(route):
            if self.clear_segment(position, point):
                return point
        return route[0]
