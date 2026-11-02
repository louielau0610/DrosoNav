"""Show the Gazebo collision scene as fixed RViz markers in the world-aligned odom frame."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


def scene_markers(model_sdf, stamp):
    path = Path(model_sdf)
    model = ET.parse(path).getroot().find('model')
    visuals = {v.get('name').removesuffix('_visual'): v for v in model.findall('./link/visual')}
    result = MarkerArray()
    for index, collision in enumerate(model.findall('./link/collision')):
        name = collision.get('name')
        pose = [float(v) for v in collision.findtext('pose', '0 0 0 0 0 0').split()]
        marker = Marker()
        marker.header.frame_id = 'odom'
        marker.header.stamp = stamp
        marker.ns = 'gazebo_world'
        marker.id = index
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = pose[:3]
        marker.pose.orientation.z = math.sin(pose[5] / 2)
        marker.pose.orientation.w = math.cos(pose[5] / 2)
        marker.color.r = marker.color.g = marker.color.b = marker.color.a = 1.0
        visual = visuals.get(name)
        if visual is not None:
            diffuse = visual.findtext('./material/diffuse')
            if diffuse:
                marker.color.r, marker.color.g, marker.color.b, marker.color.a = map(float, diffuse.split())
        cylinder = collision.find('./geometry/cylinder')
        mesh = collision.find('./geometry/mesh')
        if cylinder is not None:
            marker.type = Marker.CYLINDER
            marker.scale.x = marker.scale.y = 2 * float(cylinder.findtext('radius'))
            marker.scale.z = float(cylinder.findtext('length'))
        elif mesh is not None:
            marker.type = Marker.MESH_RESOURCE
            uri = mesh.findtext('uri')
            marker.mesh_resource = (path.parent / 'meshes' / uri.rsplit('/', 1)[1]).resolve().as_uri()
            marker.scale.x, marker.scale.y, marker.scale.z = map(float, mesh.findtext('scale', '1 1 1').split())
            marker.mesh_use_embedded_materials = True
        else:
            continue
        result.markers.append(marker)
    return result


class WorldMap(Node):
    def __init__(self):
        super().__init__('world_map')
        self.declare_parameter('model_sdf', '')
        model_sdf = self.get_parameter('model_sdf').value
        self.model_sdf = Path(model_sdf)
        self.publisher = self.create_publisher(MarkerArray, '/world_markers', 10)
        self.create_timer(1.0, self.publish_scene)
        self.publish_scene()

    def publish_scene(self):
        self.publisher.publish(scene_markers(self.model_sdf, self.get_clock().now().to_msg()))


def main():
    rclpy.init()
    node = WorldMap()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
