"""Place Gazebo's spawn-relative odometry in the original world coordinates."""

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class OdomOffset(Node):
    def __init__(self):
        super().__init__('odom_offset')
        self.declare_parameter('offset_x', -2.0)
        self.declare_parameter('offset_y', -0.5)
        self.declare_parameter('source_topic', '/odom_local')
        self.offset_x = float(self.get_parameter('offset_x').value)
        self.offset_y = float(self.get_parameter('offset_y').value)
        self.publisher = self.create_publisher(Odometry, '/odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, self.get_parameter('source_topic').value, self.on_odom, 10)

    def on_odom(self, msg):
        msg.pose.pose.position.x += self.offset_x
        msg.pose.pose.position.y += self.offset_y
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_footprint'
        self.publisher.publish(msg)
        transform = TransformStamped()
        transform.header = msg.header
        transform.child_frame_id = msg.child_frame_id
        transform.transform.translation.x = msg.pose.pose.position.x
        transform.transform.translation.y = msg.pose.pose.position.y
        transform.transform.translation.z = msg.pose.pose.position.z
        transform.transform.rotation = msg.pose.pose.orientation
        self.tf.sendTransform(transform)


def main():
    rclpy.init()
    node = OdomOffset()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
