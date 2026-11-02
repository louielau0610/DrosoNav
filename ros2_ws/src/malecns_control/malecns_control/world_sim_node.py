"""轻量二维世界仿真节点：订阅 /cmd_vel，发布 /scan、/odom、TF 与场景标记。

用途有两个：一是在没有 Gazebo 的情况下也能在 RViz2 里看到完整闭环；
二是它和 sim/sim2d.py 用同一套世界定义，便于把仿真结果与 Gazebo 结果对照。
机器人模型为差速驱动，激光雷达为 270° 视野的单线扫描。
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Quaternion, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

SCENES = {
    # 名称: (障碍 [x, y, 半径], 目标 [x, y], 起点 [x, y, 朝向])
    "single": ([[2.0, 0.6, 0.45]], [4.0, 1.5], [0.0, 0.0, 0.0]),
    "corridor": ([[1.6, -0.9, 0.4], [1.6, 1.1, 0.4], [3.2, 0.1, 0.45],
                  [3.4, 2.0, 0.5]], [5.0, 1.8], [0.0, 0.0, 0.0]),
    "wall": ([[2.2, -0.9, 0.4], [2.2, 0.0, 0.4], [2.2, 0.9, 0.4]], [4.5, 0.0],
             [0.0, 0.0, 0.0]),
    "gap": ([[2.6, -1.5, 0.9], [2.6, 1.5, 0.9]], [5.0, 0.0], [0.0, 0.0, 0.0]),
}


def yaw_to_quat(yaw):
    q = Quaternion()
    q.z, q.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return q


class WorldSim(Node):
    def __init__(self):
        super().__init__("world_sim")
        self.declare_parameter("scene", "single")
        self.declare_parameter("rate_hz", 30.0)
        self.declare_parameter("lidar_range", 3.5)
        self.declare_parameter("n_beams", 181)
        self.declare_parameter("fov_deg", 270.0)
        self.declare_parameter("robot_radius", 0.12)
        self.declare_parameter("goal_x", 4.0)
        self.declare_parameter("goal_y", 1.5)

        scene = self.get_parameter("scene").value
        obs, goal, start = SCENES.get(scene, SCENES["single"])
        self.obs = np.array(obs, dtype=float)
        self.goal = np.array([self.get_parameter("goal_x").value,
                              self.get_parameter("goal_y").value], dtype=float)
        self.x, self.y, self.th = start
        self.v = self.w = 0.0
        self.rate = float(self.get_parameter("rate_hz").value)
        self.rmax = float(self.get_parameter("lidar_range").value)
        self.n_beams = int(self.get_parameter("n_beams").value)
        self.fov = math.radians(float(self.get_parameter("fov_deg").value))
        self.rr = float(self.get_parameter("robot_radius").value)
        self.collided = False

        qos = QoSProfile(depth=5, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.pub_scan = self.create_publisher(LaserScan, "scan", qos)
        self.pub_odom = self.create_publisher(Odometry, "odom", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "world_markers", 10)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(1.0 / self.rate, self.tick)
        self.create_timer(1.0, self.publish_markers)
        self.get_logger().info(
            f"场景 {scene}：{len(self.obs)} 个障碍，目标 ({self.goal[0]:.1f}, {self.goal[1]:.1f})")

    def on_cmd(self, msg: Twist):
        self.v, self.w = msg.linear.x, msg.angular.z

    # ---- 物理与传感 ----
    def tick(self):
        dt = 1.0 / self.rate
        self.goal[:] = (self.get_parameter("goal_x").value,
                        self.get_parameter("goal_y").value)
        self.th = (self.th + self.w * dt + math.pi) % (2 * math.pi) - math.pi
        nx = self.x + self.v * math.cos(self.th) * dt
        ny = self.y + self.v * math.sin(self.th) * dt
        hit = any(math.hypot(nx - ox, ny - oy) < r + self.rr for ox, oy, r in self.obs)
        if hit:
            if not self.collided:
                self.get_logger().warn("发生碰撞，机器人停住")
            self.collided = True
        else:
            self.x, self.y = nx, ny
            self.collided = False
        if math.hypot(self.x - self.goal[0], self.y - self.goal[1]) < 0.3:
            self.get_logger().info("到达目标", throttle_duration_sec=5.0)

        now = self.get_clock().now().to_msg()
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = now, "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y = self.x, self.y
        t.transform.rotation = yaw_to_quat(self.th)
        self.tf.sendTransform(t)

        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = now, "odom", "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = self.x, self.y
        od.pose.pose.orientation = yaw_to_quat(self.th)
        od.twist.twist.linear.x, od.twist.twist.angular.z = self.v, self.w
        self.pub_odom.publish(od)

        sc = LaserScan()
        sc.header.stamp, sc.header.frame_id = now, "base_link"
        sc.angle_min, sc.angle_max = -self.fov / 2, self.fov / 2
        sc.angle_increment = self.fov / (self.n_beams - 1)
        sc.range_min, sc.range_max = 0.05, self.rmax
        sc.ranges = [float(r) for r in self.raycast()]
        self.pub_scan.publish(sc)

    def raycast(self):
        ang = self.th + np.linspace(-self.fov / 2, self.fov / 2, self.n_beams)
        d = np.stack([np.cos(ang), np.sin(ang)], 1)
        out = np.full(self.n_beams, self.rmax)
        for ox, oy, r in self.obs:
            f = np.array([self.x - ox, self.y - oy])
            b = 2 * d @ f
            c = f @ f - r * r
            disc = b * b - 4 * c
            ok = disc >= 0
            t = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / 2, np.inf)
            hit = ok & (t > 0) & (t < out)
            out[hit] = t[hit]
        return out

    # ---- 可视化 ----
    def publish_markers(self):
        arr = MarkerArray()
        for i, (ox, oy, r) in enumerate(self.obs):
            m = Marker()
            m.header.frame_id, m.ns, m.id = "odom", "obstacles", i
            m.type, m.action = Marker.CYLINDER, Marker.ADD
            m.pose.position = Point(x=float(ox), y=float(oy), z=0.25)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = float(2 * r)
            m.scale.z = 0.5
            m.color = ColorRGBA(r=0.45, g=0.45, b=0.5, a=0.9)
            arr.markers.append(m)
        g = Marker()
        g.header.frame_id, g.ns, g.id = "odom", "goal", 0
        g.type, g.action = Marker.SPHERE, Marker.ADD
        g.pose.position = Point(x=float(self.goal[0]), y=float(self.goal[1]), z=0.15)
        g.pose.orientation.w = 1.0
        g.scale.x = g.scale.y = g.scale.z = 0.3
        g.color = ColorRGBA(r=0.95, g=0.75, b=0.1, a=1.0)
        arr.markers.append(g)
        self.pub_mk.publish(arr)


def main():
    rclpy.init()
    node = WorldSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
