"""二维世界仿真 + 连接组控制器 + RViz2，不依赖 Gazebo。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("malecns_control")
    scene = LaunchConfiguration("scene")
    return LaunchDescription([
        DeclareLaunchArgument("scene", default_value="single",
                              description="single | corridor | wall | gap"),
        DeclareLaunchArgument("goal_x", default_value="4.0"),
        DeclareLaunchArgument("goal_y", default_value="1.5"),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(package="malecns_control", executable="world_sim", name="world_sim",
             output="screen", parameters=[{"scene": scene,
                                            "goal_x": LaunchConfiguration("goal_x"),
                                            "goal_y": LaunchConfiguration("goal_y")}]),
        Node(package="malecns_control", executable="fly_brain", name="fly_brain",
             output="screen",
             parameters=[{"goal_x": LaunchConfiguration("goal_x"),
                          "goal_y": LaunchConfiguration("goal_y"),
                          "v_max": 0.25}]),
        Node(package="rviz2", executable="rviz2", name="rviz2",
             arguments=["-d", os.path.join(share, "rviz", "fly.rviz")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
