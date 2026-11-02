"""启动 TurtleBot3 Gazebo 世界 + 连接组控制器。RViz 另行启动。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    tb3 = get_package_share_directory("turtlebot3_gazebo")
    world = LaunchConfiguration("world")
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="turtlebot3_world.launch.py"),
        DeclareLaunchArgument("goal_x", default_value="2.0"),
        DeclareLaunchArgument("goal_y", default_value="0.0"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(tb3, "launch", "turtlebot3_world.launch.py"))),
        Node(package="malecns_control", executable="fly_brain", name="fly_brain",
             output="screen",
             parameters=[{"goal_x": LaunchConfiguration("goal_x"),
                          "goal_y": LaunchConfiguration("goal_y")}]),
    ])
