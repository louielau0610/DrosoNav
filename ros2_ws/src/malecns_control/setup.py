from setuptools import setup

package_name = "malecns_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/fly_gazebo.launch.py", "launch/fly_rviz.launch.py"]),
        ("share/" + package_name + "/rviz", ["rviz/fly.rviz", "rviz/fly_car.rviz"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="benson",
    license="MIT",
    entry_points={"console_scripts": [
        "fly_brain = malecns_control.fly_brain_node:main",
        "world_sim = malecns_control.world_sim_node:main",
        "odom_offset = malecns_control.odom_offset_node:main",
        "world_map = malecns_control.world_map_node:main",
    ]},
)
