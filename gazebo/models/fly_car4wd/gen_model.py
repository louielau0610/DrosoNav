"""从一份尺寸表同时生成四驱小车的 Gazebo 模型（model.sdf）与 RViz 用的 URDF。

为什么要生成而不是手写两份：SDF 给物理仿真，URDF 给 robot_state_publisher 与 RViz 的
RobotModel 显示，两份必须描述同一台车。手写两份迟早会对不上（轮距差 1 cm，
RViz 里的轮子就会浮在地面外），所以只维护这个尺寸表。

用法：python3 gazebo/models/fly_car4wd/gen_model.py
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---- 尺寸表（米 / 千克），唯一真源 ----
BODY = dict(x=0.22, y=0.16, z=0.07, mass=2.6, cz=0.090)   # 车身长宽高、质量、中心离地高
WHEEL = dict(r=0.05, w=0.035, mass=0.18)                  # 轮半径、轮宽、单轮质量
AXLE_X = 0.075          # 前后轴离车体中心的纵向距离
TRACK_HALF = 0.095      # 轮中心离中线的横向距离（轮距 = 2×）
WSEP_K = 1.65           # 滑移转向的等效轮距系数，实测标定：见 docs 与 gen_model 说明
LIDAR = dict(z=0.165, r=0.035, h=0.04)
EYE = dict(x=0.09, y=0.035, z=0.150, yaw=0.95993, fov=1.75, w=160, h=120, hz=20)
WHEELS = [("fl", +AXLE_X, +TRACK_HALF), ("fr", +AXLE_X, -TRACK_HALF),
          ("rl", -AXLE_X, +TRACK_HALF), ("rr", -AXLE_X, -TRACK_HALF)]


def box_inertia(m, x, y, z):
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def cyl_inertia(m, r, h):
    """圆柱绕自身轴为 izz，横向为 ixx=iyy；这里轮轴沿 y，所以调用处自行对应。"""
    return (m * (3 * r * r + h * h) / 12, m * r * r / 2, m * (3 * r * r + h * h) / 12)


def sdf() -> str:
    bi = box_inertia(BODY["mass"], BODY["x"], BODY["y"], BODY["z"])
    wi = cyl_inertia(WHEEL["mass"], WHEEL["r"], WHEEL["w"])
    li = box_inertia(0.12, 0.07, 0.07, 0.04)

    wheel_links, wheel_joints = [], []
    for name, wx, wy in WHEELS:
        # 轮子的姿态放在 collision / visual / inertial 上，链接本身不旋转，
        # 关节自带 -90° 的姿态、轴取局部 z——与官方 turtlebot3 模型同一写法，
        # 这是 Gazebo Classic 下已验证可用的组合。
        wheel_links.append(f"""
    <link name="wheel_{name}_link">
      <inertial>
        <pose>{wx} {wy} {WHEEL['r']} -1.5708 0 0</pose>
        <mass>{WHEEL['mass']}</mass>
        <inertia><ixx>{wi[0]:.6e}</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>{wi[1]:.6e}</iyy><iyz>0</iyz><izz>{wi[2]:.6e}</izz></inertia>
      </inertial>
      <collision name="wheel_{name}_collision">
        <pose>{wx} {wy} {WHEEL['r']} -1.5708 0 0</pose>
        <geometry><cylinder><radius>{WHEEL['r']}</radius><length>{WHEEL['w']}</length></cylinder></geometry>
        <surface>
          <!-- 摩擦必须各向同性：fdir1 是在碰撞体自身坐标系里定义的，而轮子一直在转，
               指定方向会跟着轮子转到竖直方向去，导致转向忽大忽小甚至反向。
               滑移转向靠的是「驱动力矩超过侧向静摩擦后整体侧滑」，各向同性即可。 -->
          <friction><ode><mu>1.0</mu><mu2>1.0</mu2><fdir1>0 0 0</fdir1>
                         <slip1>0.0</slip1><slip2>0.0</slip2></ode></friction>
          <contact><ode><soft_cfm>0</soft_cfm><soft_erp>0.2</soft_erp>
                        <kp>1e6</kp><kd>10</kd><max_vel>0.05</max_vel><min_depth>0.001</min_depth></ode></contact>
        </surface>
      </collision>
      <visual name="wheel_{name}_visual">
        <pose>{wx} {wy} {WHEEL['r']} -1.5708 0 0</pose>
        <geometry><cylinder><radius>{WHEEL['r']}</radius><length>{WHEEL['w']}</length></cylinder></geometry>
        <material><ambient>0.08 0.08 0.09 1</ambient><diffuse>0.12 0.12 0.14 1</diffuse></material>
      </visual>
    </link>""")
        wheel_joints.append(f"""
    <joint name="wheel_{name}_joint" type="revolute">
      <parent>base_link</parent>
      <child>wheel_{name}_link</child>
      <pose>{wx} {wy} {WHEEL['r']} -1.5708 0 0</pose>
      <axis>
        <xyz>0 0 1</xyz>
        <limit><lower>-1e16</lower><upper>1e16</upper></limit>
        <dynamics><damping>0.01</damping><friction>0.02</friction></dynamics>
      </axis>
    </joint>""")

    eyes = []
    for side, sgn in (("left", +1), ("right", -1)):
        eyes.append(f"""
    <!-- eye_{side}：向外张开的广角相机，模拟果蝇一侧复眼。偏航 {sgn * 55}°，水平视场约 100°。 -->
    <link name="eye_{side}_link">
      <pose>{EYE['x']} {sgn * EYE['y']} {EYE['z']} 0 0 {sgn * EYE['yaw']}</pose>
      <inertial><mass>0.001</mass>
        <inertia><ixx>1e-7</ixx><ixy>0</ixy><ixz>0</ixz><iyy>1e-7</iyy><iyz>0</iyz><izz>1e-7</izz></inertia>
      </inertial>
      <visual name="eye_{side}_visual">
        <geometry><box><size>0.02 0.02 0.02</size></box></geometry>
        <material><ambient>0.6 0.35 0.1 1</ambient><diffuse>0.8 0.45 0.12 1</diffuse></material>
      </visual>
      <sensor name="eye_{side}" type="camera">
        <always_on>1</always_on><update_rate>{EYE['hz']}</update_rate><visualize>0</visualize>
        <camera>
          <horizontal_fov>{EYE['fov']}</horizontal_fov>
          <image><width>{EYE['w']}</width><height>{EYE['h']}</height><format>R8G8B8</format></image>
          <clip><near>0.05</near><far>12</far></clip>
        </camera>
        <plugin name="eye_{side}_ros" filename="libgazebo_ros_camera.so">
          <ros><namespace>/eye_{side}</namespace></ros>
          <camera_name>cam</camera_name>
          <frame_name>eye_{side}_link</frame_name>
        </plugin>
      </sensor>
    </link>
    <joint name="eye_{side}_joint" type="fixed">
      <parent>base_link</parent><child>eye_{side}_link</child>
    </joint>""")

    return f"""<?xml version="1.0" ?>
<!-- 由 gen_model.py 生成，请勿手改；改尺寸请改 gen_model.py 里的尺寸表。 -->
<sdf version="1.6">
  <model name="fly_car4wd">
    <pose>0 0 0 0 0 0</pose>

    <link name="base_footprint"/>

    <link name="base_link">
      <inertial>
        <pose>0 0 {BODY['cz']} 0 0 0</pose>
        <mass>{BODY['mass']}</mass>
        <inertia><ixx>{bi[0]:.6e}</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>{bi[1]:.6e}</iyy><iyz>0</iyz><izz>{bi[2]:.6e}</izz></inertia>
      </inertial>
      <collision name="base_collision">
        <pose>0 0 {BODY['cz']} 0 0 0</pose>
        <geometry><box><size>{BODY['x']} {BODY['y']} {BODY['z']}</size></box></geometry>
      </collision>
      <visual name="base_visual">
        <pose>0 0 {BODY['cz']} 0 0 0</pose>
        <geometry><box><size>{BODY['x']} {BODY['y']} {BODY['z']}</size></box></geometry>
        <material><ambient>0.15 0.3 0.32 1</ambient><diffuse>0.2 0.42 0.44 1</diffuse></material>
      </visual>
      <!-- 车头标记，方便在 RViz / Gazebo 里一眼看出朝向 -->
      <visual name="nose_visual">
        <pose>{BODY['x'] / 2} 0 {BODY['cz']} 0 0 0</pose>
        <geometry><box><size>0.02 0.06 0.03</size></box></geometry>
        <material><ambient>0.7 0.35 0.1 1</ambient><diffuse>0.95 0.5 0.15 1</diffuse></material>
      </visual>
    </link>
    <joint name="base_joint" type="fixed">
      <parent>base_footprint</parent><child>base_link</child>
    </joint>
{''.join(wheel_links)}
{''.join(wheel_joints)}

    <link name="base_scan">
      <pose>0 0 {LIDAR['z']} 0 0 0</pose>
      <inertial><mass>0.12</mass>
        <inertia><ixx>{li[0]:.6e}</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>{li[1]:.6e}</iyy><iyz>0</iyz><izz>{li[2]:.6e}</izz></inertia>
      </inertial>
      <visual name="scan_visual">
        <geometry><cylinder><radius>{LIDAR['r']}</radius><length>{LIDAR['h']}</length></cylinder></geometry>
        <material><ambient>0.1 0.1 0.11 1</ambient><diffuse>0.18 0.18 0.2 1</diffuse></material>
      </visual>
      <sensor name="lds" type="ray">
        <always_on>true</always_on><visualize>false</visualize><update_rate>5</update_rate>
        <ray>
          <scan><horizontal><samples>360</samples><resolution>1</resolution>
                <min_angle>0</min_angle><max_angle>6.28</max_angle></horizontal></scan>
          <range><min>0.12</min><max>3.5</max><resolution>0.015</resolution></range>
          <noise><type>gaussian</type><mean>0</mean><stddev>0.01</stddev></noise>
        </ray>
        <plugin name="car_laserscan" filename="libgazebo_ros_ray_sensor.so">
          <ros><remapping>~/out:=scan</remapping></ros>
          <output_type>sensor_msgs/LaserScan</output_type>
          <frame_name>base_scan</frame_name>
        </plugin>
      </sensor>
    </link>
    <joint name="lidar_joint" type="fixed">
      <parent>base_link</parent><child>base_scan</child>
    </joint>

    <link name="imu_link">
      <pose>0 0 {BODY['cz']} 0 0 0</pose>
      <inertial><mass>0.01</mass>
        <inertia><ixx>1e-6</ixx><ixy>0</ixy><ixz>0</ixz><iyy>1e-6</iyy><iyz>0</iyz><izz>1e-6</izz></inertia>
      </inertial>
      <sensor name="car_imu" type="imu">
        <always_on>true</always_on><update_rate>200</update_rate>
        <plugin name="car_imu_ros" filename="libgazebo_ros_imu_sensor.so">
          <ros><remapping>~/out:=imu</remapping></ros>
        </plugin>
      </sensor>
    </link>
    <joint name="imu_joint" type="fixed">
      <parent>base_link</parent><child>imu_link</child>
    </joint>
{''.join(eyes)}

    <!-- 四驱滑移转向：同一个差速插件支持多对轮子，两对轮子同侧同速，
         转向靠左右轮速差 + 轮胎侧滑实现（skid steering）。 -->
    <plugin name="car4wd_drive" filename="libgazebo_ros_diff_drive.so">
      <update_rate>50</update_rate>
      <num_wheel_pairs>2</num_wheel_pairs>
      <left_joint>wheel_fl_joint</left_joint>
      <right_joint>wheel_fr_joint</right_joint>
      <left_joint>wheel_rl_joint</left_joint>
      <right_joint>wheel_rr_joint</right_joint>
      <!-- 滑移转向的等效轮距比几何轮距大：四个轮子同时侧滑时，
           同样的左右轮速差产生的实际角速度偏小，这里按实测标定的 {WSEP_K} 倍补偿（标定方法：发固定角速度指令，量 /odom 的实际角速度）。 -->
      <wheel_separation>{2 * TRACK_HALF * WSEP_K:.4f}</wheel_separation>
      <wheel_separation>{2 * TRACK_HALF * WSEP_K:.4f}</wheel_separation>
      <wheel_diameter>{2 * WHEEL['r']}</wheel_diameter>
      <wheel_diameter>{2 * WHEEL['r']}</wheel_diameter>
      <max_wheel_torque>8</max_wheel_torque>
      <max_wheel_acceleration>2.0</max_wheel_acceleration>
      <command_topic>cmd_vel</command_topic>
      <!-- 1 = 用世界真值算里程计。滑移转向的轮式编码器会因为打滑而严重高估转角，
           这里取真值，等价于「车上还有一个可靠的姿态源」，与两轮版行为可比。 -->
      <odometry_source>1</odometry_source>
      <publish_odom>true</publish_odom>
      <publish_odom_tf>true</publish_odom_tf>
      <publish_wheel_tf>false</publish_wheel_tf>
      <odometry_topic>odom</odometry_topic>
      <odometry_frame>odom</odometry_frame>
      <robot_base_frame>base_footprint</robot_base_frame>
    </plugin>

    <plugin name="car4wd_joint_state" filename="libgazebo_ros_joint_state_publisher.so">
      <ros><remapping>~/out:=joint_states</remapping></ros>
      <update_rate>30</update_rate>
      <joint_name>wheel_fl_joint</joint_name>
      <joint_name>wheel_fr_joint</joint_name>
      <joint_name>wheel_rl_joint</joint_name>
      <joint_name>wheel_rr_joint</joint_name>
    </plugin>
  </model>
</sdf>
"""


def urdf() -> str:
    bi = box_inertia(BODY["mass"], BODY["x"], BODY["y"], BODY["z"])
    wi = cyl_inertia(WHEEL["mass"], WHEEL["r"], WHEEL["w"])
    wheels = []
    for name, wx, wy in WHEELS:
        wheels.append(f"""
  <link name="wheel_{name}_link">
    <visual>
      <origin xyz="0 0 0" rpy="1.5708 0 0"/>
      <geometry><cylinder radius="{WHEEL['r']}" length="{WHEEL['w']}"/></geometry>
      <material name="tire"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.5708 0 0"/>
      <geometry><cylinder radius="{WHEEL['r']}" length="{WHEEL['w']}"/></geometry>
    </collision>
    <inertial>
      <mass value="{WHEEL['mass']}"/>
      <inertia ixx="{wi[0]:.6e}" ixy="0" ixz="0" iyy="{wi[1]:.6e}" iyz="0" izz="{wi[2]:.6e}"/>
    </inertial>
  </link>
  <joint name="wheel_{name}_joint" type="continuous">
    <parent link="base_link"/>
    <child link="wheel_{name}_link"/>
    <origin xyz="{wx} {wy} {WHEEL['r'] - BODY['cz']}" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>""")

    eyes = []
    for side, sgn in (("left", +1), ("right", -1)):
        eyes.append(f"""
  <link name="eye_{side}_link">
    <visual>
      <geometry><box size="0.02 0.02 0.02"/></geometry>
      <material name="eye"/>
    </visual>
  </link>
  <joint name="eye_{side}_joint" type="fixed">
    <parent link="base_link"/>
    <child link="eye_{side}_link"/>
    <origin xyz="{EYE['x']} {sgn * EYE['y']} {EYE['z'] - BODY['cz']}" rpy="0 0 {sgn * EYE['yaw']}"/>
  </joint>""")

    return f"""<?xml version="1.0"?>
<!-- 由 gen_model.py 生成，请勿手改。给 robot_state_publisher 用，
     链接名与 model.sdf 一一对应，保证 RViz 里的车身与 Gazebo 里的是同一台。 -->
<robot name="fly_car4wd">
  <material name="body"><color rgba="0.20 0.42 0.44 1"/></material>
  <material name="tire"><color rgba="0.12 0.12 0.14 1"/></material>
  <material name="sensor"><color rgba="0.18 0.18 0.20 1"/></material>
  <material name="eye"><color rgba="0.95 0.50 0.15 1"/></material>

  <link name="base_footprint"/>
  <joint name="base_joint" type="fixed">
    <parent link="base_footprint"/>
    <child link="base_link"/>
    <origin xyz="0 0 {BODY['cz']}" rpy="0 0 0"/>
  </joint>

  <link name="base_link">
    <visual>
      <geometry><box size="{BODY['x']} {BODY['y']} {BODY['z']}"/></geometry>
      <material name="body"/>
    </visual>
    <visual>
      <origin xyz="{BODY['x'] / 2} 0 0" rpy="0 0 0"/>
      <geometry><box size="0.02 0.06 0.03"/></geometry>
      <material name="eye"/>
    </visual>
    <collision>
      <geometry><box size="{BODY['x']} {BODY['y']} {BODY['z']}"/></geometry>
    </collision>
    <inertial>
      <mass value="{BODY['mass']}"/>
      <inertia ixx="{bi[0]:.6e}" ixy="0" ixz="0" iyy="{bi[1]:.6e}" iyz="0" izz="{bi[2]:.6e}"/>
    </inertial>
  </link>
{''.join(wheels)}

  <link name="base_scan">
    <visual>
      <geometry><cylinder radius="{LIDAR['r']}" length="{LIDAR['h']}"/></geometry>
      <material name="sensor"/>
    </visual>
  </link>
  <joint name="lidar_joint" type="fixed">
    <parent link="base_link"/>
    <child link="base_scan"/>
    <origin xyz="0 0 {LIDAR['z'] - BODY['cz']}" rpy="0 0 0"/>
  </joint>

  <link name="imu_link"/>
  <joint name="imu_joint" type="fixed">
    <parent link="base_link"/>
    <child link="imu_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
{''.join(eyes)}
</robot>
"""


def main():
    (HERE / "model.sdf").write_text(sdf(), encoding="utf-8")
    (HERE / "car4wd.urdf").write_text(urdf(), encoding="utf-8")
    (HERE / "model.config").write_text("""<?xml version="1.0"?>
<model>
  <name>fly_car4wd</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <description>四轮驱动滑移转向小车，带 360° 激光雷达与左右两只广角相机（事件相机的图像源）。</description>
</model>
""", encoding="utf-8")
    print(f"生成 {HERE/'model.sdf'}\n生成 {HERE/'car4wd.urdf'}")
    print(f"轮距 {2*TRACK_HALF:.3f} m，轴距 {2*AXLE_X:.3f} m，轮径 {2*WHEEL['r']:.3f} m，整备质量 "
          f"{BODY['mass'] + 4*WHEEL['mass'] + 0.13:.2f} kg")


if __name__ == "__main__":
    main()
