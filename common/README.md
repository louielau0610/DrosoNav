# DrosoNav 仿真与传感器

[Go2 仿真](go2/)提供 MuJoCo 机身、固定步态策略、几何净空、定位和障碍物跟踪。步态资产及其来源、许可保存在 [vendor](go2/vendor/) 中。

[观测解码](go2w_mid360.py)、[采集格式](go2w_capture.py)和[输入检查](go2w_input_check.py)定义 Go2-W 现场记录的点云、位姿和时间戳接口。旧机 MID-360 记录用于离线回放。新机 PandarXT-16 的两次静态测量持续 25 秒和 35 秒，端到端 P95 分别为 216 和 217 毫秒。
