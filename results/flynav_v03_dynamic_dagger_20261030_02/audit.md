# M0真实实现审计

| 项目 | 原实现 | 本轮处理/证据 |
| --- | --- | --- |
| 动态障碍 | world.py:10，2–4物体，seed%3==0首物体横移0.12m/s | dynamic_world.py新增6类，全部实际初态/控制在training/validation/sealed_*_scenes.json |
| fast OOD | world.py初始化速度×2 | 旧试验只改变速度；本轮另有斜向/平滑变向/密度OOD |
| 相机 | world.py:48，128²针孔，约90°水平视场 | 继承不改；无额外相机帧延迟，计算墙钟不推进仿真时间 |
| 时序可观测性 | features.py:33，VisualEncoder保留前图；LocalOpponent保留滤波状态 | 前端缓存不清；模型每16ready帧重开因果块，model.py:162当前+过去均值 |
| 学生输入 | experiment.py:92+dagger_collect.py:11明确白名单 | field_mapping.json列全部12字段，几何/真速度/类别/未来/教师标签不入网 |
| 学生模型 | model.py:139，Bio/Scrambled/MOMENT/Small既有表征和原动作头 | 不改层/参数，q归一化沿用BC；risk头不更新但仍加载/计算 |
| 机器人动作 | world.py:5，9动作，v最高.7、yaw最高1.2，线/角加速度1.5/3 | dynamic_world继承同动作表与逐轴限幅，静态场景逐步状态一致检查通过 |
| 延迟与接触 | world.py:95，执行上一拍pending，5×.02秒相对线段扫掠 | 保留同机器人执行；移动物体每子步限加速度/转向并积分平均速度 |
| 教师旧能力 | world.py:123已有2.4秒恒速外推和首拍pending | 增加27合法先转/等待→前进候选、2.8秒/.05秒、扫掠安全及运动裕量；teacher_config.json完整数值 |
| 教师信息 | 特权几何、真速度、自身合法状态 | 不调用真实未来轨迹函数；真实延迟闸门57/60到达、0碰撞，失败保留 |
| 数据处理 | dagger_train.py原Standard源/启动各半采样 | 直接复用prepare/sample_batch，不用Recovery15%；新标签由同臂四学生并集共享 |
| 独立性 | 同世界相邻帧/seed/扰动不是独立样本 | splits.json核对新/旧真实manifest，主统计180基础世界，motion12基础世界 |

场景难负例原始字段只是目标对象生成抽签，不是监督标签。静态首障碍仍路径阻塞、侧向其他障碍提供安全接近线索；没有保证无阻静态世界，详见negative_construction_semantics.md。该覆盖限制保留，不因后续测试成绩调整生成器。真实结构限LC4 K/身份/计数及LC4→DN，LPLC2/投影/融合/动作属工程；q非角度、DN非左右动作。
