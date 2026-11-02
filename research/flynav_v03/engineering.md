# FlyNav v0.3工程修复入口

用户已授权直接修复、训练和开发闭环迭代。旧研究目录只读，当前实现使用engineer_*。`engineering_01`是700步直接策略短训，`engineering_02`是预测特征＋特权动作模仿与DAgger开发，最终`results/flynav_v03_engineering_20261030_03`使用显式神经危险/进展评分。新开发9203029起，新确认9303029起，旧公开测试不用作选择。

共同观测为单目图像、有效掩码、相机标定、机器人自身位姿/速度/角速度/待执行与上一动作、目标相对信息。MotionVision不接收世界或障碍真值；当前暗球检测和.22米尺寸先验是本仿真任务的工程先验，不能声称一般场景视觉能力。跟踪位置和速度由图像与自身里程计估计。完整几何仅用于训练教师及离线评价。

前端用四层Farneback、双向一致性与亮度误差判有效，位移不再受旧.75像素门槛限制。图像方向、幅度、旋转补偿流、有效比例、持续目标轨迹与LC4响应进入网络。Small/Bio共享合法观测和GRU，区别是人工四维读出与真实LC4→DN四维读出分支；公共视觉路径允许绕过该分支，性能结果本身不是结构机制证明。

数据重新采集自同一预测教师，不混旧教师池；完整episode，不截96标签。第二版共享480世界/38,841帧状态池在第三版复用，保留原始特权标签。batch一半episode均匀，一半类别质量为min(类别帧数,总帧数/8)的有限增益抽样，无首帧配额，所有架构同随机序列。

第三版最终主监督由**合法视觉估计**的27候选生成：危险标签为预测间隙<.22米、进展目标为目标接近/朝向/停车/间隙代价；训练神经危险分类和进展回归，输出共同排序动作。原特权动作不直接作为最终主目标，避免继续强迫模型拟合当前观测无法稳定重建的规划细节。危险头参与运行时评分，没有教师几何接管。运动学候选特征是手工物理先验，不能把这一部分说成神经网络从图像学出物理。GRU运行时跨帧持续，训练用24帧因果窗口。当前最终r0表示从头训练1600步的新模型，不是历史BC的r0。开发选择联合惩罚碰撞、超时与停车，不退回历史BC。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
py -3 -B -m unittest research.flynav_v03.engineer_tests -v
py -3 -B -m research.flynav_v03.engineer_run init --out results/flynav_v03_engineering_new
Copy-Item -LiteralPath results/flynav_v03_engineering_20261030_02/data -Destination results/flynav_v03_engineering_new -Recurse -Force
py -3 -B -m research.flynav_v03.engineer_run train --out results/flynav_v03_engineering_new --round 0 --updates 1600 --seeds 41 42 43
py -3 -B -m research.flynav_v03.engineer_run dev --out results/flynav_v03_engineering_new --round 0 --count 60 --seeds 41 42 43 --old
```

此命令复现最终固定状态池训练，不声称重新收集了数据。需要新收集时，collect --round 0为完整几何教师引导，后续collect --round 1使用同批新学生按世界轮转采集共享状态池；新收集与最终缓存数据的来源必须分开记录。最终先freeze保存所选权重信息，再test；确认打开后不再调参。最终是否可靠由真实S/C/T和轨迹决定。
