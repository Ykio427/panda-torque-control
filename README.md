# Franka Panda 关节力矩控制与抗扰跟踪

这个项目在 MuJoCo 动力学里比较三种七关节控制器。仿真每 2 ms 读取一次关节角和角速度，计算并限幅力矩，再调用 `mj_step` 推进物理状态。七个机械臂关节的模型内置位置伺服已禁用，夹爪保持原模型的执行器设置。

## 控制器与实验

令 (e=q_d-q)、`u = Kp * e + Kd * (dq_d - dq)`。

- **关节 PD** 使用 `u`。
- **PD + 重力补偿** 使用 `u + g(q)`。重力项通过标称模型在零速度下计算。
- **计算力矩控制** 使用 `M(q) @ (ddq_d + u / M_diag_start) + bias(q, dq)`。反馈按初始姿态惯量对角线归一化，因此这套增益只在初始惯量尺度上对齐。

三种方法使用相同的仿真步长、参考轨迹和力矩上限。每种方法分别测试标称模型、手部质心增加 0.5 kg、15 N 横向外力，以及负载加外力。力在仿真时间 1.15–1.35 s 施加在手部质心。补偿模型始终使用标称参数。所有力矩上限都是本实验配置。

## 实测结果

以下是默认五次多项式轨迹的全时段、全关节 RMSE，单位为 rad。

| 场景 | PD | PD + 重力补偿 | 计算力矩 |
|---|---:|---:|---:|
| 标称 | 0.11619 | 0.00395 | 0.00432 |
| 0.5 kg 负载 | 0.12826 | 0.01628 | 0.01185 |
| 15 N 外力 | 0.11599 | 0.00748 | 0.00674 |
| 负载 + 外力 | 0.12803 | 0.01731 | 0.01264 |

仅施加外力时，PD + 重力补偿用 **0.378 s** 回到误差阈值，计算力矩用 **0.316 s**。恢复定义为外力结束后，七个关节的绝对误差均低于 0.015 rad 且保持至少 0.2 s。默认轨迹的负载加外力场景中，三种方法都未在观测窗口内达到该判据。默认轨迹的 12 个场景组合均未触发力矩饱和。

重力补偿在这组增益下消除了大部分 PD 误差。计算力矩在默认轨迹的扰动工况更有优势，而标称工况下 PD + 重力补偿略好。改用从上一项目导出的 cuRobo 轨迹后，负载加外力工况的两种补偿方法几乎持平（约 0.0142 rad）。这些是固定轨迹和固定参数下的对照结果。

## 复现

### 负载与速度扫描

两条参考轨迹各覆盖 4 档未知负载（0、0.25、0.50、0.75 kg）和 4 档速度（1×–4×）。每个工况分别运行 PD + 重力补偿和计算力矩，共 64 次。此组不施加额外横向外力，控制器增益和力矩上限沿用基础实验。速度倍率重标时间轴，相应地按倍率及倍率平方缩放参考速度和加速度。运动段和后续保持段的 RMSE 单独统计。

- 计算力矩在 **28/32** 个配对工况的运动段 RMSE 更低，其中五次多项式轨迹 **15/16**、cuRobo 轨迹 **13/16**。差异以 0.1 mrad 作为判定阈值。
- 五次多项式轨迹在扫描范围内未触发力矩限幅。cuRobo 轨迹在 **3×、4×** 的 8 个工况中，计算力矩触发限幅，PD + 重力补偿在这组扫描中未触发。
- cuRobo 轨迹、0.75 kg 负载、4× 速度时，计算力矩的运动段 RMSE 为 **0.03292 rad**，PD + 重力补偿为 **0.03487 rad**。计算力矩在 **30.67%** 的运动周期内至少有一个关节触发限幅。误差略低的同时，力矩余量更小。这些结论适用于当前参考、增益和仿真限幅。

![负载与速度扫描](results_robustness/robustness_heatmaps.png)

在项目目录安装依赖。GitHub 源码版需要先从下面固定提交的 MuJoCo Menagerie 模型目录下载 panda.xml、scene.xml 和 assets，并放到 model/。完整项目 ZIP 已包含模型和原始数据。物理实验和离线统计可以在 CPU 上执行，视频渲染需要本机可用的图形上下文。

```bash
python -m pip install -r requirements.txt
python run_experiment.py --model model/scene.xml
python render_replay.py --model model/scene.xml
python run_experiment.py --model model/scene.xml --reference references/curobo_replanned.csv --output results_curobo
python run_robustness.py --model model/scene.xml --reference references/curobo_replanned.csv
```

每组实验保存每周期的目标角、实测角、施加力矩和限幅标志。每个输出目录有 `summary.json` 和 `tracking_errors.png`。默认目录的 MP4 是 MuJoCo 实际积分得到的姿态回放，画面以半速播放两种补偿控制在同一外力下的跟踪表现。CSV 参考使用零端点速度的三次样条，并把时长重标为 2.5 s，属于运控测试输入。

扫描结果单独保存到 `results_robustness/`，包括逐次汇总 CSV、JSON 和热图。

模型来自 [Google DeepMind MuJoCo Menagerie 的 Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/franka_emika_panda)（提交 `79a68d4`）。分发的模型文件和网格保留上游 Apache-2.0 许可，见 `model/LICENSE`。本项目的实验结果来自仿真。

### 同一路径的轨迹重定时

固定 cuRobo 参考路径、0.75 kg 未建模负载、计算力矩控制器增益和力矩限幅。用 4× 基线中观察到的饱和路段生成平滑局部降速曲线，并对比 23 个整体倍率与局部降速候选。以运动段饱和周期占比不超过 1% 为本组筛选条件。

| 方案 | 参考时长 | 运动段 RMSE | 饱和周期 |
|---|---:|---:|---:|
| 4× 统一加速 | 0.625 s | 0.03292 rad | 30.67% |
| 通过门槛的最快整体降速 | 1.111 s | 0.02265 rad | 0.54% |
| 通过门槛的最快局部降速 | 1.009 s | 0.02323 rad | 0.79% |

在本次候选集里，局部降速相对整体降速缩短了约 9.2% 的参考时长，误差略高。局部方案使用单调的时间映射，保持原几何路径，并用链式法则更新参考速度和加速度。限幅百分比在仿真回放中实测，1% 是离线筛选门槛。

```bash
python run_retiming.py --model model/scene.xml --reference references/curobo_replanned.csv
```

逐项结果和最优候选保存在 `results_retiming/`。

### 冻结参数复测

冻结整体倍率 2.25× 和局部增益 2，并复用 0.75 kg 工况编出的局部降速曲线。另用 0.15、0.40、0.65、1.00 kg 四档负载复测，轨迹分别采用原 cuRobo 路径和五次多项式路径。局部曲线按路径相位迁移，两种方案均不重新调参。16 次运行全部满足 1% 运动周期饱和率门槛。局部方案在八个配对工况均缩短约 9.2% 的参考时长，运动段 RMSE 均略高（增加约 0.018–1.20 mrad）。这是两条路径上固定调度的实测，参考时长由冻结的时间安排决定。

```bash
python run_retiming_holdout.py --model model/scene.xml --reference references/curobo_replanned.csv
```

复测结果保存在 `results_retiming_holdout/`。

[中文项目导读与前置知识](PROJECT_GUIDE_ZH.md)
