# NavMend

**连续视觉语言导航中的死锁检测与恢复**

[English](README.md) · [运行示例](#快速开始) · [评测环境](docs/environment.zh-CN.md) · [历史帧选择](navmend/ehrs.py) · [死锁检测](navmend/monitor.py)

一次转向可能让智能体看到指令中提到的门口。连续多次转向也可能让它在同一位置反复观察，却始终没有靠近门口。NavMend关注两个问题。在有限的视觉输入预算下，哪些观测值得保留？当视角不断变化时，如何判断智能体是否仍在向前推进？

公开版提供**R2R-CE和RxR-CE评测入口**。可以固定模型权重与评测回合，对比均匀采样和事件感知采样。两种设置都记录死锁警报，警报不会改变模型的动作序列。

| 代码 | 功能 |
| --- | --- |
| [历史选帧](navmend/ehrs.py) · [视觉记忆](navmend/memory.py) | 将动作执行前的图像与实际动作配对，选出含当前观测的8帧RGB图像 |
| [死锁检测](navmend/monitor.py) · [恢复队列](navmend/recovery.py) | 汇总多尺度动作与位姿证据，另提供按调用方给定顺序分派脱困动作的接口 |
| [NaVILA接口](navmend/navila.py) | 加载外部权重、构建多模态输入并将生成结果解析为原子动作 |
| [数据预处理](navmend/datasets.py) · [实验配置](configs/) | 生成固定顺序的回合清单，配置两个数据集的评测参数及检测窗口 |
| [评测入口](evaluation/run.py) · [回合执行](evaluation/episode.py) · [仿真接口](evaluation/simulator.py) | 在Habitat中执行导航，记录动作、位姿、调用次数与警报 |
| [指标汇总](evaluation/metrics.py) · [可视化](navmend/visualize.py) | 汇总逐回合成绩，生成包含轨迹、动作、航向与持续性计数的SVG图 |

自动选择脱困方向、触发后的历史重建、训练代码、权重和数据集均未随仓库发布。公开评测可用于比较历史选帧策略，无法直接复现下方完整系统的恢复成绩。

## 快速开始

| 用途 | 依赖文件 |
| --- | --- |
| 运行CPU示例、数据检查与测试 | [requirements-cpu.txt](requirements-cpu.txt)仅需NumPy和Pillow。 |
| 查阅完整实验的Linux评测环境 | [requirements.txt](requirements.txt)列出74项固定版本的依赖。[环境说明](docs/environment.zh-CN.md)另列CUDA、Habitat及兼容性调整。 |

建议在独立的Python 3.10环境中运行示例。进入仓库根目录，执行以下命令。

```bash
python -m pip install -r requirements-cpu.txt
python demo.py
python -m navmend.visualize --demo --output outputs/trace.svg
python -m unittest discover -s tests -v
```

[示例](demo.py)使用合成帧编号和位姿，无需安装Habitat或下载数据集。[测试目录](tests/)包含32项检查。

### 8帧预算下保留了哪些画面？

第一组示例包含编号为0至28的29帧观测。智能体在编号1、12和22的动作步转向。EHRS优先保留最近两次转向后的第一帧，因此用第**13**帧和第**23**帧替换相邻的均匀采样帧。两种方法都保留当前观测，即第28帧。

```text
Uniform    [0, 4, 8, 12, 16, 20, 24, 28]
EHRS       [0, 4, 8, 13, 16, 20, 23, 28]
```

### 连续转向何时触发警报？

第二组示例先让智能体前进20步，再让它每步右转15°。一条轨迹在转向4次后继续前进，另一条持续原地转向。下表记录检测器的持续性计数。

| 动作编号（从0开始） | 短暂转向后继续前进 | 持续原地转向 |
| ---: | ---: | ---: |
| 23 | 0 | 0 |
| 25 | 0 | 1 |
| 30 | 0 | 6 |
| 33 | 0 | 9 |
| 34 | 0 | **10，触发警报** |

默认设置下，检测最早从动作编号20开始，且运动记录中须包含前进动作。检测器在已填满的8、12和30步窗口中汇总异常类型，同类异常只计一次。每个满足检测条件的动作步中，若同时检出至少两类异常，计数加1，否则减1，最低为0。示例中，持续旋转的轨迹在动作编号34处首次达到触发阈值。实际触发时刻随轨迹而变化。

![合成轨迹中的原地转向与死锁警报](docs/rotation-demo.svg)

## 运行评测

从[评测指南](docs/evaluation.md)确认数据目录和NaVILA源码版本，按[环境说明](docs/environment.zh-CN.md)配置GPU环境。已有解压后的标注和参考轨迹时，可在CPU上先检查回合覆盖及场景文件。

```bash
python -m evaluation.run --dataset r2r --data /path/to/vlnce-data --dry-run
python -m evaluation.run --dataset rxr --data /path/to/vlnce-data --dry-run
```

正式评测时，去掉`--dry-run`并指定上游代码目录、权重目录和新的输出目录。下例运行R2R-CE首个回合。改用`--dataset rxr`即可切换到RxR-CE，使用`--history uniform`和独立输出目录即可进行均匀采样对照。省略`--limit 1`可评测所选划分的全部回合。

```bash
python -m evaluation.run --dataset r2r --data /path/to/vlnce-data --upstream ../NaVILA --model /path/to/navila-llama3-8b-8f --history ehrs --limit 1 --out runs/r2r-smoke
python -m evaluation.metrics runs/r2r-smoke/results.json
python -m navmend.visualize --input runs/r2r-smoke/traces/1.jsonl --output runs/r2r-smoke/trace.svg
```

公开评测在单进程内依次执行所选回合。论文中的RxR-CE实验按回合启动独立进程，二者的耗时不能直接对比。目前已验证真实标注预处理和模拟接口测试，尚未在GPU上完整运行此公开评测程序。

## 调用方式

```python
from navmend import DeadlockMonitor, select_frames

# 用帧编号代替RGB图像，便于观察选帧结果。
frames = list(range(29))
labels = ["move forward"] * 28 + ["current"]
for step in (1, 12, 22):
    labels[step] = "turn right"
print(select_frames(frames, labels))

monitor = DeadlockMonitor()
pose = {"position": [0.0, 0.0, -0.25], "yaw_deg": 0.0}
event = monitor.update(1, pose)
assert event is None
```

- **观测与动作的对应关系**　历史帧与取得该帧后实际执行的动作配对。最后加入当前观测及标签`"current"`。不足8帧时在序列开头补黑帧。缺少动作标签或标签数量不匹配时，退回均匀采样。
- **转向事件**　选帧器识别包含`turn left`或`turn right`的文本标签，忽略大小写。连续转向合并为一次事件，结束后的第一帧为候选帧。默认考虑最近两次事件，传入`max_turn_events=0`时保留均匀采样结果。
- **位姿与动作编号**　每个回合新建一个检测器。每次执行动作且回合尚未结束时，传入执行后的三维位置`[x, y, z]`（米）和航向角`yaw_deg`（度）。水平位移在x–z平面计算。动作1、2、3分别表示前进、左转、右转。每步都需要有效位姿，位置缺失可能被误判为零位移。完整实验的检测器使用Habitat提供的真值位姿。
- **检测结果**　若返回值非空，可从`event["reasons"]`与`event["features"]`读取异常类型及各窗口证据。外部控制器接管时可调用`reset_after_recovery()`清空运动记录与持续性计数，保留冷却状态和已触发次数。

## 完整系统的实验结果

下表来自完整系统在Val-Unseen划分上的评测记录。公开版关闭自动恢复，下表并非其运行结果。

| 数据集 | 成功回合数 / 总回合数 | SR（%） | SPL（%） | 导航模型权重 |
| --- | ---: | ---: | ---: | --- |
| R2R-CE | 1,117 / 1,839 | 60.74 | 54.09 | NaVILA 8B加R2R LoRA及微调后的多模态投影器 |
| RxR-CE | 650 / 1,223 | 53.15 | 45.67 | NaVILA 8B官方权重 |

SR表示任务成功率，SPL表示路径长度加权成功率。RxR-CE评测覆盖美式英语子集的1,223条向导指令，基线与完整方法使用相同权重。R2R-CE完整方法和原始基线使用了不同的模型权重，因此两者之间的成绩差异无法单独衡量推理模块的贡献。

上游代码来源及许可见[NOTICE.md](NOTICE.md)。
