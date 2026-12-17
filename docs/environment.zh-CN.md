# NavMend评测环境

[English](environment.md) · [返回项目说明](../README.zh-CN.md)

运行CPU示例和离线工具时，按[快速开始](../README.zh-CN.md#快速开始)安装CPU依赖即可。以下内容记录完整VLN-CE实验的Linux x86_64环境。[公开版评测程序](evaluation.md)支持选帧对照和死锁监测，自动恢复策略、权重和数据集未随仓库发布。

| 文件 | 用途 |
| --- | --- |
| [requirements-cpu.txt](../requirements-cpu.txt) | 示例和测试使用的NumPy与Pillow |
| [requirements.txt](../requirements.txt) | 按服务器环境整理的74项评测依赖，已调整存在冲突的版本 |
| [server-packages.tsv](server-packages.tsv) | 2026年12月17日记录的236项服务器安装信息，包含可选工具和冲突版本，仅供核对 |

## 1. 准备Python与PyTorch

实验服务器使用Python 3.10.20、PyTorch 2.3.0+cu121、torchvision 0.18.0+cu121和CUDA 12.1。Linux主机需要支持CUDA 12.1的NVIDIA驱动、Git、C++编译工具链、CMake和EGL/OpenGL开发库。以下命令从仓库根目录执行。建议新建环境，并为后续的Habitat源码预留同级目录。

```bash
conda create -n navmend-eval python=3.10.20 pip -y
conda activate navmend-eval
python -m pip install setuptools==81.0.0 wheel==0.47.0 packaging==26.0 ninja==1.13.0 numpy==1.23.5
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
DS_BUILD_OPS=0 python -m pip install --no-build-isolation -r requirements.txt
```

部分依赖在安装时需要读取PyTorch版本，因此先安装对应的CUDA构建。评测程序注册时会导入DeepSpeed和TensorFlow，二者均列入评测依赖。

## 2. 安装视觉扩展

服务器使用FlashAttention 2.5.8及下列提交版本的S²封装库。先核对Torch版本、CUDA版本和C++ ABI。下列[NaVILA安装说明](https://github.com/AnjieCheng/NaVILA/tree/76b98f233dd0fff05dfcd69435eec6740febff9d#evaluation)所用的二进制包适用于Linux、CPython 3.10、Torch 2.3、CUDA 12.x及C++11 ABI为false的组合。

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI)'
python -m pip install "s2wrapper @ git+https://github.com/bfshi/scaling_on_scales.git@9c008a37540e761f53574b488979db6e49a64312"
python -m pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
```

如果没有匹配的二进制包，可在与本机PyTorch匹配的CUDA工具链下使用`--no-build-isolation`编译`flash-attn==2.5.8`。

## 3. 编译Habitat

实验使用Habitat-Sim和Habitat-Lab 0.1.7。模拟器启用无窗口渲染及Python绑定，关闭模拟器自身的CUDA功能和Bullet。导航模型仍使用GPU。原生依赖见[VLN-CE安装说明](https://github.com/jacobkrantz/VLN-CE#setup)，旧版源码在部分系统上可能需要额外的编译适配。

```bash
git clone https://github.com/facebookresearch/habitat-sim.git ../habitat-sim
git -C ../habitat-sim checkout 856d4b08c1a2632626bf0d205bf46471a99502b7
git -C ../habitat-sim submodule update --init --recursive
(cd ../habitat-sim && python setup.py install --headless)
git clone https://github.com/facebookresearch/habitat-lab.git ../habitat-lab
git -C ../habitat-lab checkout d6ed1c0a0e786f16f261de2beafe347f4186d0d8
export PYTHONPATH="$(realpath ../habitat-lab)${PYTHONPATH:+:$PYTHONPATH}"
```

打开新终端后需恢复Habitat-Lab的`PYTHONPATH`，使`habitat`和`habitat_baselines`都能导入。Magnum绑定要与Habitat-Sim构建匹配。服务器上的Habitat-Lab依赖文件有本地调整，直接安装上游全部依赖可能覆盖本清单中的版本。

## 4. 检查依赖与位姿计算

```bash
python -m pip check
python - <<'PY'
import numpy as np
import quaternion
import torch, torchvision, transformers, peft, deepspeed
import flash_attn, s2wrapper, decord, tensorflow
import habitat_sim, magnum, habitat, habitat_baselines
from habitat.utils.geometry_utils import quaternion_rotate_vector
v = np.array([0.0, 0.0, -1.0])
assert np.allclose(quaternion_rotate_vector(np.quaternion(1, 0, 0, 0), v), v)
print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
print("GPU available", torch.cuda.is_available())
PY
```

完整系统还将独立的[NaVILA源码目录](https://github.com/AnjieCheng/NaVILA/tree/76b98f233dd0fff05dfcd69435eec6740febff9d)加入`PYTHONPATH`。其安装程序可能覆盖NumPy和WebDataset版本。上面的检查仅涉及依赖和位姿计算。

## 版本调整与验证范围

- TensorFlow 2.12.0要求NumPy低于1.24。服务器中的NumPy为1.23.5，而numpy-quaternion 2024.0.13声明要求NumPy至少为1.25。因此安装清单使用numpy-quaternion 2023.0.4。该版本已在服务器临时目录中通过向量旋转计算和NaVILA评测模块导入检查。
- MoviePy 2.2.1也要求更高版本的NumPy。清单面向关闭视频输出的评测流程，省略MoviePy，并仅保留TensorBoard 2.12.3。
- 服务器本地VILA声明依赖NumPy 1.26.0和WebDataset 0.2.86，实际加载的版本分别为1.23.5和0.1.103。Transformers来自本地4.37.2源码，版本号无法覆盖本地源码差异。
- 服务器中的decord 0.6.0可正常导入，但元数据带有CPython 3.6标记。新环境宜使用包索引中的Python 3 Linux构建。
- 针对Linux和CPython 3.10的跨平台依赖解析共得到152项，解析时显式提供了DeepSpeed 0.10.3的依赖元数据。尚未在全新环境中完整编译模拟器或重新运行GPU导航评测。
