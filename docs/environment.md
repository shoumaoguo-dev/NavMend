# NavMend evaluation environment

[中文说明](environment.zh-CN.md) · [Back to the README](../README.md)

For the demo and offline tools, follow the [CPU quick start](../README.md#quick-start). The remainder of this guide documents the **Linux x86_64** environment behind the full VLN-CE experiments. The [public runner](evaluation.md) supports monitoring and sampling comparisons. Automatic recovery, model weights and data are outside this release.

| File | Purpose |
| --- | --- |
| [requirements-cpu.txt](../requirements-cpu.txt) | Demo and tests, with NumPy and Pillow |
| [requirements.txt](../requirements.txt) | 74 version pins for a compatible evaluation environment |
| [server-packages.tsv](server-packages.tsv) | Original inventory of 236 distributions on 2026-12-17, including optional and conflicting packages. Use for reference only. |

## 1. Prepare Python and PyTorch

The server used CPython 3.10.20, PyTorch 2.3.0+cu121, torchvision 0.18.0+cu121 and CUDA 12.1. Run the commands from the repository root. Use a fresh environment and empty sibling directories for the Habitat checkouts.

For full evaluation, use a Linux host with Git, a C++ toolchain, CMake, EGL/OpenGL development files and an NVIDIA driver compatible with CUDA 12.1. Install the GPU wheels before packages that inspect PyTorch during setup.

```bash
conda create -n navmend-eval python=3.10.20 pip -y
conda activate navmend-eval
python -m pip install setuptools==81.0.0 wheel==0.47.0 packaging==26.0 ninja==1.13.0 numpy==1.23.5
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
DS_BUILD_OPS=0 python -m pip install --no-build-isolation -r requirements.txt
```

The server imports DeepSpeed and TensorFlow during evaluator registration. Both are included in the evaluation dependency list. The original PyTorch installation also reported torchaudio 2.3.0. Audio is unused here.

## 2. Install vision extensions

The server used FlashAttention 2.5.8 and the S² wrapper at the commit below. The wheel matches the Linux CPython 3.10, Torch 2.3, CUDA 12.x, C++11 ABI false combination in the upstream [NaVILA instructions](https://github.com/AnjieCheng/NaVILA/tree/76b98f233dd0fff05dfcd69435eec6740febff9d#evaluation). Check the ABI and Torch version before selecting this binary.

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI)'
python -m pip install "s2wrapper @ git+https://github.com/bfshi/scaling_on_scales.git@9c008a37540e761f53574b488979db6e49a64312"
python -m pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
```

If a matching binary is unavailable, build `flash-attn==2.5.8` with `--no-build-isolation` using the CUDA toolkit and compiler matching the local PyTorch build.

## 3. Build Habitat from source

The server used Habitat-Sim and Habitat-Lab 0.1.7. Its simulator build had headless rendering and Python bindings enabled, with CUDA simulator features and Bullet disabled. The navigation policy still uses the GPU. Check the [VLN-CE setup](https://github.com/jacobkrantz/VLN-CE#setup) for native prerequisites. These old source trees may need platform-specific build fixes.

```bash
git clone https://github.com/facebookresearch/habitat-sim.git ../habitat-sim
git -C ../habitat-sim checkout 856d4b08c1a2632626bf0d205bf46471a99502b7
git -C ../habitat-sim submodule update --init --recursive
(cd ../habitat-sim && python setup.py install --headless)
git clone https://github.com/facebookresearch/habitat-lab.git ../habitat-lab
git -C ../habitat-lab checkout d6ed1c0a0e786f16f261de2beafe347f4186d0d8
export PYTHONPATH="$(realpath ../habitat-lab)${PYTHONPATH:+:$PYTHONPATH}"
```

Keep the Habitat-Lab checkout on `PYTHONPATH` when starting a new shell. This exposes both `habitat` and `habitat_baselines`. Magnum bindings must match the Habitat-Sim build. The server's Habitat-Lab baseline requirements file had local edits. Installing that older project's entire dependency list may override the tested pins.

## 4. Check the installation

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

The full system also used a separate [NaVILA checkout](https://github.com/AnjieCheng/NaVILA/tree/76b98f233dd0fff05dfcd69435eec6740febff9d) on `PYTHONPATH`. Its package installer may overwrite the NumPy and WebDataset versions listed here. The checks above cover library imports and pose arithmetic. They do not run the benchmark.

## Differences from the captured server

- TensorFlow 2.12.0 needs NumPy below 1.24. The server had NumPy 1.23.5 and numpy-quaternion 2024.0.13, whose metadata requires NumPy 1.25 or newer. The clean installation pins numpy-quaternion 2023.0.4. Its rotation calculation and the NaVILA trainer import were checked in a temporary directory on the server.
- MoviePy 2.2.1 also requests newer NumPy. The video-disabled evaluation path omits it. TensorBoard 2.12.3 is used without the overlapping nightly distribution.
- The server had a local VILA checkout declaring NumPy 1.26.0 and WebDataset 0.2.86. The evaluator actually used 1.23.5 and 0.1.103, respectively. Transformers was imported from a local 4.37.2 source tree. A PyPI version pin cannot capture unpublished source edits.
- The existing decord 0.6.0 installation imported successfully, but its installed metadata carried a CPython 3.6 wheel tag. Use the Python 3 Linux wheel from the package index.
- This profile targets evaluation. The training recipe may require additional tooling. In particular, the existing bitsandbytes 0.41.0 installation reported missing GPU support in CPU mode.

A cross-platform dependency check resolved 152 packages for Linux CPython 3.10 using explicit metadata for DeepSpeed 0.10.3. Server checks covered import and pose operations in the existing environment with an isolated compatibility override. A full clean simulator build and GPU navigation run remain unverified.
