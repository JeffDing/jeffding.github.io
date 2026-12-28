## 环境介绍

### 硬件环境

- NPU：
  - 1 × Ascend910C
  - 2 × Ascend910B
  - 1 × Ascend950DT

### 软件版本

| 组件 | 版本 |
| --- | --- |
| CANN | 9.3.0 |

## 环境配置

### 安装 CANN

```bash
# Ascend-cann 为驱动、Toolkit 合一包
wget https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann_9.2.1_linux-aarch64.run
bash ./Ascend-cann_9.2.1_linux-aarch64.run --install

wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-910b-ops_9.2.1_linux-aarch64.run
bash ./Ascend-cann-910b-ops_9.2.1_linux-aarch64.run --install

# 配置 Toolkit 环境变量（如下命令以 root 用户为例，请以实际安装路径为准）
source /usr/local/Ascend/cann/set_env.sh

wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-nnal_9.2.1_linux-aarch64.run
bash ./Ascend-cann-nnal_9.2.1_linux-aarch64.run --install

# 配置 NNAL 包 ATB 加速库环境变量（如下命令以 root 用户为例，请以实际安装路径为准）
source /usr/local/Ascend/nnal/atb/set_env.sh
```

### 安装 conda

```bash
unset PYTHONPATH

# 安装 miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh
bash Miniconda3-latest-Linux-aarch64.sh

# 加载 conda 配置
source ~/.bashrc
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2

conda create -n model_lab python=3.12 -y
conda activate model_lab
```

### 安装 TorchNPU

```bash
pip install torch==2.10 torchvision torchaudio==2.10 \
    --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.10.post7
```

### 安装 Triton-Ascend

```bash
pip uninstall -y triton triton-ascend
pip install \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "triton-ascend===3.6.0.post3"

pip install --no-deps \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "flash-linear-attention-npu-a2==26.11.0"
```

> **说明**：`flash-linear-attention` 安装包文件名按硬件选择：
>
> - A2：`flash-linear-attention-npu-a2`
> - A3：`flash-linear-attention-npu-a3`
> - 950：`flash-linear-attention-npu-a5`

### 安装 VLLM-Ascend

```bash
# 安装 vLLM
git clone -b v0.34.0 --depth 1 https://github.com/vllm-project/vllm.git
cd vllm
VLLM_TARGET_DEVICE=empty pip install -v -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
cd ..

# 安装 vLLM Ascend
git clone -b v0.34.0rc1 --depth 1 https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
pip install -v -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
cd ..
```

### 安装 VLLM-Omni

```bash
git clone https://github.com/vllm-project/vllm-omni --depth 1 -b v0.34.0rc1
cd vllm-omni
pip install -r requirements/npu.txt \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly \
    --extra-index-url https://ascend.devcloud.huaweicloud.com/cann/pypi/simple/
VLLM_OMNI_TARGET_DEVICE=npu pip install -v -e . --no-build-isolation \
    -i https://mirrors.aliyun.com/pypi/simple
```

### 安装新版本 Transformers 及 peft

```bash
pip install transformers==5.27.1
pip install peft==0.22
```

### 卸载 smg-grpc 包

```bash
pip uninstall -y smg-grpc-servicer smg-grpc-proto
```

### 更新 opencv-python

```bash
pip uninstall opencv-python opencv-python-headless -y
pip install opencv-python-headless
```

## MiniMax-H3-Image

### 模型下载

```bash
pip install modelscope
modelscope download --model MiniMax/MiniMax-H3-Image \
    --local_dir ./models/MiniMax-H3-Image
```

### VLLM-Ascend 部署

#### Ascend 910B 单卡 offload 方案

```bash
export MODEL=/workspace/models/MiniMax-H3-Image
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name MiniMax-H3-Image \
    --enforce-eager \
    --num-gpus 1 \
    --tensor-parallel-size 1 \
    --usp 1 \
    --text-encoder-tp-size 1 \
    --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'
```

#### Ascend A2/A3 2 卡部署方案

```bash
export MODEL=/workspace/models/MiniMax-H3-Image
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name MiniMax-H3-Image \
    --enforce-eager \
    --num-gpus 2 \
    --tensor-parallel-size 2 \
    --usp 1 \
    --text-encoder-tp-size 2
```

#### Ascend950PR 部署

```bash
export MODEL=/workspace/models/MiniMax-H3-Image
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name MiniMax-H3-Image \
    --enforce-eager \
    --num-gpus 4 \
    --tensor-parallel-size 1 \
    --usp 4 \
    --text-encoder-tp-size 4 \
    --diffusion-offload-config '{"mode":"layer","components":["dit"]}'
```

### 模型推理

#### 文生图示例

```bash
curl -fsS http://127.0.0.1:8000/v1/images/generations \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "MiniMax-H3-Image",
        "prompt": "Documentary photograph of a lighthouse keeper on a cliff at dawn, Kodak Portra 400",
        "size": "2048x2048",
        "seed": 42,
        "response_format": "b64_json"
    }' | jq -er '.data[0].b64_json' | base64 -d > t2i-2048.png
```

#### 参考图像编辑示例

```bash
export ASSETS=/workspace/models/MiniMax-H3-Image/examples
curl -fsS http://127.0.0.1:8000/v1/images/edits \
    -F 'model=/workspace/models/MiniMax-H3-Image' \
    -F "image=@$ASSETS/reference1.png;type=image/png" \
    -F "prompt=<$ASSETS/prompt.edit.txt" \
    -F 'size=4096x4096' \
    -F 'seed=1234' \
    -F 'generator_device=cpu' \
    -F 'response_format=b64_json' \
    -F 'output_format=png' \
    | jq -er '.data[0].b64_json' | base64 -d > edit-4096.png
```

### 推理命令

#### 文生图

```bash
curl -fsS http://127.0.0.1:8000/v1/images/generations \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "MiniMax-H3-Image",
        "prompt": "一个满负荷工作的超级计算机机房，场景中是一排雄伟的计算机机柜",
        "size": "2048x1080",
        "seed": 42,
        "quality": "exact",
        "response_format": "b64_json"
    }' | jq -er '.data[0].b64_json' | base64 -d > t2i-2048.png
```

#### 图像编辑

示例图片：

```bash
export ASSETS=/workspace/photo
curl -fsS http://127.0.0.1:8000/v1/images/edits \
    -F 'model=/workspace/models/MiniMax-H3-Image' \
    -F "image=@$ASSETS/reference1.png;type=image/png" \
    -F "prompt=</workspace/photo/prompt.txt" \
    -F 'size=4096x4096' \
    -F 'seed=1234' \
    -F 'generator_device=cpu' \
    -F 'quality=exact' \
    -F 'response_format=b64_json' \
    -F 'output_format=png' \
    | jq -er '.data[0].b64_json' | base64 -d > edit-4096.png
```

自定义图片：

```bash
curl -fsS http://127.0.0.1:8000/v1/images/edits \
    -F 'model=/workspace/models/MiniMax-H3-Image' \
    -F "image=@/workspace/photo/photo.jpg;type=image/jpeg" \
    -F "prompt=</workspace/photo/prompt.txt" \
    -F 'size=3840x2592' \
    -F 'seed=1234' \
    -F 'generator_device=cpu' \
    -F 'quality=exact' \
    -F 'response_format=b64_json' \
    -F 'output_format=png' \
    | jq -er '.data[0].b64_json' | base64 -d > edit-4096.png
```

## MiniMax-H3

### 模型下载

```bash
pip install modelscope
modelscope download --model MiniMax/MiniMax-H3 \
    --local_dir /tmp/models/MiniMax-H3
```

### 部署模型

#### 720p

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=14400
export DLO_RESIDENT_LAYERS=0
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600

vllm serve /tmp/models/MiniMax-H3 \
    --omni \
    --task-type t2va \
    --host 0.0.0.0 \
    --port 8000 \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --text-encoder-tp-size 2 \
    --vae-patch-parallel-size 2 \
    --vae-parallel-mode tile \
    --vae-use-tiling \
    --enable-distributed-layerwise-offload \
    --dlo-no-use-allgather \
    --dlo-resident-layers ${DLO_RESIDENT_LAYERS} \
    --enforce-eager
```

#### 1080p

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export DLO_RESIDENT_LAYERS=0
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=18000
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=18000

vllm serve /workspace/models/MiniMax-H3 \
    --omni \
    --task-type t2va \
    --host 0.0.0.0 \
    --port 8000 \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --text-encoder-tp-size 2 \
    --vae-patch-parallel-size 2 \
    --vae-parallel-mode tile \
    --vae-use-tiling \
    --enable-distributed-layerwise-offload \
    --dlo-no-use-allgather \
    --dlo-resident-layers ${DLO_RESIDENT_LAYERS} \
    --enforce-eager
```

### 模型推理

#### 720p

```bash
# 1. 健康检查
curl --fail http://127.0.0.1:8000/health && echo "  health OK"

# 2. 同步生成
curl --fail-with-body -sS --max-time 14400 \
    -X POST http://127.0.0.1:8000/v1/videos/sync \
    -F 'prompt=At night, three cats march into a bedroom playing tiny brass instruments, then abruptly file out, with synchronized room ambience.' \
    -F 'width=1920' \
    -F 'height=1080' \
    -F 'fps=24' \
    -F 'num_inference_steps=50' \
    -F 'flow_shift=12' \
    -F 'seed=1101' \
    -F 'extra_params={"task":"t2va","aspect_ratio":"16:9","duration":15.0,"audio_flow_shift":3.0}' \
    -o minimax-h3-t2va-1080p-15s.mp4

ffprobe -v error -show_entries \
    stream=index,codec_name,width,height,r_frame_rate,sample_rate,channels \
    -of json minimax-h3-t2va.mp4
ffmpeg -v error -i minimax-h3-t2va.mp4 \
    -map 0:v:0 -map 0:a:0 -f null -
```

#### 1080p

```bash
# 1. 健康检查
curl --fail http://127.0.0.1:8000/health && echo "  health OK"

# 2. 同步生成
curl --fail-with-body -sS --max-time 18000 \
    -X POST http://127.0.0.1:8000/v1/videos/sync \
    -F 'prompt=At night, three cats march into a bedroom playing tiny brass instruments, then abruptly file out, with synchronized room ambience.' \
    -F 'width=1920' \
    -F 'height=1080' \
    -F 'fps=24' \
    -F 'num_inference_steps=20' \
    -F 'flow_shift=12' \
    -F 'seed=1101' \
    -F 'extra_params={"task":"t2va","aspect_ratio":"16:9","duration":15.0,"audio_flow_shift":3.0}' \
    -o minimax-1080p-15s.mp4
```
