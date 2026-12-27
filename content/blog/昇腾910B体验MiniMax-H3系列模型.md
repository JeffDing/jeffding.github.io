## 环境介绍

| 项目 | 配置 |
| --- | --- |
| 平台 | 焕新社区 |
| NPU | 2 × Ascend910B |
| CANN | 9.3.0 |
| VLLM | 0.34.0+empty |
| VLLM-Ascend | 0.34.0rc1 |
| 镜像 | vLLM-Omni_0.34.0rc1 |

## 环境配置

### 安装 CANN

```bash
# Ascend-cann 为驱动、Toolkit 合一包
wget https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/CANN/CANN%209.3.0-beta.2/Ascend-cann_9.3.0-beta.2_linux-aarch64.run
bash ./Ascend-cann_9.3.0-beta.2_linux-aarch64.run --install

wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.3.T3/Ascend-cann-910b-ops_9.3.0-beta.2_linux-aarch64.run
bash ./Ascend-cann-910b-ops_9.3.0-beta.2_linux-aarch64.run --install

# 配置 Toolkit 环境变量（如下命令以 root 用户为例，请以实际安装路径为准）
source /usr/local/Ascend/cann/set_env.sh

wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.3.T3/Ascend-cann-nnal_9.3.0-beta.2_linux-aarch64.run
bash ./Ascend-cann-nnal_9.3.0-beta.2_linux-aarch64.run --install

# 配置 NNAL 包 ATB 加速库环境变量（如下命令以 root 用户为例，请以实际安装路径为准）
source /usr/local/Ascend/nnal/atb/set_env.sh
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
    "triton-ascend===3.6.0.post2"

pip install --no-deps \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "flash-linear-attention-npu-a2==26.9.1"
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

## VLLM-Ascend 部署

### 安装 VLLM-Ascend

```bash
# 创建目录存放文件
mkdir toos
cd tools

# 安装 vLLM
git clone -b v0.34.0 --depth 1 https://github.com/vllm-project/vllm.git
cd vllm
VLLM_TARGET_DEVICE=empty pip install -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
cd ..

# 安装 vLLM Ascend
git clone --depth 1 -b v0.34.0rc1 https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
git submodule update --init --recursive
pip install -e . \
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
VLLM_OMNI_TARGET_DEVICE=npu pip install -e . --no-build-isolation \
    -i https://mirrors.huaweicloud.com/ascend/repos/pypi
```

## MiniMax-H3-Image

### 模型下载

```bash
pip install modelscope
modelscope download --model MiniMax/MiniMax-H3-Image \
    --local_dir /tmp/models/MiniMax-H3-Image
```

### 部署模型

#### 多卡部署

```bash
export MODEL=/tmp/models/MiniMax-H3-Image
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name MiniMax-H3-Image \
    --num-gpus 2 \
    --usp 2 \
    --diffusion-offload-config '{"mode":"layer","components":["dit"]}'
```

执行时的资源占用情况：

```text
+------------------------------------------------------------------------------------------------+
| npu-smi 25.5.2                   Version: 25.5.2                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 2     910B2               | OK            | 189.3       34                0    / 0             |
| 0                         | 0000:C2:00.0  | 36          0    / 0          60931/ 65536         |
+===========================+===============+====================================================+
| 3     910B2               | OK            | 190.8       40                0    / 0             |
| 0                         | 0000:02:00.0  | 39          0    / 0          11791/ 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 2       0                 | 288741        | vLLM-OmniDiff            | 57535                   |
+===========================+===============+====================================================+
| 3       0                 | 288742        | vLLM-OmniDiff            | 8392                    |
+===========================+===============+====================================================+
```

#### 单卡部署

```bash
export MODEL=/tmp/models/MiniMax-H3-Image
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
MINDIESD_DIR="$(python3 -c 'import mindiesd, os; print(os.path.dirname(mindiesd.__file__))')"
export ASCEND_CUSTOM_OPP_PATH="${MINDIESD_DIR}/ops/vendors/customize_transformer:${MINDIESD_DIR}/ops/vendors/aie_ascendc"

vllm serve "${MODEL}" --omni \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name MiniMax-H3-Image \
    --enforce-eager \
    --num-gpus 1 \
    --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'
```

执行时的资源占用情况：

```text
+------------------------------------------------------------------------------------------------+
| npu-smi 25.5.2                   Version: 25.5.2                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 1     910B2               | OK            | 200.5       37                0    / 0             |
| 0                         | 0000:01:00.0  | 33          0    / 0          10032/ 65536         |
+===========================+===============+====================================================+
| 3     910B2               | OK            | 92.6        37                0    / 0             |
| 0                         | 0000:02:00.0  | 0           0    / 0          3444 / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 1       0                 | 295031        | vllm                     | 6637                    |
+===========================+===============+====================================================+
| No running processes found in NPU 3                                                            |
+===========================+===============+====================================================+
```

### 模型推理

```bash

curl -fsS http://127.0.0.1:8000/v1/images/generations \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "MiniMax-H3-Image",
        "prompt": "一群蓝色的鲸鱼在太平洋游玩嬉戏",
        "size": "2048x2048",
        "seed": 42,
        "response_format": "b64_json"
    }' | jq -er '.data[0].b64_json' | base64 -d > t2i-2048.png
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
