# 环境介绍

平台：HiDevLab

NPU：
1 * Ascend910C
2 * Ascend910B
1 * Ascend950DT

CANN：9.2.1


# 环境配置

## 安装conda

```Bash
unset PYTHONPATH
# 安装miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh
bash Miniconda3-latest-Linux-aarch64.sh

#加载conda配置
source ~/.bashrc
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2
```

## 安装TorchNPU

```Bash
pip install torch==2.10 torchvision torchaudio==2.10 --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.10.post7
```

## 安装Triton-Ascend

```Bash
pip uninstall -y triton triton-ascend
pip install \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "triton-ascend===3.6.0.post2"

pip install --no-deps \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "flash-linear-attention-npu-a5==26.9.1"
    
'''
flash-linear-attention安装包文件名
a2：flash-linear-attention-npu-a2
a3：flash-linear-attention-npu-a3
950：flash-linear-attention-npu-a5
'''
```

# 下载模型

模型地址：

https://www.modelscope.cn/models/MiniMax/MiniMax-H3-Image

```Bash
pip install modelscope
modelscope download --model MiniMax/MiniMax-H3-Image --local_dir ./models/MiniMax-H3-Image
```

# VLLM-Ascend部署

## 安装VLLM-Ascend

```Bash
# Install vLLM.
git clone -b v0.34.0 --depth 1 https://github.com/vllm-project/vllm.git
cd vllm
VLLM_TARGET_DEVICE=empty pip install -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
cd ..

# Install vLLM Ascend.
git clone -b v0.34.0rc1 --depth 1 https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
git submodule update --init --recursive
pip install -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
cd ..
```

## 安装依赖

```Bash
pip install cann-shmem  --index-url https://ascend.devcloud.huaweicloud.com/cann/pypi/simple/
```

## 安装VLLM-Omni

```Bash
git clone https://github.com/vllm-project/vllm-omni --depth 1 -b v0.34.0rc1
cd vllm-omni
pip install -r requirements/npu.txt \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly \
    --extra-index-url https://ascend.devcloud.huaweicloud.com/cann/pypi/simple/
VLLM_OMNI_TARGET_DEVICE=npu pip install -e . --no-build-isolation -i https://mirrors.aliyun.com/pypi/simple
```

## 部署模型

### 单卡
Ascend 910B 单卡offloda方案
```
export MODEL=/workspace/models/MiniMax-H3-Image 
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 8000 \
  --served-model-name MiniMax-H3-Image \
  --enforce-eager \
  --num-gpus 1 \
  --tensor-parallel-size 1 \
  --usp 1 \
  --text-encoder-tp-size 1 \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'
```

Ascend910 A2/A3 2卡部署方案
```
export MODEL=/workspace/models/MiniMax-H3-Image
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 8000 \
  --served-model-name MiniMax-H3-Image \
  --enforce-eager \
  --num-gpus 2 \
  --tensor-parallel-size 2 \
  --usp 1 \
  --text-encoder-tp-size 2
```

Ascend950PR部署
```Bash
export MODEL=/workspace/models/MiniMax-H3-Image
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 8000 \
  --served-model-name MiniMax-H3-Image \
  --enforce-eager \
  --num-gpus 4 \
  --tensor-parallel-size 1 \
  --usp 4 \
  --text-encoder-tp-size 4 \
  --diffusion-offload-config '{"mode":"layer","components":["dit"]}'
```

## 模型推理

### 文生图示例

```Bash
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"MiniMaxAI/MiniMax-H3-Image",
    "prompt":"Documentary photograph of a lighthouse keeper on a cliff at dawn, Kodak Portra 400",
    "size":"2048x2048",
    "seed":42,
    "response_format":"b64_json"
  }' | jq -er '.data[0].b64_json' | base64 -d > t2i-2048.png
```

### 参考图像编辑示例

```Bash
export ASSETS=/workspace/models/MiniMax-H3-Image/examples
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F 'model=/workspace/models/MiniMax-H3-Image' \
  -F "image=@$ASSETS/reference1.png;type=image/png" \
  -F "prompt=<$ASSETS/prompt.edit.txt" \
  -F 'size=4096x4096' \
  -F 'seed=1234' -F 'generator_device=cpu' \
  -F 'response_format=b64_json' -F 'output_format=png' \
  | jq -er '.data[0].b64_json' | base64 -d > edit-4096.png
```

# Sglang部署

## 环境配置

### 安装MemFabric

```Bash
pip install memfabric-hybrid==1.2.1
mfcli kernel install --soc-version A5
pip install memfabric-zbal==1.1.3
pip install memcache_hybrid==1.2.1
```

### 安装SGL-Kernel

```Bash
git clone https://github.com/sgl-project/sgl-kernel-npu --depth 1
# 安装DeepEP
# A5: bash build.sh -a deepep Ascend950
# A3: bash build.sh -a deepep
# A2: bash build.sh -a deepep2
cd sgl-kernel-npu
bash build.sh -a deepep Ascend950

pip install output/deep_ep-1.0.0+d9261669.cann.9.1.0.beta.3.b100-cp312-cp312-linux_aarch64.whl

# 安装SGL-Kernel
bash build.sh -a kernels Ascend950
pip install output/sgl_kernel_npu-2026.9.0-cp312-cp312-linux_aarch64.whl
```

### 从源码安装 SGLang

```Bash
git clone https://github.com/sgl-project/sglang.git --depth 1
cd sglang
mv python/pyproject_npu.toml python/pyproject.toml
pip install -e python[all_npu]
```

## 部署命令

```Bash
sglang serve /workspace/models/MiniMax-H3-Image \
    --model-type diffusion \
    --port 8000 \
    --host 0.0.0.0
```

## 推理命令

### 文生图

```C++
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"MiniMaxAI/MiniMax-H3-Image",
    "prompt":"一个满负荷工作的超级计算机机房，场景中是一排雄伟的计算机机柜",
    "size":"2048x1080",
    "seed":42,
    "quality":"exact",
    "response_format":"b64_json"
  }' | jq -er '.data[0].b64_json' | base64 -d > t2i-2048.png
```

### 图像编辑

示例图片

```Bash
export ASSETS=/workspace/photo
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F 'model=/workspace/models/MiniMax-H3-Image' \
  -F "image=@$ASSETS/reference1.png;type=image/png" \
  -F "prompt=</workspace/photo/prompt.txt" \
  -F 'size=4096x4096' \
  -F 'seed=1234' -F 'generator_device=cpu' \
  -F 'quality=exact' \
  -F 'response_format=b64_json' -F 'output_format=png' \
  | jq -er '.data[0].b64_json' | base64 -d > edit-4096.png
```

自定义图片

```Bash
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F 'model=/workspace/models/MiniMax-H3-Image' \
  -F "image=@/workspace/photo/photo.jpg;type=image/jpeg" \
  -F "prompt=</workspace/photo/prompt.txt" \
  -F 'size=3840x2592' \
  -F 'seed=1234' -F 'generator_device=cpu' \
  -F 'quality=exact' \
  -F 'response_format=b64_json' -F 'output_format=png' \
  | jq -er '.data[0].b64_json' | base64 -d > edit-4096.png
```


