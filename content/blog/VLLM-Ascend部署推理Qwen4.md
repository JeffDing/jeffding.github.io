# VLLM-Ascend 部署推理 Qwen4

## 环境信息

### 硬件环境

- NPU：
  - 1 × Ascend910C
  - 2 × Ascend910B
  - 1 × Ascend950PR

### 软件版本号

| 组件 | 版本 |
| --- | --- |
| torch | 2.10.0+cpu |
| torch-npu | 2.10.0 |
| CANN | 9.3.0 |

## 模型信息：Qwen4-35B-A3B

- 模型地址：<https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B>

### 设置 TMP_DIR

```bash
mkdir -p /workspace/cache/tmp
mkdir -p /workspace/cache/pip

export TMPDIR=/workspace/cache/tmp
export PIP_CACHE_DIR=/workspace/cache/pip
```

### 安装 conda

```bash
unset PYTHONPATH

# 安装 miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh
bash Miniconda3-latest-Linux-aarch64.sh

# 加载 conda 配置
source ~/.bashrc
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2
```

### 下载模型

```bash
# 魔搭社区
pip install modelscope
modelscope download --model Qwen/Qwen4-35B-A3B --local_dir ./models/Qwen4-35B-A3B
```

### 安装 CANN

```bash
wget https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/20261216000323579/Ascend-cann-toolkit_9.3.0~weekly.20261216.01_linux-aarch64.run
bash ./Ascend-cann-toolkit_9.3.0~weekly.20261216.01_linux-aarch64.run --install

wget https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/20261216000323579/Ascend-cann-910b-ops_9.3.0~weekly.20261216.01_linux-aarch64.run
bash ./Ascend-cann-910b-ops_9.3.0~weekly.20261216.01_linux-aarch64.run --install

source /usr/local/Ascend/cann/set_env.sh

wget https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/20261216000323579/Ascend-cann-nnal_9.3.0~weekly.20261216.01_linux-aarch64.run
bash ./Ascend-cann-nnal_9.3.0~weekly.20261216.01_linux-aarch64.run --install

source /usr/local/Ascend/nnal/atb/set_env.sh
```

### 安装 Patch

```bash
dnf install patch
# 或
apt install patch
```

### 设置环境变量

```bash
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

### 安装 PyTorch

```bash
pip install torch==2.10 torchvision torchaudio==2.10 \
    --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.10.post7
```

### 安装 triton 与 triton-ascend

```bash
pip uninstall -y triton triton-ascend
pip install \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "triton-ascend===3.6.0.post2"

pip install --no-deps \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "flash-linear-attention-npu-a3==26.11.0"
```

> **说明**：`flash-linear-attention` 安装包文件名按硬件选择：
>
> - A2：`flash-linear-attention-npu-a2`
> - A3：`flash-linear-attention-npu-a3`
> - 950：`flash-linear-attention-npu-a5`

### 安装 OpenCV-Headless

```bash
pip uninstall opencv-python
pip install opencv-python-headless
```

## VLLM-Ascend

### 安装 VLLM-Ascend

```bash
# 非必须
export CMAKE_BUILD_PARALLEL_LEVEL=4
export MAX_JOBS=4

# 安装 vLLM
git clone https://github.com/vllm-project/vllm
cd vllm
git checkout 65ada0c40e18d1100deee9c3deb351326a309e82
VLLM_TARGET_DEVICE=empty pip install -v -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/
cd ..

# 安装 vLLM Ascend
git clone https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
git fetch origin 1557e5b953862b938509cefaa8bfd7b03fa17524
git checkout 1557e5b953862b938509cefaa8bfd7b03fa17524
pip install -v -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly
cd ..
```

### 安装 Numpy

```bash
pip install numpy==2.2.6
```

### 使用 VLLM-Ascend 部署模型

#### A2/A3

```bash
export PYTHONHASHSEED=0
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=768
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000

vllm serve /workspace/models/Qwen4-35B-A3B \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name Qwen4 \
    --trust-remote-code \
    --dtype bfloat16 \
    -tp 2 \
    --enable-expert-parallel \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448}}'
```

#### 950

```bash
export TORCH_COMPILE_DISABLE=1
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=768
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000

vllm serve /workspace/models/Qwen4-35B-A3B \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name Qwen4 \
    --trust-remote-code \
    --dtype bfloat16 \
    -tp 1 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 8192
```

## 对话测试

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen4",
        "messages": [{"role": "user", "content": "简单讲述一下华为昇腾950超节点"}]
    }'
```

### 资源运行情况

```text
+------------------------------------------------------------------------------------------------------------------+
| npu-smi 26.1.1                              Version: 26.1.1                                                      |
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)             Temp(C)                 Hugepages-Usage(page)   |
| Chip  Phy-ID              | Bus-Id        | AICore(%)            Memory-Usage(MB)        HBM-Usage(MB)           |
+===========================+===============+======================================================================+
| 6     Ascend910           | OK            | 313.6                56                      0    / 0                |
| 0     12                  | 0000:85:00.0  | 78                   0    / 0                59990/ 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 6     Ascend910           | OK            | -                    55                      0    / 0                |
| 1     13                  | 0000:87:00.0  | 78                   0    / 0                59661/ 65536            |
+===========================+===============+======================================================================+
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU     Chip              | Process id    | Process name       | Process memory(MB)    | Process id in container |
+===========================+===============+======================================================================+
| 6       0                 | 96806         | VLLMWorker_TP      | 56807                 | 96806                   |
| 6       0                 | 96638         | vllm               | 105                   | 96638                   |
| 6       1                 | 96807         | VLLMWorker_TP      | 56809                 | 96807                   |
+===========================+===============+======================================================================+
```

## 评测

### 安装 aisbench

```bash
git clone https://github.com/aisbench/benchmark.git
cd benchmark
pip install -e ./ --use-pep517
```

### 下载数据集

#### AIME2026

```bash
cd aisbench/datasets
modelscope download --dataset evalscope/aime26 --local_dir ./aime2026
```

### 修改配置文件

#### 修改 LLM 精度评测配置文件

修改 `vllm_api_general_chat.py` 文件：

```bash
vim benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_chat.py
```

文件内容：

```python title="vllm_api_general_chat.py"
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr='vllm-api-general-chat',
        path="/workspace/models/Qwen4-35B-A3B",
        model="Qwen4",
        request_rate=0,
        retry=2,
        host_ip="localhost",
        host_port=8000,
        max_out_len=8192,
        batch_size=16,
        trust_remote_code=False,
        generation_kwargs=dict(
            temperature=0.5,
            top_k=10,
            top_p=0.95,
            seed=None,
            repetition_penalty=1.03,
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
```

#### 修改性能评测配置文件

修改 `vllm_api_stream_chat.py` 文件内容：

```bash
vim benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py
```

文件内容：

```python title="vllm_api_stream_chat.py"
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="vllm-api-stream-chat",
        path="/workspace/models/Qwen4-35B-A3B",  # 启动服务化的权重路径
        model="Qwen4",  # 启动服务化时的模型名称
        stream=True,
        request_rate=0,
        retry=2,
        api_key="",
        host_ip="localhost",
        host_port=8000,  # 端口
        url="",
        max_out_len=512,
        batch_size=8,
        trust_remote_code=False,
        generation_kwargs=dict(
            temperature=0.01,
            ignore_eos=False,
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content),
    )
]
```

### 精度评测

```bash
ais_bench --models vllm_api_general_chat \
    --datasets aime2026_gen_0_shot_chat_prompt \
    --summarizer example
```

### 性能评测

```bash
ais_bench --models vllm_api_stream_chat \
    --datasets aime2026_gen_0_shot_chat_prompt \
    -m perf
```

### 测试结果

#### A2 测试结果

**精度测试结果**：

| dataset | version | metric | mode | vllm-api-general-chat |
| --- | --- | --- | --- | --- |
| aime2026 | 6f75bb | accuracy | gen | 66.67 |

**性能测试结果**：

```text
╒══════════════════════════╤═════════╤══════════════════╤═════════════════╤═══════════════════╤══════════════════╤══════════════════╤══════════════════╤═══════════════════╤═════╕
│ Performance Parameters   │ Stage   │ Average          │ Min             │ Max               │ Median           │ P75              │ P90              │ P99               │  N  │
╞══════════════════════════╪═════════╪══════════════════╪═════════════════╪═══════════════════╪══════════════════╪══════════════════╪══════════════════╪═══════════════════╪═════╡
│ E2EL                     │ total   │ 13325.7 ms       │ 13261.0 ms      │ 13441.6 ms        │ 13297.9 ms       │ 13332.8 ms       │ 13438.0 ms       │ 13440.7 ms        │ 30  │
├──────────────────────────┼─────────┼──────────────────┼─────────────────┼───────────────────┼──────────────────┼──────────────────┼──────────────────┼───────────────────┼─────┤
│ TTFT                     │ total   │ 767.7 ms         │ 286.6 ms        │ 915.6 ms          │ 869.4 ms         │ 885.0 ms         │ 912.3 ms         │ 915.4 ms          │ 30  │
├──────────────────────────┼─────────┼──────────────────┼─────────────────┼───────────────────┼──────────────────┼──────────────────┼──────────────────┼───────────────────┼─────┤
│ TPOT                     │ total   │ 24.6 ms          │ 24.3 ms         │ 25.7 ms           │ 24.4 ms          │ 24.7 ms          │ 25.4 ms          │ 25.6 ms           │ 30  │
├──────────────────────────┼─────────┼──────────────────┼─────────────────┼───────────────────┼──────────────────┼──────────────────┼──────────────────┼───────────────────┼─────┤
│ ITL                      │ total   │ 24.5 ms          │ 0.0 ms          │ 322.8 ms          │ 24.3 ms          │ 24.6 ms          │ 24.8 ms          │ 27.3 ms           │ 30  │
├──────────────────────────┼─────────┼──────────────────┼─────────────────┼───────────────────┼──────────────────┼──────────────────┼──────────────────┼───────────────────┼─────┤
│ InputTokens              │ total   │ 176.4333         │ 86.0            │ 414.0             │ 173.0            │ 206.0            │ 229.0            │ 382.68            │ 30  │
├──────────────────────────┼─────────┼──────────────────┼─────────────────┼───────────────────┼──────────────────┼──────────────────┼──────────────────┼───────────────────┼─────┤
│ OutputTokens             │ total   │ 512.0            │ 512.0           │ 512.0             │ 512.0            │ 512.0            │ 512.0            │ 512.0             │ 30  │
├──────────────────────────┼─────────┼──────────────────┼─────────────────┼───────────────────┼──────────────────┼──────────────────┼──────────────────┼───────────────────┼─────┤
│ OutputTokenThroughput    │ total   │ 38.4229 token/s  │ 38.0908 token/s │ 38.6095 token/s   │ 38.5022 token/s  │ 38.5631 token/s  │ 38.5669 token/s  │ 38.5979 token/s   │ 30  │
├──────────────────────────┼─────────┼──────────────────┼─────────────────┼───────────────────┼──────────────────┼──────────────────┼──────────────────┼───────────────────┼─────┤
│ PrefillTokenThroughput   │ total   │ 282.8263 token/s │ 97.7268 token/s │ 1319.0762 token/s │ 209.8109 token/s │ 255.7697 token/s │ 622.7659 token/s │ 1144.1676 token/s │ 30  │
╘══════════════════════════╧═════════╧══════════════════╧═════════════════╧═══════════════════╧══════════════════╧══════════════════╧══════════════════╧═══════════════════╧═════╛
╒═════════════════════════╤═════════╤══════════════════╕
│ Common Metric           │ Stage   │ Value            │
╞═════════════════════════╪═════════╪══════════════════╡
│ Benchmark Duration      │ total   │ 53360.9239 ms    │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Requests          │ total   │ 30               │
├─────────────────────────┼─────────┼──────────────────┤
│ Failed Requests         │ total   │ 0                │
├─────────────────────────┼─────────┼──────────────────┤
│ Success Requests        │ total   │ 30               │
├─────────────────────────┼─────────┼──────────────────┤
│ Concurrency             │ total   │ 7.4918           │
├─────────────────────────┼─────────┼──────────────────┤
│ Max Concurrency         │ total   │ 8                │
├─────────────────────────┼─────────┼──────────────────┤
│ Request Throughput      │ total   │ 0.5622 req/s     │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Input Tokens      │ total   │ 5293             │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Generated Tokens  │ total   │ 15360            │
├─────────────────────────┼─────────┼──────────────────┤
│ Input Token Throughput  │ total   │ 99.1924 token/s  │
├─────────────────────────┼─────────┼──────────────────┤
│ Output Token Throughput │ total   │ 287.8511 token/s │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Token Throughput  │ total   │ 387.0435 token/s │
╘═════════════════════════╧═════════╧══════════════════╛
```

#### A3 测试结果

**精度测试结果**：

| dataset | version | metric | mode | vllm-api-general-chat |
| --- | --- | --- | --- | --- |
| aime2026 | 6f75bb | accuracy | gen | 53.33 |

**性能测试结果**：

```text
╒══════════════════════════╤═════════╤══════════════════╤══════════════════╤══════════════════╤═════════════════╤══════════════════╤═════════════════╤═══════════════════╤═════╕
│ Performance Parameters   │ Stage   │ Average          │ Min              │ Max              │ Median          │ P75              │ P90             │ P99               │  N  │
╞══════════════════════════╪═════════╪══════════════════╪══════════════════╪══════════════════╪═════════════════╪══════════════════╪═════════════════╪═══════════════════╪═════╡
│ E2EL                     │ total   │ 13194.8 ms       │ 12806.8 ms       │ 13328.7 ms       │ 13288.3 ms      │ 13295.3 ms       │ 13314.4 ms      │ 13327.5 ms        │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼─────────────────┼──────────────────┼─────────────────┼───────────────────┼─────┤
│ TTFT                     │ total   │ 399.9 ms         │ 200.5 ms         │ 441.0 ms         │ 426.1 ms        │ 434.2 ms         │ 436.5 ms        │ 440.1 ms          │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼─────────────────┼──────────────────┼─────────────────┼───────────────────┼─────┤
│ TPOT                     │ total   │ 25.0 ms          │ 24.2 ms          │ 25.6 ms          │ 25.2 ms         │ 25.2 ms          │ 25.2 ms         │ 25.6 ms           │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼─────────────────┼──────────────────┼─────────────────┼───────────────────┼─────┤
│ ITL                      │ total   │ 24.9 ms          │ 0.0 ms           │ 218.0 ms         │ 25.1 ms         │ 25.3 ms          │ 25.5 ms         │ 25.9 ms           │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼─────────────────┼──────────────────┼─────────────────┼───────────────────┼─────┤
│ InputTokens              │ total   │ 176.4333         │ 86.0             │ 414.0            │ 173.0           │ 206.0            │ 229.0           │ 382.68            │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼─────────────────┼──────────────────┼─────────────────┼───────────────────┼─────┤
│ OutputTokens             │ total   │ 512.0            │ 512.0            │ 512.0            │ 512.0           │ 512.0            │ 512.0           │ 512.0             │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼─────────────────┼──────────────────┼─────────────────┼───────────────────┼─────┤
│ OutputTokenThroughput    │ total   │ 38.8117 token/s  │ 38.4132 token/s  │ 39.9786 token/s  │ 38.5301 token/s │ 38.5839 token/s  │ 39.9765 token/s │ 39.9782 token/s   │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼─────────────────┼──────────────────┼─────────────────┼───────────────────┼─────┤
│ PrefillTokenThroughput   │ total   │ 483.5614 token/s │ 199.9223 token/s │ 1672.564 token/s │ 396.333 token/s │ 529.5446 token/s │ 867.15 token/s  │ 1477.6941 token/s │ 30  │
╘══════════════════════════╧═════════╧══════════════════╧══════════════════╧══════════════════╧═════════════════╧══════════════════╧═════════════════╧═══════════════════╧═════╛
╒═════════════════════════╤═════════╤══════════════════╕
│ Common Metric           │ Stage   │ Value            │
╞═════════════════════════╪═════════╪══════════════════╡
│ Benchmark Duration      │ total   │ 52712.001 ms     │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Requests          │ total   │ 30               │
├─────────────────────────┼─────────┼──────────────────┤
│ Failed Requests         │ total   │ 0                │
├─────────────────────────┼─────────┼──────────────────┤
│ Success Requests        │ total   │ 30               │
├─────────────────────────┼─────────┼──────────────────┤
│ Concurrency             │ total   │ 7.5096           │
├─────────────────────────┼─────────┼──────────────────┤
│ Max Concurrency         │ total   │ 8                │
├─────────────────────────┼─────────┼──────────────────┤
│ Request Throughput      │ total   │ 0.5691 req/s     │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Input Tokens      │ total   │ 5293             │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Generated Tokens  │ total   │ 15360            │
├─────────────────────────┼─────────┼──────────────────┤
│ Input Token Throughput  │ total   │ 100.4136 token/s │
├─────────────────────────┼─────────┼──────────────────┤
│ Output Token Throughput │ total   │ 291.3947 token/s │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Token Throughput  │ total   │ 391.8083 token/s │
╘═════════════════════════╧═════════╧══════════════════╛
```

#### A5 测试结果

**精度测试结果**：

| dataset | version | metric | mode | vllm-api-general-chat |
| --- | --- | --- | --- | --- |
| aime2026 | 6f75bb | accuracy | gen | 73.33 |

**性能测试结果**：

```text
╒══════════════════════════╤═════════╤══════════════════╤══════════════════╤══════════════════╤══════════════════╤══════════════════╤══════════════════╤══════════════════╤═════╕
│ Performance Parameters   │ Stage   │ Average          │ Min              │ Max              │ Median           │ P75              │ P90              │ P99              │  N  │
╞══════════════════════════╪═════════╪══════════════════╪══════════════════╪══════════════════╪══════════════════╪══════════════════╪══════════════════╪══════════════════╪═════╡
│ E2EL                     │ total   │ 8708.8 ms        │ 8487.5 ms        │ 8807.3 ms        │ 8764.7 ms        │ 8799.6 ms        │ 8807.0 ms        │ 8807.3 ms        │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ TTFT                     │ total   │ 573.2 ms         │ 388.9 ms         │ 722.9 ms         │ 694.1 ms         │ 714.6 ms         │ 721.9 ms         │ 722.8 ms         │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ TPOT                     │ total   │ 15.9 ms          │ 15.8 ms          │ 16.4 ms          │ 15.8 ms          │ 15.9 ms          │ 16.3 ms          │ 16.4 ms          │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ ITL                      │ total   │ 15.9 ms          │ 0.0 ms           │ 44.7 ms          │ 15.9 ms          │ 16.2 ms          │ 16.5 ms          │ 16.9 ms          │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ InputTokens              │ total   │ 176.4333         │ 86.0             │ 414.0            │ 173.0            │ 206.0            │ 229.0            │ 382.68           │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ OutputTokens             │ total   │ 512.0            │ 512.0            │ 512.0            │ 512.0            │ 512.0            │ 512.0            │ 512.0            │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ OutputTokenThroughput    │ total   │ 58.8035 token/s  │ 58.1334 token/s  │ 60.3243 token/s  │ 58.4159 token/s  │ 59.6862 token/s  │ 60.2184 token/s  │ 60.3136 token/s  │ 30  │
├──────────────────────────┼─────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼──────────────────┼─────┤
│ PrefillTokenThroughput   │ total   │ 324.5912 token/s │ 127.5189 token/s │ 596.6224 token/s │ 293.6506 token/s │ 427.8737 token/s │ 501.6108 token/s │ 580.3502 token/s │ 30  │
╘══════════════════════════╧═════════╧══════════════════╧══════════════════╧══════════════════╧══════════════════╧══════════════════╧══════════════════╧══════════════════╧═════╛
╒═════════════════════════╤═════════╤══════════════════╕
│ Common Metric           │ Stage   │ Value            │
╞═════════════════════════╪═════════╪══════════════════╡
│ Benchmark Duration      │ total   │ 34874.5911 ms    │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Requests          │ total   │ 30               │
├─────────────────────────┼─────────┼──────────────────┤
│ Failed Requests         │ total   │ 0                │
├─────────────────────────┼─────────┼──────────────────┤
│ Success Requests        │ total   │ 30               │
├─────────────────────────┼─────────┼──────────────────┤
│ Concurrency             │ total   │ 7.4915           │
├─────────────────────────┼─────────┼──────────────────┤
│ Max Concurrency         │ total   │ 8                │
├─────────────────────────┼─────────┼──────────────────┤
│ Request Throughput      │ total   │ 0.8602 req/s     │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Input Tokens      │ total   │ 5293             │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Generated Tokens  │ total   │ 15360            │
├─────────────────────────┼─────────┼──────────────────┤
│ Input Token Throughput  │ total   │ 151.7724 token/s │
├─────────────────────────┼─────────┼──────────────────┤
│ Output Token Throughput │ total   │ 440.4353 token/s │
├─────────────────────────┼─────────┼──────────────────┤
│ Total Token Throughput  │ total   │ 592.2077 token/s │
╘═════════════════════════╧═════════╧══════════════════╛
```
