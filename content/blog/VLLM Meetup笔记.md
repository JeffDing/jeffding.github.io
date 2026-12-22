# VLLM 部署

## 环境信息

### 硬件环境

NPU：4×Ascend 910B

### 软件版本号

| 组件 | 版本 |
|------|------|
| torch | 2.10.0+cpu |
| torch-npu | 2.10.0 |
| CANN | 9.3.0 |

## 环境配置

### 安装Conda
```bash
unset PYTHONPATH
# 安装miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh
bash Miniconda3-latest-Linux-aarch64.sh

#加载conda配置
source ~/.bashrc

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

conda create -n model_lab python=3.12 -y
conda activate model_lab
```

### 安装 CANN

```bash
# Ascend-cann为驱动、Toolkit合一包
wget https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/CANN/CANN%209.3.0-beta.2/Ascend-cann_9.3.0-beta.2_linux-aarch64.run
bash ./Ascend-cann_9.3.0-beta.2_linux-aarch64.run --install

wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.3.T3/Ascend-cann-910b-ops_9.3.0-beta.2_linux-aarch64.run
bash ./Ascend-cann-910b-ops_9.3.0-beta.2_linux-aarch64.run --install

# 配置Toolkit环境变量（如下命令以root用户为例，请以实际安装路径为准）
source /usr/local/Ascend/cann/set_env.sh

wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.3.T3/Ascend-cann-nnal_9.3.0-beta.2_linux-aarch64.run
bash ./Ascend-cann-nnal_9.3.0-beta.2_linux-aarch64.run --install

# 配置NNAL包ATB加速库环境变量（如下命令以root用户为例，请以实际安装路径为准）
source /usr/local/Ascend/nnal/atb/set_env.sh
```

### 设置环境变量

```bash
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

### 安装 PyTorch

```bash
pip install torch==2.10 torchvision torchaudio==2.10 --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.10.0post7
```

### 安装 triton / triton-ascend

```bash
pip uninstall -y triton triton-ascend
pip install \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "triton-ascend==3.6.0.post3"
pip install --no-deps \
    --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
    "flash-linear-attention-npu-a2==26.11.0"
```

### 安装 OpenCV-Headless

```bash
pip uninstall opencv-python
pip install opencv-python-headless
```

### 安装 VLLM-Ascend

```bash
mkdir vllm-workspace
cd vllm-workspace

# Install vLLM.
git clone https://github.com/vllm-project/vllm -b v0.34.0 --depth 1
cd vllm
VLLM_TARGET_DEVICE=empty pip install -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/
cd ..

# Install vLLM Ascend.
git clone https://github.com/vllm-project/vllm-ascend.git --depth 1 -b v0.34.0rc1
cd vllm-ascend
pip install -e . \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly
cd ..
```

---

## 任务1：模型信息-Qwen3.8-27B-w8a8

### 模型下载

```bash
pip install modelscope
modelscope download --model Eco-Tech/Qwen3.8-27B-w8a8 --local_dir /model/Qwen3.8-27B-w8a8
```

### 使用 VLLM-Ascend 部署模型

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=512
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_MODELSCOPE=True
vllm serve /model/Qwen3.8-27B-w8a8 \
  --host 127.0.0.1 \
  --port 8000 \
  --data-parallel-size 1 \
  --served-model-name qwen3.8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --mm-processor-cache-gb 0 \
  --mm-processor-cache-type shm \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true}' \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.9 \
  --tensor-parallel-size 2 \
  --reasoning-parser qwen3 \
  --mm-encoder-tp-mode data
```

### 对话测试

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen3.8",
        "messages": [{"role": "user", "content": "简单讲述介绍一下GCC全球计算联盟"}],
        "max_tokens": 512
    }'
```

---

## 任务2：vLLM-Ascend PCP Virtual Batch 与 Head-Tail 对称切分机制

### 安装aisbench
```bash
git clone https://github.com/aisbench/benchmark.git
cd benchmark
pip install -e ./ --use-pep517
```

### 实验操作方法
**注：均进入到 `vllm-ascend-pcp-a2-lab` 代码仓中执行命令**

### K31-L47-E32-dummy

#### 来源代码仓

https://github.com/pisceskkk/vllm-ascend-pcp-a2-lab.git

克隆代码仓
```bash
git clone https://github.com/pisceskkk/vllm-ascend-pcp-a2-lab.git
```

#### 实验一：PCP Batch 性能调优（`experiments/exp1-pcp-batch-tuning/`）

- **实验目标**：固定 `PCP=4`、`EP=4` 及模型/显存基础参数，依次测试 `--max-num-batched-tokens` 为 `1024`（1k）、`4096`（4k）、`8192`（8k）三个档位。
- **观察重点**：记录各档位启动日志中的单卡模型权重（`Model loading`）、峰值激活（`peak activation`）、可用 KV Cache 容量（`Available KV cache`），以及压测得到的 `Input Token Throughput` 与 `Avg TTFT`，结合实测数据寻找 A2 四卡上 PCP 的最优 Batch 预算。

##### serve-pcp4-1k

部署脚本

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
VLLM_SSM_CONV_STATE_LAYOUT=SD \
HCCL_OP_EXPANSION_MODE=AIV \
HCCL_BUFFSIZE=128 \
OMP_NUM_THREADS=1 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
vllm serve ./K31-L47-E32-dummy \
  --host 127.0.0.1 \
  --port 19341 \
  --served-model-name kimi-k31-l47-e32 \
  --prefill-context-parallel-size 4 \
  --enable-expert-parallel \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 32 \
  --max-model-len 131200 \
  --load-format dummy \
  --quantization ascend \
  --trust-remote-code \
  --tokenizer-mode kimi_k3 \
  --language-model-only \
  --gpu-memory-utilization 0.85 \
  --block-size 768 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enforce-eager \
  --additional-config '{"enable_cpu_binding":false}'
```

评测结果

| Performance Parameters | Stage | Average | Min | Max | Median | P75 | P90 | P99 | N |
|---|---|---|---|---|---|---|---|---|---|
| E2EL | total | 38913.7 ms | 15481.8 ms | 62337.5 ms | 38917.8 ms | 50625.1 ms | 57652.6 ms | 61869.0 ms | 4 |
| TTFT | total | 38913.5 ms | 15481.3 ms | 62337.3 ms | 38917.6 ms | 50624.9 ms | 57652.3 ms | 61868.8 ms | 4 |
| ITL | total | 0.3 ms | 0.2 ms | 0.5 ms | 0.2 ms | 0.3 ms | 0.4 ms | 0.5 ms | 4 |
| InputTokens | total | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 4 |
| OutputTokens | total | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 4 |
| OutputTokenThroughput | total | 0.0335 token/s | 0.016 token/s | 0.0646 token/s | 0.0268 token/s | 0.0403 token/s | 0.0549 token/s | 0.0636 token/s | 4 |

| Common Metric | Stage | Value |
|---|---|---|
| Benchmark Duration | total | 62389.0677 ms |
| Total Requests | total | 4 |
| Failed Requests | total | 0 |
| Success Requests | total | 4 |
| Concurrency | total | 2.4949 |
| Max Concurrency | total | 4 |
| Request Throughput | total | 0.0641 req/s |
| Total Input Tokens | total | 131072 |
| Prefill Token Throughput | total | 842.0735 token/s |
| Total Generated Tokens | total | 4 |
| Input Token Throughput | total | 2100.8809 token/s |
| Output Token Throughput | total | 0.0641 token/s |
| Total Token Throughput | total | 2100.945 token/s |

##### serve-pcp4-4k

部署脚本

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
VLLM_SSM_CONV_STATE_LAYOUT=SD \
HCCL_OP_EXPANSION_MODE=AIV \
HCCL_BUFFSIZE=128 \
OMP_NUM_THREADS=1 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
vllm serve ./K31-L47-E32-dummy \
  --host 127.0.0.1 \
  --port 19341 \
  --served-model-name kimi-k31-l47-e32 \
  --prefill-context-parallel-size 4 \
  --enable-expert-parallel \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 32 \
  --max-model-len 131200 \
  --load-format dummy \
  --quantization ascend \
  --trust-remote-code \
  --tokenizer-mode kimi_k3 \
  --language-model-only \
  --gpu-memory-utilization 0.85 \
  --block-size 768 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enforce-eager \
  --additional-config '{"enable_cpu_binding":false}'
```

评测结果

| Performance Parameters | Stage | Average | Min | Max | Median | P75 | P90 | P99 | N |
|---|---|---|---|---|---|---|---|---|---|
| E2EL | total | 32810.3 ms | 13223.9 ms | 52400.7 ms | 32808.3 ms | 42603.5 ms | 48481.8 ms | 52008.8 ms | 4 |
| TTFT | total | 32810.1 ms | 13223.5 ms | 52400.6 ms | 32808.2 ms | 42603.4 ms | 48481.7 ms | 52008.7 ms | 4 |
| ITL | total | 0.2 ms | 0.1 ms | 0.3 ms | 0.1 ms | 0.2 ms | 0.3 ms | 0.3 ms | 4 |
| InputTokens | total | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 4 |
| OutputTokens | total | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 4 |
| OutputTokenThroughput | total | 0.0395 token/s | 0.0191 token/s | 0.0756 token/s | 0.0317 token/s | 0.0474 token/s | 0.0644 token/s | 0.0745 token/s | 4 |

| Common Metric | Stage | Value |
|---|---|---|
| Benchmark Duration | total | 52452.0152 ms |
| Total Requests | total | 4 |
| Failed Requests | total | 0 |
| Success Requests | total | 4 |
| Concurrency | total | 2.5021 |
| Max Concurrency | total | 4 |
| Request Throughput | total | 0.0763 req/s |
| Total Input Tokens | total | 131072 |
| Prefill Token Throughput | total | 998.716 token/s |
| Total Generated Tokens | total | 4 |
| Input Token Throughput | total | 2498.8935 token/s |
| Output Token Throughput | total | 0.0763 token/s |
| Total Token Throughput | total | 2498.9698 token/s |

##### serve-pcp4-8k

部署脚本

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
VLLM_SSM_CONV_STATE_LAYOUT=SD \
HCCL_OP_EXPANSION_MODE=AIV \
HCCL_BUFFSIZE=128 \
OMP_NUM_THREADS=1 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
vllm serve ./K31-L47-E32-dummy \
  --host 127.0.0.1 \
  --port 19341 \
  --served-model-name kimi-k31-l47-e32 \
  --prefill-context-parallel-size 4 \
  --enable-expert-parallel \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 32 \
  --max-model-len 131200 \
  --load-format dummy \
  --quantization ascend \
  --trust-remote-code \
  --tokenizer-mode kimi_k3 \
  --language-model-only \
  --gpu-memory-utilization 0.85 \
  --block-size 768 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enforce-eager \
  --additional-config '{"enable_cpu_binding":false}'
```

评测结果

| Performance Parameters | Stage | Average | Min | Max | Median | P75 | P90 | P99 | N |
|---|---|---|---|---|---|---|---|---|---|
| E2EL | total | 44409.3 ms | 19461.4 ms | 66029.5 ms | 46073.2 ms | 56953.4 ms | 62399.0 ms | 65666.4 ms | 4 |
| TTFT | total | 44409.2 ms | 19461.1 ms | 66029.3 ms | 46073.1 ms | 56953.3 ms | 62398.9 ms | 65666.3 ms | 4 |
| ITL | total | 0.2 ms | 0.1 ms | 0.3 ms | 0.1 ms | 0.2 ms | 0.2 ms | 0.3 ms | 4 |
| InputTokens | total | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 4 |
| OutputTokens | total | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 4 |
| OutputTokenThroughput | total | 0.0278 token/s | 0.0151 token/s | 0.0514 token/s | 0.0224 token/s | 0.0325 token/s | 0.0438 token/s | 0.0506 token/s | 4 |

| Common Metric | Stage | Value |
|---|---|---|
| Benchmark Duration | total | 66079.8389 ms |
| Total Requests | total | 4 |
| Failed Requests | total | 0 |
| Success Requests | total | 4 |
| Concurrency | total | 2.6882 |
| Max Concurrency | total | 4 |
| Request Throughput | total | 0.0605 req/s |
| Total Input Tokens | total | 131072 |
| Prefill Token Throughput | total | 737.8657 token/s |
| Total Generated Tokens | total | 4 |
| Input Token Throughput | total | 1983.5399 token/s |
| Output Token Throughput | total | 0.0605 token/s |
| Total Token Throughput | total | 1983.6005 token/s |

##### 测试脚本

```bash
# 1. 1K×4 并发预热（每个新服务执行一次）
PYTHONPATH=./common:./aisbench-client TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python3 -m ais_bench.benchmark.cli.main common/configs/warmup_1k.py \
  -m perf --num-prompts 4 --num-warmups 0 -w results/exp1-pcp-batch-tuning/warmup
# 2. 32K×4 并发压测
PYTHONPATH=./common:./aisbench-client TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python3 -m ais_bench.benchmark.cli.main common/configs/prefill_32k.py \
  -m perf --num-prompts 4 --num-warmups 0 -w results/exp1-pcp-batch-tuning/32k
```

#### 实验二：同配置 PCP 与 TP 对比（`experiments/exp2-pcp-vs-tp/`）

- **实验目标**：在完全相同的 `--max-num-batched-tokens 4096` 与基础推理参数下，仅切换并行维度（`--prefill-context-parallel-size 4` vs `--tensor-parallel-size 4`），对比 **`PCP4 + EP4`** 与 **`TP4 + EP4`** 的表现。
- **观察重点**：对比两种策略在单卡模型权重占用、可用 KV Cache 并发倍率以及 32K 长序列 Prefill 吞吐与首 Token 延时（TTFT）上的差异与适用场景。

##### pcp-4

部署脚本

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
VLLM_SSM_CONV_STATE_LAYOUT=SD \
HCCL_OP_EXPANSION_MODE=AIV \
HCCL_BUFFSIZE=128 \
OMP_NUM_THREADS=1 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
vllm serve ./K31-L47-E32-dummy \
  --host 127.0.0.1 \
  --port 19341 \
  --served-model-name kimi-k31-l47-e32 \
  --prefill-context-parallel-size 4 \
  --enable-expert-parallel \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 32 \
  --max-model-len 131200 \
  --load-format dummy \
  --quantization ascend \
  --trust-remote-code \
  --tokenizer-mode kimi_k3 \
  --language-model-only \
  --gpu-memory-utilization 0.85 \
  --block-size 768 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enforce-eager \
  --additional-config '{"enable_cpu_binding":false}'
```

评测结果

| Performance Parameters | Stage | Average | Min | Max | Median | P75 | P90 | P99 | N |
|---|---|---|---|---|---|---|---|---|---|
| E2EL | total | 2175.3 ms | 1164.2 ms | 2516.8 ms | 2510.2 ms | 2513.7 ms | 2515.6 ms | 2516.7 ms | 4 |
| TTFT | total | 2175.2 ms | 1164.0 ms | 2516.7 ms | 2510.1 ms | 2513.6 ms | 2515.5 ms | 2516.6 ms | 4 |
| ITL | total | 0.1 ms | 0.0 ms | 0.1 ms | 0.1 ms | 0.1 ms | 0.1 ms | 0.1 ms | 4 |
| InputTokens | total | 1024.0 | 1024.0 | 1024.0 | 1024.0 | 1024.0 | 1024.0 | 1024.0 | 4 |
| OutputTokens | total | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 4 |
| OutputTokenThroughput | total | 0.5133 token/s | 0.3973 token/s | 0.859 token/s | 0.3984 token/s | 0.5138 token/s | 0.7209 token/s | 0.8452 token/s | 4 |

| Common Metric | Stage | Value |
|---|---|---|
| Benchmark Duration | total | 2522.6189 ms |
| Total Requests | total | 4 |
| Failed Requests | total | 0 |
| Success Requests | total | 4 |
| Concurrency | total | 3.4493 |
| Max Concurrency | total | 4 |
| Request Throughput | total | 1.5857 req/s |
| Total Input Tokens | total | 4096 |
| Prefill Token Throughput | total | 470.752 token/s |
| Total Generated Tokens | total | 4 |
| Input Token Throughput | total | 1623.7094 token/s |
| Output Token Throughput | total | 1.5857 token/s |
| Total Token Throughput | total | 1625.2951 token/s |

##### TP=4

部署脚本

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
VLLM_SSM_CONV_STATE_LAYOUT=SD \
HCCL_OP_EXPANSION_MODE=AIV \
HCCL_BUFFSIZE=128 \
OMP_NUM_THREADS=1 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
vllm serve ./K31-L47-E32-dummy \
  --host 127.0.0.1 \
  --port 19341 \
  --served-model-name kimi-k31-l47-e32 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 32 \
  --max-model-len 131200 \
  --load-format dummy \
  --quantization ascend \
  --trust-remote-code \
  --tokenizer-mode kimi_k3 \
  --language-model-only \
  --gpu-memory-utilization 0.85 \
  --block-size 768 \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --enforce-eager \
  --additional-config '{"enable_cpu_binding":false}'
```

评测结果

| Performance Parameters | Stage | Average | Min | Max | Median | P75 | P90 | P99 | N |
|---|---|---|---|---|---|---|---|---|---|
| E2EL | total | 36175.5 ms | 14568.6 ms | 57783.4 ms | 36175.0 ms | 46978.9 ms | 53461.6 ms | 57351.2 ms | 4 |
| TTFT | total | 36175.4 ms | 14568.5 ms | 57783.3 ms | 36174.9 ms | 46978.7 ms | 53461.4 ms | 57351.1 ms | 4 |
| ITL | total | 0.1 ms | 0.1 ms | 0.1 ms | 0.1 ms | 0.1 ms | 0.1 ms | 0.1 ms | 4 |
| InputTokens | total | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 32768.0 | 4 |
| OutputTokens | total | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 4 |
| OutputTokenThroughput | total | 0.0359 token/s | 0.0173 token/s | 0.0686 token/s | 0.0288 token/s | 0.043 token/s | 0.0584 token/s | 0.0676 token/s | 4 |

| Common Metric | Stage | Value |
|---|---|---|
| Benchmark Duration | total | 57834.5644 ms |
| Total Requests | total | 4 |
| Failed Requests | total | 0 |
| Success Requests | total | 4 |
| Concurrency | total | 2.502 |
| Max Concurrency | total | 4 |
| Request Throughput | total | 0.0692 req/s |
| Total Input Tokens | total | 131072 |
| Prefill Token Throughput | total | 905.8095 token/s |
| Total Generated Tokens | total | 4 |
| Input Token Throughput | total | 2266.3264 token/s |
| Output Token Throughput | total | 0.0692 token/s |
| Total Token Throughput | total | 2266.3956 token/s |

##### 测试脚本

```bash
# 1. 1K×4 并发预热（每个新服务执行一次）
PYTHONPATH=./common:./aisbench-client TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python3 -m ais_bench.benchmark.cli.main common/configs/warmup_1k.py \
  -m perf --num-prompts 4 --num-warmups 0 -w results/exp2-pcp-vs-tp/warmup
# 2. 32K×4 并发压测
PYTHONPATH=./common:./aisbench-client TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python3 -m ais_bench.benchmark.cli.main common/configs/prefill_32k.py \
  -m perf --num-prompts 4 --num-warmups 0 -w results/exp2-pcp-vs-tp/32k
```
