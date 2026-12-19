# 环境信息

Python：3.12

CANN版本：CANN 9.2.1

Torch：2.10.0+cpu

TorchNPU：2.10.0.post6

SGLang：0.5.23+npu

sgl\_kernel\_npu：2026.9.0

# 环境配置

## 安装CANN

```Bash
# Ascend-cann为驱动、Toolkit合一包

wget https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann\\\_9.2.1\\\_linux-aarch64.run

bash ./Ascend-cann\\\_9.2.1\\\_linux-aarch64.run --install



wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-910b-ops\\\_9.2.1\\\_linux-aarch64.run

bash ./Ascend-cann-910b-ops\\\_9.2.1\\\_linux-aarch64.run --install



\\# 配置Toolkit环境变量（如下命令以root用户为例，请以实际安装路径为准）

source /usr/local/Ascend/cann/set\\\_env.sh



wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-nnal\\\_9.2.1\\\_linux-aarch64.run

bash ./Ascend-cann-nnal\\\_9.2.1\\\_linux-aarch64.run --install



\\# 配置NNAL包ATB加速库环境变量（如下命令以root用户为例，请以实际安装路径为准）

source /usr/local/Ascend/nnal/atb/set\\\_env.sh

```

## 安装Pytorch

```Plain Text
pip install torch==2.10 torchvision torchaudio==2.10 --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.10.post7
```

## 安装Triton-Ascend

```Plain Text
pip install triton-ascend==3.2.2 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

## 安装MemFabric

```Bash
pip install memfabric-hybrid==1.2.1

mfcli kernel install --soc-version A2

pip install memfabric-zbal==1.3.1

pip install memcache\\\_hybrid==1.2.1

```

## 安装SGL-Kernel

```Bash
git clone https://github.com/sgl-project/sgl-kernel-npu -b 2026.9.0.post9 --depth 1

cd sgl-kernel-npu

\\# 安装SGL-Kernel

bash build.sh -a kernels

pip install output/sgl\\\_kernel\\\_npu-\\\*

cd ..

```

## 从源码安装 SGLang

```Plain Text
git clone https://github.com/sgl-project/sglang.git -b v0.5.23 --depth 1

cd sglang

mv python/pyproject\\\_npu.toml python/pyproject.toml

pip install -e python\\\[all\\\_npu]

cd ..

```

# Qwen3.8-27B

## 模型下载

```Bash
pip install modelscope

modelscope download --model Qwen/Qwen3.8-27B --local\\\_dir ./models/Qwen3.8-27B

```

## 部署模型

### 部署命令

```Bash
source /usr/local/Ascend/ascend-toolkit/set\\\_env.sh

source /usr/local/Ascend/nnal/atb/set\\\_env.sh



export ASCEND\\\_USE\\\_FIA=1

export STREAMS\\\_PER\\\_DEVICE=32

export HCCL\\\_BUFFSIZE=500

export HCCL\\\_OP\\\_EXPANSION\\\_MODE=AIV

export HCCL\\\_SOCKET\\\_IFNAME=lo

export GLOO\\\_SOCKET\\\_IFNAME=lo

export SGLANG\\\_ENABLE\\\_SPEC\\\_V2=1

export SGLANG\\\_ENABLE\\\_OVERLAP\\\_PLAN\\\_STREAM=1



MODEL\\\_PATH=/tmp/models/Qwen3.8-27B



NO\\\_PROXY="127.0.0.1,localhost" no\\\_proxy="127.0.0.1,localhost"



sglang serve \\\\

\&#x20;   --model-path ${MODEL\\\_PATH} \\\\

\&#x20;   --served-model-name qwen3\\\_8 \\\\

\&#x20;   --attention-backend ascend --device npu \\\\

\&#x20;   --chunked-prefill-size -1 --max-prefill-tokens 16384 \\\\

\&#x20;   --trust-remote-code \\\\

\&#x20;   --host 127.0.0.1 --port 6688 \\\\

\&#x20;   --mem-fraction-static 0.85 \\\\

\&#x20;   --max-running-requests 64 \\\\

\&#x20;   --dtype bfloat16 --mamba-ssm-dtype bfloat16 \\\\

\&#x20;   --enable-multimodal --mm-attention-backend ascend\\\_attn \\\\

\&#x20;   --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \\\\

\&#x20;   --attn-dp-size 1 --enable-dp-lm-head \\\\

\&#x20;   --cuda-graph-bs-decode 8 12 16 20 24 32 \\\\

\&#x20;   --tp 2

```

部署完成的信息

```
\\\[2026-12-19 06:39:10] Skipping automatic detection for serve backend 'diffusion': Failed to import diffusers.pipelines.pipeline\\\_utils because of the following error (look up to see its traceback):

Failed to import diffusers.models.autoencoders.autoencoder\\\_kl because of the following error (look up to see its traceback):

Failed to import diffusers.loaders.peft because of the following error (look up to see its traceback):

cannot import name 'HybridCache' from 'transformers' (/usr/local/python3.12.13/lib/python3.12/site-packages/transformers/\\\_\\\_init\\\_\\\_.py)

\\\[2026-12-19 06:39:15] server\\\_args={'model\\\_path': '/tmp/models/Qwen3.8-27B', 'tokenizer\\\_path': '/tmp/models/Qwen3.8-27B', 'tokenizer\\\_mode': 'auto', 'tokenizer\\\_backend': 'huggingface', 'tokenizer\\\_worker\\\_num': 1, 'detokenizer\\\_worker\\\_num': 1, 'skip\\\_tokenizer\\\_init': False, 'load\\\_format': 'auto', 'model\\\_loader\\\_extra\\\_config': '{}', 'trust\\\_remote\\\_code': True, 'context\\\_length': None, 'is\\\_embedding': False, 'enable\\\_multimodal': True, 'revision': None, 'model\\\_impl': 'auto', 'model\\\_config\\\_parser': 'auto', 'json\\\_model\\\_override\\\_args': '{}', 'dtype': 'bfloat16', 'quantization': None, 'quantization\\\_param\\\_path': None, 'kv\\\_cache\\\_dtype': 'auto', 'enable\\\_fp32\\\_lm\\\_head': False, 'modelopt\\\_quant': None, 'modelopt\\\_checkpoint\\\_restore\\\_path': None, 'modelopt\\\_checkpoint\\\_save\\\_path': None, 'modelopt\\\_export\\\_path': None, 'quantize\\\_and\\\_serve': False, 'rl\\\_quant\\\_profile': None, 'enable\\\_tf32\\\_matmul': False, 'mem\\\_fraction\\\_static': 0.85, 'max\\\_running\\\_requests': 64, 'max\\\_queued\\\_requests': None, 'max\\\_total\\\_tokens': None, 'chunked\\\_prefill\\\_size': -1, 'prefill\\\_decode\\\_interval': 0, 'enable\\\_dynamic\\\_chunking': False, 'max\\\_prefill\\\_tokens': 16384, 'prefill\\\_max\\\_requests': None, 'schedule\\\_policy': 'fcfs', 'enable\\\_priority\\\_scheduling': False, 'disable\\\_priority\\\_preemption': False, 'default\\\_priority\\\_value': None, 'abort\\\_on\\\_priority\\\_when\\\_disabled': False, 'schedule\\\_low\\\_priority\\\_values\\\_first': False, 'priority\\\_scheduling\\\_preemption\\\_threshold': 10, 'retraction\\\_policy': 'length', 'schedule\\\_conservativeness': 1.0, 'page\\\_size': 128, 'c128\\\_page\\\_size': 16, 'swa\\\_full\\\_tokens\\\_ratio': 0.8, 'disable\\\_hybrid\\\_swa\\\_memory': False, 'radix\\\_eviction\\\_policy': 'lru', 'radix\\\_eviction\\\_policy\\\_config': None, 'prefill\\\_only\\\_disable\\\_kv\\\_cache': False, 'disable\\\_radix\\\_cache': False, 'enable\\\_page\\\_major\\\_kv\\\_layout': False, 'enable\\\_unified\\\_memory': False, 'disable\\\_chunked\\\_prefix\\\_cache': False, 'disable\\\_overlap\\\_schedule': False, 'num\\\_continuous\\\_decode\\\_steps': 1, 'scheduler\\\_recv\\\_interval': 1, 'enable\\\_mixed\\\_chunk': False, 'nccl\\\_port': None, 'dist\\\_timeout': None, 'dist\\\_init\\\_addr': None, 'gated\\\_launch\\\_port': None, 'nnodes': 1, 'node\\\_rank': 0, 'tp\\\_size': 2, 'dcp\\\_size': 1, 'pp\\\_size': 1, 'pp\\\_max\\\_micro\\\_batch\\\_size': None, 'pp\\\_async\\\_batch\\\_depth': 0, 'dp\\\_size': 1, 'attn\\\_dp\\\_size': 1, 'load\\\_balance\\\_method': 'round\\\_robin', 'attn\\\_cp\\\_size': 1, 'moe\\\_dp\\\_size': 1, 'dwdp\\\_size': 1, 'dcp\\\_comm\\\_backend': 'ag\\\_rs', 'dcp\\\_replicate\\\_q\\\_proj': None, 'enable\\\_prefill\\\_cp': False, 'cp\\\_strategy': None, 'enable\\\_dsa\\\_cache\\\_layer\\\_split': False, 'enable\\\_cp\\\_decode\\\_attn\\\_tp': False, 'enable\\\_kv\\\_cache\\\_sharding': False, 'enable\\\_dp\\\_attention': False, 'enable\\\_dp\\\_attention\\\_local\\\_control\\\_broadcast': False, 'enable\\\_dp\\\_lm\\\_head': False, 'enable\\\_tp\\\_lm\\\_head\\\_all\\\_to\\\_all': False, 'enable\\\_attn\\\_tp\\\_input\\\_scattered': False, 'enable\\\_shared\\\_experts\\\_attn\\\_tp': False, 'shared\\\_experts\\\_tp\\\_size': None, 'enable\\\_dense\\\_mlp\\\_attn\\\_tp': False, 'enable\\\_layernorm\\\_sp': False, 'disable\\\_attn\\\_tp\\\_gather': False, 'enable\\\_p2p\\\_check': False, 'device': 'npu', 'base\\\_gpu\\\_id': 0, 'gpu\\\_id\\\_step': 1, 'random\\\_seed': 53879202, 'mlx\\\_enable\\\_sampling': False, 'watchdog\\\_timeout': 300, 'soft\\\_watchdog\\\_timeout': None, 'sleep\\\_on\\\_idle': False, 'use\\\_ray': False, 'custom\\\_sigquit\\\_handler': None, 'numa\\\_node': None, 'gc\\\_threshold': None, 'host': '127.0.0.1', 'port': 6688, 'fastapi\\\_root\\\_path': '', 'smg\\\_grpc\\\_mode': False, 'grpc\\\_mode': False, 'grpc\\\_port': None, 'grpc\\\_worker\\\_threads': 4, 'sidecar': None, 'sidecar\\\_args': None, 'skip\\\_server\\\_warmup': False, 'warmups': None, 'enable\\\_http2': False, 'http2\\\_max\\\_concurrent\\\_streams': 200, 'http2\\\_initial\\\_connection\\\_window\\\_size': 1048576, 'ssl\\\_keyfile': None, 'ssl\\\_certfile': None, 'ssl\\\_ca\\\_certs': None, 'ssl\\\_keyfile\\\_password': None, 'enable\\\_ssl\\\_refresh': False, 'api\\\_key': None, 'admin\\\_api\\\_key': None, 'served\\\_model\\\_name': 'qwen3\\\_8', 'weight\\\_version': 'default', 'chat\\\_template': None, 'trust\\\_request\\\_chat\\\_template': False, 'hf\\\_chat\\\_template\\\_name': None, 'completion\\\_template': None, 'file\\\_storage\\\_path': None, 'enable\\\_cache\\\_report': False, 'return\\\_input\\\_ids': False, 'return\\\_output\\\_ids': False, 'reasoning\\\_parser': None, 'default\\\_chat\\\_template\\\_kwargs': None, 'strip\\\_thinking\\\_cache': False, 'enable\\\_strict\\\_thinking': False, 'tool\\\_call\\\_parser': None, 'tool\\\_server': None, 'sampling\\\_defaults': 'model', 'asr\\\_max\\\_buffer\\\_seconds': 60, 'asr\\\_max\\\_concurrent\\\_sessions': 32, 'preferred\\\_sampling\\\_params': None, 'allow\\\_auto\\\_truncate': False, 'stream\\\_interval': 1, 'batch\\\_notify\\\_size': 16, 'stream\\\_response\\\_default\\\_include\\\_usage': False, 'incremental\\\_streaming\\\_output': False, 'enable\\\_streaming\\\_session': False, 'enable\\\_session\\\_radix\\\_cache': False, 'log\\\_level': 'info', 'log\\\_level\\\_http': None, 'log\\\_requests': False, 'log\\\_requests\\\_level': 2, 'log\\\_requests\\\_format': 'text', 'log\\\_requests\\\_target': None, 'uvicorn\\\_access\\\_log\\\_exclude\\\_prefixes': \\\[], 'crash\\\_dump\\\_folder': None, 'show\\\_time\\\_cost': False, 'enable\\\_metrics': False, 'smg\\\_http\\\_sidecar\\\_port': None, 'enable\\\_mfu\\\_metrics': False, 'enable\\\_metrics\\\_for\\\_all\\\_schedulers': False, 'load\\\_snapshot\\\_publish\\\_interval': 15, 'tokenizer\\\_metrics\\\_custom\\\_labels\\\_header': 'x-custom-labels', 'tokenizer\\\_metrics\\\_allowed\\\_custom\\\_labels': None, 'extra\\\_metric\\\_labels': None, 'bucket\\\_time\\\_to\\\_first\\\_token': None, 'bucket\\\_inter\\\_token\\\_latency': None, 'bucket\\\_e2e\\\_request\\\_latency': None, 'prompt\\\_tokens\\\_buckets': None, 'generation\\\_tokens\\\_buckets': None, 'gc\\\_warning\\\_threshold\\\_secs': 0.0, 'decode\\\_log\\\_interval': 40, 'enable\\\_request\\\_time\\\_stats\\\_logging': False, 'kv\\\_events\\\_config': None, 'load\\\_publish\\\_endpoint': None, 'enable\\\_forward\\\_pass\\\_metrics': False, 'forward\\\_pass\\\_metrics\\\_worker\\\_id': '', 'forward\\\_pass\\\_metrics\\\_ipc\\\_name': None, 'enable\\\_trace': False, 'trace\\\_modules': 'request', 'otlp\\\_traces\\\_endpoint': 'localhost:4317', 'export\\\_metrics\\\_to\\\_file': False, 'export\\\_metrics\\\_to\\\_file\\\_dir': None, 'stat\\\_loggers': None, 'constrained\\\_json\\\_whitespace\\\_pattern': None, 'constrained\\\_json\\\_disable\\\_any\\\_whitespace': False, 'constrained\\\_json\\\_max\\\_whitespace\\\_cnt': None, 'attention\\\_backend': 'ascend', 'decode\\\_attention\\\_backend': 'ascend', 'enable\\\_lean\\\_attention': None, 'prefill\\\_attention\\\_backend': 'ascend', 'sampling\\\_backend': 'pytorch', 'grammar\\\_backend': 'xgrammar', 'radix\\\_cache\\\_backend': None, 'mm\\\_attention\\\_backend': 'ascend\\\_attn', 'fp8\\\_gemm\\\_runner\\\_backend': 'auto', 'fp4\\\_gemm\\\_runner\\\_backend': 'auto', 'bf16\\\_gemm\\\_backend': 'auto', 'dsa\\\_prefill\\\_backend': None, 'dsv4\\\_prefill\\\_backend': 'auto', 'dsa\\\_decode\\\_backend': None, 'dsa\\\_paged\\\_mqa\\\_logits\\\_backend': 'auto', 'dsa\\\_topk\\\_backend': 'sgl-kernel', 'disable\\\_flashinfer\\\_autotune': False, 'flashinfer\\\_autotune\\\_skip\\\_ops': None, 'mamba\\\_backend': 'triton', 'cuda\\\_graph\\\_config': {'decode': {'backend': 'full', 'max\\\_bs': 32, 'bs': \\\[8, 12, 16, 20, 24, 32], 'tc\\\_compiler': 'eager', 'max\\\_context\\\_size': None, 'full\\\_prefill\\\_max\\\_req': None, 'full\\\_prefill\\\_prefix\\\_chunk\\\_tokens': None, 'max\\\_seq\\\_len': None}, 'prefill': {'backend': 'disabled', 'max\\\_bs': -1, 'bs': \\\[], 'tc\\\_compiler': 'eager', 'max\\\_context\\\_size': None, 'full\\\_prefill\\\_max\\\_req': None, 'full\\\_prefill\\\_prefix\\\_chunk\\\_tokens': None, 'max\\\_seq\\\_len': None}}, 'cuda\\\_graph\\\_backend\\\_decode': None, 'cuda\\\_graph\\\_backend\\\_prefill': None, 'cuda\\\_graph\\\_max\\\_bs\\\_decode': None, 'cuda\\\_graph\\\_max\\\_bs\\\_prefill': None, 'cuda\\\_graph\\\_bs\\\_decode': \\\[8, 12, 16, 20, 24, 32], 'cuda\\\_graph\\\_bs\\\_prefill': None, 'cuda\\\_graph\\\_prefill\\\_max\\\_context': None, 'disable\\\_prefill\\\_cuda\\\_graph': False, 'disable\\\_decode\\\_cuda\\\_graph': False, 'disable\\\_cuda\\\_graph': False, 'disable\\\_cuda\\\_graph\\\_padding': False, 'enable\\\_profile\\\_cuda\\\_graph': False, 'enable\\\_cudagraph\\\_gc': False, 'debug\\\_cuda\\\_graph': False, 'enable\\\_layerwise\\\_nvtx\\\_marker': False, 'enable\\\_nccl\\\_nvls': False, 'enable\\\_symm\\\_mem': False, 'triton\\\_attention\\\_reduce\\\_in\\\_fp32': False, 'triton\\\_attention\\\_num\\\_kv\\\_splits': 8, 'triton\\\_attention\\\_split\\\_tile\\\_size': None, 'flashinfer\\\_mla\\\_disable\\\_ragged': False, 'enable\\\_fused\\\_qk\\\_norm\\\_rope': None, 'enable\\\_precise\\\_embedding\\\_interpolation': False, 'enable\\\_fused\\\_moe\\\_sum\\\_all\\\_reduce': False, 'enable\\\_deepseek\\\_v4\\\_fp4\\\_indexer': False, 'disable\\\_custom\\\_all\\\_reduce': True, 'enable\\\_mscclpp': False, 'enable\\\_torch\\\_symm\\\_mem': False, 'enable\\\_scattered\\\_sconv': False, 'pre\\\_warm\\\_nccl': False, 'boundary\\\_reduction': 'rs+rsv', 'enable\\\_quant\\\_communications': False, 'enable\\\_flashinfer\\\_allreduce\\\_fusion': False, 'enforce\\\_disable\\\_flashinfer\\\_allreduce\\\_fusion': False, 'flashinfer\\\_allreduce\\\_fusion\\\_backend': None, 'enable\\\_aiter\\\_allreduce\\\_fusion': False, 'enable\\\_torch\\\_compile': False, 'enable\\\_torch\\\_compile\\\_debug\\\_mode': False, 'torch\\\_compile\\\_max\\\_bs': 32, 'speculative\\\_algorithm': 'EAGLE', 'uno\\\_lora\\\_path': None, 'speculative\\\_draft\\\_model\\\_path': None, 'speculative\\\_draft\\\_model\\\_revision': None, 'speculative\\\_draft\\\_load\\\_format': None, 'speculative\\\_num\\\_steps': 3, 'speculative\\\_eagle\\\_topk': 1, 'speculative\\\_num\\\_draft\\\_tokens': 4, 'speculative\\\_dflash\\\_block\\\_size': None, 'speculative\\\_dspark\\\_block\\\_size': None, 'speculative\\\_dspark\\\_sps\\\_table\\\_path': None, 'speculative\\\_dspark\\\_confidence\\\_sts\\\_path': None, 'speculative\\\_dspark\\\_align\\\_verify\\\_tokens\\\_to\\\_graph\\\_tier': False, 'speculative\\\_accept\\\_threshold\\\_single': 1.0, 'speculative\\\_accept\\\_threshold\\\_acc': 1.0, 'speculative\\\_use\\\_rejection\\\_sampling': False, 'speculative\\\_token\\\_map': None, 'speculative\\\_attention\\\_mode': 'prefill', 'speculative\\\_draft\\\_attention\\\_backend': None, 'speculative\\\_dsa\\\_topk\\\_backend': 'sgl-kernel', 'speculative\\\_draft\\\_kv\\\_cache\\\_dtype': None, 'speculative\\\_draft\\\_window\\\_size': None, 'speculative\\\_moe\\\_runner\\\_backend': 'auto', 'speculative\\\_moe\\\_a2a\\\_backend': None, 'speculative\\\_enable\\\_w4a4\\\_mxfp4\\\_megamoe': None, 'speculative\\\_draft\\\_model\\\_quantization': None, '\\\_speculative\\\_draft\\\_quantization\\\_explicitly\\\_set': False, 'enable\\\_multi\\\_layer\\\_eagle': False, 'speculative\\\_adaptive': False, 'speculative\\\_adaptive\\\_config': None, 'decoupled\\\_spec\\\_bind\\\_endpoint': None, 'decoupled\\\_spec\\\_connect\\\_endpoints': None, 'decoupled\\\_spec\\\_rank': None, 'decoupled\\\_spec\\\_role': 'null', 'spec\\\_trace\\\_dir': None, 'speculative\\\_ngram\\\_min\\\_bfs\\\_breadth': 1, 'speculative\\\_ngram\\\_max\\\_bfs\\\_breadth': 10, 'speculative\\\_ngram\\\_match\\\_type': 'BFS', 'speculative\\\_ngram\\\_max\\\_trie\\\_depth': 18, 'speculative\\\_ngram\\\_capacity': 10000000, 'speculative\\\_ngram\\\_external\\\_corpus\\\_path': None, 'speculative\\\_ngram\\\_external\\\_sam\\\_budget': 0, 'speculative\\\_ngram\\\_external\\\_corpus\\\_max\\\_tokens': 10000000, 'ep\\\_size': 1, 'moe\\\_a2a\\\_backend': 'none', 'enable\\\_w4a4\\\_mxfp4\\\_megamoe': False, 'deepep\\\_v2\\\_mode': 'direct', 'moe\\\_runner\\\_backend': 'auto', 'flashinfer\\\_mxfp4\\\_moe\\\_precision': 'default', 'deepep\\\_mode': 'auto', 'fuseep\\\_mode': 2, 'deepep\\\_dispatcher\\\_output\\\_dtype': 'auto', 'ep\\\_num\\\_redundant\\\_experts': 0, 'ep\\\_dispatch\\\_algorithm': None, 'init\\\_expert\\\_location': 'trivial', 'enable\\\_eplb': False, 'eplb\\\_algorithm': 'auto', 'eplb\\\_rebalance\\\_num\\\_iterations': 1000, 'eplb\\\_rebalance\\\_layers\\\_per\\\_chunk': None, 'eplb\\\_min\\\_rebalancing\\\_utilization\\\_threshold': 1.0, 'expert\\\_distribution\\\_recorder\\\_mode': None, 'expert\\\_distribution\\\_recorder\\\_buffer\\\_size': 1000, 'expert\\\_balancedness\\\_report\\\_mode': 'off', 'deepep\\\_config': None, 'moe\\\_dense\\\_tp\\\_size': None, 'elastic\\\_ep\\\_backend': None, 'enable\\\_elastic\\\_expert\\\_backup': False, 'mooncake\\\_ib\\\_device': None, 'enable\\\_waterfill': False, 'ep\\\_join\\\_mode': None, 'ep\\\_join\\\_rank\\\_offset': 0, 'elastic\\\_ep\\\_initial\\\_size': None, 'max\\\_ep\\\_size': None, 'elastic\\\_ep\\\_scale\\\_timeout': 600, 'disable\\\_flashinfer\\\_cutlass\\\_moe\\\_fp4\\\_allgather': False, 'disable\\\_shared\\\_experts\\\_fusion': False, 'enforce\\\_shared\\\_experts\\\_fusion': False, 'max\\\_mamba\\\_cache\\\_size': None, 'mamba\\\_ssm\\\_dtype': 'bfloat16', 'mamba\\\_max\\\_states\\\_per\\\_path': -1, 'enable\\\_mamba\\\_cache\\\_stochastic\\\_rounding': False, 'mamba\\\_cache\\\_philox\\\_rounds': 0, 'mamba\\\_full\\\_memory\\\_ratio': 0.9, 'mamba\\\_radix\\\_cache\\\_strategy': 'extra\\\_buffer', 'uses\\\_mamba\\\_radix\\\_cache': True, 'mamba\\\_track\\\_interval': 256, 'enable\\\_int8\\\_mamba\\\_checkpoint': False, 'int8\\\_mamba\\\_ckpt\\\_size': None, 'linear\\\_attn\\\_backend': 'triton', 'linear\\\_attn\\\_decode\\\_backend': None, 'linear\\\_attn\\\_prefill\\\_backend': None, 'linear\\\_attn\\\_verify\\\_backend': None, 'enable\\\_linear\\\_replayssm': False, 'linear\\\_replayssm\\\_cache\\\_len': 16, 'enable\\\_linear\\\_replayssm\\\_spec': False, 'enable\\\_hierarchical\\\_cache': False, 'hicache\\\_host\\\_memory\\\_mode': 'cache', 'hicache\\\_ratio': 2.0, 'hicache\\\_size': 0, 'hicache\\\_write\\\_policy': 'write\\\_through', 'hicache\\\_io\\\_backend': 'kernel', 'hicache\\\_mem\\\_layout': 'page\\\_first', 'hicache\\\_storage\\\_backend': None, 'hicache\\\_storage\\\_prefetch\\\_policy': 'timeout', 'hicache\\\_storage\\\_backend\\\_extra\\\_config': None, 'hicache\\\_storage\\\_prefetch\\\_retry\\\_poll\\\_interval': 8, 'hicache\\\_storage\\\_prefetch\\\_retry\\\_max\\\_attempts': 8, 'enable\\\_unified\\\_cache\\\_external\\\_linker': False, 'unified\\\_cache\\\_external\\\_linker\\\_backend': 'mooncake', 'enable\\\_hisparse': False, 'hisparse\\\_config': None, 'enable\\\_broadcast\\\_mm\\\_inputs\\\_process': False, 'enable\\\_prefix\\\_mm\\\_cache': False, 'mm\\\_enable\\\_dp\\\_encoder': False, 'mm\\\_process\\\_config': {}, 'mm\\\_processor\\\_worker\\\_num': 0, 'mm\\\_io\\\_worker\\\_num': 0, 'allowed\\\_media\\\_domains': \\\[], 'media\\\_url\\\_max\\\_file\\\_size\\\_mb': 64, 'mm\\\_preprocess\\\_cache\\\_size\\\_mb': None, 'trust\\\_mm\\\_content\\\_hashes': False, 'limit\\\_mm\\\_data\\\_per\\\_request': None, 'enable\\\_mm\\\_global\\\_cache': False, 'image\\\_processor\\\_backend': 'auto', 'mm\\\_global\\\_cache\\\_backend': 'mooncake', 'disable\\\_fast\\\_image\\\_processor': False, 'mm\\\_feature\\\_transport': 'cpu', 'enable\\\_lora': None, 'enable\\\_lora\\\_overlap\\\_loading': None, 'max\\\_lora\\\_rank': None, 'lora\\\_target\\\_modules': None, 'lora\\\_paths': None, 'max\\\_loaded\\\_loras': None, 'max\\\_loras\\\_per\\\_batch': 8, 'lora\\\_eviction\\\_policy': 'lru', 'lora\\\_backend': 'csgmv', 'max\\\_lora\\\_chunk\\\_size': 16, 'experts\\\_shared\\\_outer\\\_loras': None, 'lora\\\_use\\\_virtual\\\_experts': False, 'lora\\\_strict\\\_loading': False, 'lora\\\_drain\\\_wait\\\_threshold': 0.0, 'enable\\\_two\\\_batch\\\_overlap': False, 'enable\\\_single\\\_batch\\\_overlap': False, 'tbo\\\_token\\\_distribution\\\_threshold': 0.48, 'cpu\\\_offload\\\_gb': 0, 'offload\\\_group\\\_size': -1, 'offload\\\_num\\\_in\\\_group': 1, 'offload\\\_prefetch\\\_step': 1, 'offload\\\_mode': 'cpu', 'enable\\\_lmcache': False, 'lmcache\\\_config\\\_file': None, 'enable\\\_flexkv': False, 'flexkv\\\_config\\\_file': None, 'kt\\\_weight\\\_path': None, 'kt\\\_method': 'AMXINT4', 'kt\\\_cpuinfer': None, 'kt\\\_threadpool\\\_count': 2, 'kt\\\_num\\\_gpu\\\_experts': None, 'kt\\\_max\\\_deferred\\\_experts\\\_per\\\_token': None, 'dllm\\\_algorithm': None, 'dllm\\\_algorithm\\\_config': None, 'dllm\\\_fdfo': True, 'disaggregation\\\_mode': 'null', 'disaggregation\\\_transfer\\\_backend': 'mooncake', 'disaggregation\\\_bootstrap\\\_port': 8998, 'disaggregation\\\_ib\\\_device': None, 'disaggregation\\\_decode\\\_enable\\\_radix\\\_cache': False, 'disaggregation\\\_decode\\\_enable\\\_offload\\\_kvcache': False, 'disaggregation\\\_decode\\\_retraction\\\_backup': None, 'num\\\_reserved\\\_decode\\\_tokens': 512, 'disaggregation\\\_decode\\\_extra\\\_slots': None, 'disaggregation\\\_decode\\\_polling\\\_interval': 1, 'optimistic\\\_prefill\\\_attempts': 0, 'encoder\\\_only': False, 'language\\\_only': False, 'language\\\_model\\\_only': False, 'encoder\\\_transfer\\\_backend': 'zmq\\\_to\\\_scheduler', 'encoder\\\_urls': \\\[], 'encoder\\\_bootstrap\\\_port': 8997, 'encoder\\\_register\\\_urls': \\\[], 'enable\\\_adaptive\\\_dispatch\\\_to\\\_encoder': False, 'enable\\\_pdmux': False, 'pdmux\\\_config\\\_path': None, 'sm\\\_group\\\_num': 8, 'startup\\\_weight\\\_load\\\_mode': 'serial', 'custom\\\_weight\\\_loader': \\\[], 'weight\\\_loader\\\_disable\\\_mmap': False, 'weight\\\_loader\\\_prefetch\\\_checkpoints': False, 'weight\\\_loader\\\_prefetch\\\_num\\\_threads': 4, 'weight\\\_loader\\\_drop\\\_cache\\\_after\\\_load': False, 'remote\\\_instance\\\_weight\\\_loader\\\_seed\\\_instance\\\_ip': None, 'remote\\\_instance\\\_weight\\\_loader\\\_seed\\\_instance\\\_service\\\_port': None, 'remote\\\_instance\\\_weight\\\_loader\\\_send\\\_weights\\\_group\\\_ports': None, 'remote\\\_instance\\\_weight\\\_loader\\\_backend': 'nccl', 'remote\\\_instance\\\_weight\\\_loader\\\_start\\\_seed\\\_via\\\_transfer\\\_engine': False, 'engine\\\_info\\\_bootstrap\\\_port': 6789, 'modelexpress\\\_config': None, 'download\\\_dir': None, 'model\\\_checksum': None, 'delete\\\_ckpt\\\_after\\\_loading': False, 'decrypted\\\_config\\\_file': None, 'decrypted\\\_draft\\\_config\\\_file': None, 'checkpoint\\\_engine\\\_wait\\\_weights\\\_before\\\_ready': False, 'enable\\\_prefill\\\_delayer': False, 'prefill\\\_delayer\\\_max\\\_delay\\\_passes': 30, 'prefill\\\_delayer\\\_token\\\_usage\\\_low\\\_watermark': None, 'prefill\\\_delayer\\\_forward\\\_passes\\\_buckets': None, 'prefill\\\_delayer\\\_wait\\\_seconds\\\_buckets': None, 'prefill\\\_delayer\\\_queue\\\_min\\\_ratio': None, 'prefill\\\_delayer\\\_max\\\_delay\\\_ms': None, 'min\\\_free\\\_slots\\\_delay': None, 'enable\\\_deterministic\\\_inference': False, 'rl\\\_on\\\_policy\\\_target': None, 'kv\\\_canary': 'none', 'kv\\\_canary\\\_real\\\_data': 'none', 'kv\\\_canary\\\_sweep\\\_interval': 0, 'enable\\\_dynamic\\\_batch\\\_tokenizer': False, 'dynamic\\\_batch\\\_tokenizer\\\_batch\\\_size': 32, 'dynamic\\\_batch\\\_tokenizer\\\_batch\\\_timeout': 0.002, 'enable\\\_tokenizer\\\_batch\\\_encode': False, 'disable\\\_tokenizer\\\_batch\\\_decode': False, 'debug\\\_tensor\\\_dump\\\_output\\\_folder': None, 'debug\\\_tensor\\\_dump\\\_layers': None, 'debug\\\_tensor\\\_dump\\\_input\\\_file': None, 'enable\\\_memory\\\_saver': False, 'enable\\\_weights\\\_cpu\\\_backup': False, 'enable\\\_draft\\\_weights\\\_cpu\\\_backup': False, 'enable\\\_custom\\\_logit\\\_processor': False, 'enable\\\_return\\\_hidden\\\_states': False, 'return\\\_hidden\\\_states\\\_mode': None, 'enable\\\_return\\\_routed\\\_experts': False, 'enable\\\_return\\\_indexer\\\_topk': False, 'sampling\\\_mask\\\_max\\\_tokens': 4096, 'disable\\\_outlines\\\_disk\\\_cache': False, 'enable\\\_mis': False, 'weight\\\_cache\\\_mode': 'off', 'weight\\\_cache\\\_socket': None, 'weight\\\_cache\\\_timeout': 1800, 'forward\\\_hooks': None, 'msprobe\\\_dump\\\_config': None, 'ple\\\_offload\\\_embedding': None, 'ple\\\_offload\\\_backend': 'pinned', 'ple\\\_offload\\\_dir': None, 'disaggregation\\\_enable\\\_kv\\\_checksum': False, 'enable\\\_pd\\\_role\\\_switch': False, 'speculative\\\_domino\\\_candidate\\\_pool\\\_size': 2048, 'flashinfer\\\_a2a\\\_dispatch\\\_type': None, 'cuda\\\_graph\\\_max\\\_seq\\\_len\\\_prefill': None, 'prefill\\\_kv\\\_cache\\\_dequant\\\_dtype': 'auto', 'dsv4\\\_attn\\\_backend': 'auto', 'otlp\\\_service\\\_name': None, '\\\_radix\\\_eviction\\\_policy\\\_explicitly\\\_set': False, 'hicache\\\_host\\\_memory\\\_fraction': 0.8, 'enable\\\_linker\\\_mla\\\_dedup': False, '\\\_swa\\\_full\\\_tokens\\\_ratio\\\_explicitly\\\_set': False, 'swa\\\_prefix\\\_tails': None, 'enable\\\_encoder\\\_swa\\\_bounded\\\_replay': False, 'enable\\\_decoder\\\_swa\\\_bounded\\\_replay': None, 'enable\\\_response\\\_store': False, 'disaggregation\\\_decode\\\_host\\\_receive\\\_threshold': 1.0, 'qsa\\\_indexer\\\_dtype': 'auto', 'disaggregation\\\_decode\\\_allocation\\\_policy': 'early', 'speculative\\\_boundary\\\_reduction': 'rs+rsv', 'speculative\\\_use\\\_block\\\_verification': False, 'speculative\\\_draft\\\_sink\\\_size': None, 'disable\\\_aiter\\\_allreduce\\\_fusion\\\_in\\\_prefill': False, 'disable\\\_aiter\\\_allreduce\\\_fusion\\\_in\\\_decode': False, 'enable\\\_amd\\\_monokernel': False, 'dsa\\\_triton\\\_union': 0, 'enable\\\_dsa\\\_fused\\\_indexer': None, 'enable\\\_cp\\\_tp\\\_group\\\_sharing': False, 'enable\\\_watermark': False, 'watermark\\\_config': '<redacted>', 'watermark\\\_key': '<redacted>', 'watermark\\\_key\\\_b': '<redacted>', 'watermark\\\_context\\\_window': 4, 'watermark\\\_mixing\\\_probability': 0.5, 'watermark\\\_max\\\_probability': 1.0, 'watermark\\\_default\\\_enabled': False, 'watermark\\\_enforce\\\_all': False, 'grpc\\\_response\\\_timeout\\\_secs': 300, 'enable\\\_paged\\\_experts': False, 'paged\\\_experts\\\_num\\\_resident': None, 'enable\\\_nvidia\\\_megakernel': False, 'enable\\\_megamoe\\\_for\\\_layernorm\\\_sp': False, 'enable\\\_http\\\_worker\\\_reuseport': False, 'prefill\\\_decode\\\_interval\\\_min\\\_bs': 0, 'unified\\\_cache\\\_external\\\_linker\\\_config': None, 'enable\\\_return\\\_aux\\\_hidden\\\_states': False, 'aux\\\_hidden\\\_state\\\_capture': None, 'return\\\_aux\\\_hidden\\\_state\\\_layer\\\_ids': None}

\\\[2026-12-19 06:39:15] Cannot detect CUDA architecture.

\\\[2026-12-19 06:39:15] NPU custom kernel packages unavailable: No module named 'custom\\\_ops'

\\\[2026-12-19 06:39:16] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'

\\\[2026-12-19 06:39:16] torchcodec is unavailable; video audio-track detection and audio decoding via AudioDecoder are disabled: No module named 'torchcodec'

\\\[2026-12-19 06:39:18] Ignore import error when loading sglang.srt.models.falcon\\\_mamba: cannot import name 'causal\\\_conv1d\\\_fn\\\_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)

\\\[2026-12-19 06:39:18] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'

\\\[2026-12-19 06:39:18] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal\\\_conv1d\\\_fn\\\_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)

\\\[2026-12-19 06:39:18] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'

\\\[2026-12-19 06:39:19] Multimodal data loading enabled with 16 worker threads (auto).

\\\[2026-12-19 06:39:19] Using default HuggingFace chat template with detected content format: openai

\\\[2026-12-19 06:39:20] Auto-detected template features: reasoning\\\_config=ReasoningToggleConfig(toggle\\\_param='enable\\\_thinking', default\\\_enabled=True, special\\\_case=None, effort\\\_kwarg=None), reasoning\\\_parser=qwen3, tool\\\_call\\\_parser=qwen3\\\_coder

\\\[2026-12-19 06:39:35 TP1] Init parallel begin.

\\\[2026-12-19 06:39:35 TP1] NPU custom kernel packages unavailable: No module named 'custom\\\_ops'

\\\[2026-12-19 06:39:35 TP0] Init parallel begin.

\\\[2026-12-19 06:39:35 TP0] NPU custom kernel packages unavailable: No module named 'custom\\\_ops'

/usr/local/python3.12.13/lib/python3.12/site-packages/torch\\\_npu/contrib/transfer\\\_to\\\_npu.py:427: ImportWarning: 

\&#x20;   \\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*

\&#x20;   The torch.Tensor.cuda and torch.nn.Module.cuda are replaced with torch.Tensor.npu and torch.nn.Module.npu now..

\&#x20;   The torch.cuda.DoubleTensor is replaced with torch.npu.FloatTensor cause the double type is not supported now..

\&#x20;   The backend in torch.distributed.init\\\_process\\\_group set to hccl now..

\&#x20;   The torch.cuda.\\\* and torch.cuda.amp.\\\* are replaced with torch.npu.\\\* and torch.npu.amp.\\\* now..

\&#x20;   The device parameters have been replaced with npu in the function below:

\&#x20;   torch.logspace, torch.randint, torch.hann\\\_window, torch.rand, torch.full\\\_like, torch.ones\\\_like, torch.rand\\\_like, torch.randperm, torch.arange, torch.frombuffer, torch.normal, torch.\\\_empty\\\_per\\\_channel\\\_affine\\\_quantized, torch.empty\\\_strided, torch.empty\\\_like, torch.scalar\\\_tensor, torch.tril\\\_indices, torch.bartlett\\\_window, torch.ones, torch.sparse\\\_coo\\\_tensor, torch.randn, torch.kaiser\\\_window, torch.tensor, torch.triu\\\_indices, torch.as\\\_tensor, torch.zeros, torch.randint\\\_like, torch.full, torch.eye, torch.\\\_sparse\\\_csr\\\_tensor\\\_unsafe, torch.empty, torch.\\\_sparse\\\_coo\\\_tensor\\\_unsafe, torch.blackman\\\_window, torch.zeros\\\_like, torch.range, torch.sparse\\\_csr\\\_tensor, torch.randn\\\_like, torch.from\\\_file, torch.\\\_cudnn\\\_init\\\_dropout\\\_state, torch.\\\_empty\\\_affine\\\_quantized, torch.linspace, torch.hamming\\\_window, torch.empty\\\_quantized, torch.\\\_pin\\\_memory, torch.load, torch.set\\\_default\\\_device, torch.get\\\_device\\\_module, torch.sparse\\\_compressed\\\_tensor, torch.Tensor.new\\\_empty, torch.Tensor.new\\\_empty\\\_strided, torch.Tensor.new\\\_full, torch.Tensor.new\\\_ones, torch.Tensor.new\\\_tensor, torch.Tensor.new\\\_zeros, torch.Tensor.to, torch.Tensor.pin\\\_memory, torch.nn.Module.to, torch.nn.Module.to\\\_empty

\&#x20;   \\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*

\&#x20;   

\&#x20; warnings.warn(msg, ImportWarning)

/usr/local/python3.12.13/lib/python3.12/site-packages/torch\\\_npu/contrib/transfer\\\_to\\\_npu.py:340: RuntimeWarning: torch.jit.script and torch.jit.script\\\_method will be disabled by transfer\\\_to\\\_npu, which currently does not support them. If you need to enable them, please do not use transfer\\\_to\\\_npu.

\&#x20; warnings.warn(msg, RuntimeWarning)

/usr/local/python3.12.13/lib/python3.12/site-packages/torch\\\_npu/contrib/transfer\\\_to\\\_npu.py:427: ImportWarning: 

\&#x20;   \\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*

\&#x20;   The torch.Tensor.cuda and torch.nn.Module.cuda are replaced with torch.Tensor.npu and torch.nn.Module.npu now..

\&#x20;   The torch.cuda.DoubleTensor is replaced with torch.npu.FloatTensor cause the double type is not supported now..

\&#x20;   The backend in torch.distributed.init\\\_process\\\_group set to hccl now..

\&#x20;   The torch.cuda.\\\* and torch.cuda.amp.\\\* are replaced with torch.npu.\\\* and torch.npu.amp.\\\* now..

\&#x20;   The device parameters have been replaced with npu in the function below:

\&#x20;   torch.logspace, torch.randint, torch.hann\\\_window, torch.rand, torch.full\\\_like, torch.ones\\\_like, torch.rand\\\_like, torch.randperm, torch.arange, torch.frombuffer, torch.normal, torch.\\\_empty\\\_per\\\_channel\\\_affine\\\_quantized, torch.empty\\\_strided, torch.empty\\\_like, torch.scalar\\\_tensor, torch.tril\\\_indices, torch.bartlett\\\_window, torch.ones, torch.sparse\\\_coo\\\_tensor, torch.randn, torch.kaiser\\\_window, torch.tensor, torch.triu\\\_indices, torch.as\\\_tensor, torch.zeros, torch.randint\\\_like, torch.full, torch.eye, torch.\\\_sparse\\\_csr\\\_tensor\\\_unsafe, torch.empty, torch.\\\_sparse\\\_coo\\\_tensor\\\_unsafe, torch.blackman\\\_window, torch.zeros\\\_like, torch.range, torch.sparse\\\_csr\\\_tensor, torch.randn\\\_like, torch.from\\\_file, torch.\\\_cudnn\\\_init\\\_dropout\\\_state, torch.\\\_empty\\\_affine\\\_quantized, torch.linspace, torch.hamming\\\_window, torch.empty\\\_quantized, torch.\\\_pin\\\_memory, torch.load, torch.set\\\_default\\\_device, torch.get\\\_device\\\_module, torch.sparse\\\_compressed\\\_tensor, torch.Tensor.new\\\_empty, torch.Tensor.new\\\_empty\\\_strided, torch.Tensor.new\\\_full, torch.Tensor.new\\\_ones, torch.Tensor.new\\\_tensor, torch.Tensor.new\\\_zeros, torch.Tensor.to, torch.Tensor.pin\\\_memory, torch.nn.Module.to, torch.nn.Module.to\\\_empty

\&#x20;   \\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*\\\*

\&#x20;   

\&#x20; warnings.warn(msg, ImportWarning)

/usr/local/python3.12.13/lib/python3.12/site-packages/torch\\\_npu/contrib/transfer\\\_to\\\_npu.py:340: RuntimeWarning: torch.jit.script and torch.jit.script\\\_method will be disabled by transfer\\\_to\\\_npu, which currently does not support them. If you need to enable them, please do not use transfer\\\_to\\\_npu.

\&#x20; warnings.warn(msg, RuntimeWarning)

\\\[rank1]:\\\[W1219 06:39:38.232837175 NPUCachingAllocator.cpp:204] Warning: The current CANN and HDK(driver) versions require processing for 32 padding size, with memory allocation. (function operator())

\\\[rank0]:\\\[W1219 06:39:38.329285277 NPUCachingAllocator.cpp:204] Warning: The current CANN and HDK(driver) versions require processing for 32 padding size, with memory allocation. (function operator())

\\\[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1

\\\[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1

\\\[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1

\\\[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[2026-12-19 06:39:39 TP1] Init parallel ends. elapsed=3.91 s

/root/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py:821: ResourceWarning: Unclosed context <zmq.Context() at 0xfff824e01df0>

\&#x20; self.ipc\\\_channels = SchedulerIpcChannels.create(

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0

\\\[2026-12-19 06:39:39 TP0] Init parallel ends. elapsed=3.78 s

<frozen abc>:106: DeprecationWarning: MultiPlatformOp is deprecated; subclass sglang.kernels.fused\\\_op.BaseFusedOp instead (RFC #29630).

<frozen abc>:106: DeprecationWarning: MultiPlatformOp is deprecated; subclass sglang.kernels.fused\\\_op.BaseFusedOp instead (RFC #29630).

/usr/local/python3.12.13/lib/python3.12/site-packages/torch\\\_npu/npu/\\\_\\\_init\\\_\\\_.py:598: UserWarning: You can set the device capability via the environment variable TORCH\\\_NPU\\\_DEVICE\\\_CAPABILITY. The return value of get\\\_device\\\_capability is only for compatibility with PyTorch and does not represent the actual capability of the NPU device.

\&#x20; warnings.warn(f"You can set the device capability via the environment variable TORCH\\\_NPU\\\_DEVICE\\\_CAPABILITY. {warning\\\_str}")

\\\[2026-12-19 06:39:40 TP1] Cannot detect CUDA architecture.

/usr/local/python3.12.13/lib/python3.12/site-packages/torch\\\_npu/npu/\\\_\\\_init\\\_\\\_.py:598: UserWarning: You can set the device capability via the environment variable TORCH\\\_NPU\\\_DEVICE\\\_CAPABILITY. The return value of get\\\_device\\\_capability is only for compatibility with PyTorch and does not represent the actual capability of the NPU device.

\&#x20; warnings.warn(f"You can set the device capability via the environment variable TORCH\\\_NPU\\\_DEVICE\\\_CAPABILITY. {warning\\\_str}")

\\\[2026-12-19 06:39:40 TP0] Cannot detect CUDA architecture.

\\\[2026-12-19 06:39:41 TP1] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'

\\\[2026-12-19 06:39:41 TP0] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'

\\\[2026-12-19 06:39:41 TP1] torchcodec is unavailable; video audio-track detection and audio decoding via AudioDecoder are disabled: No module named 'torchcodec'

\\\[2026-12-19 06:39:42 TP0] torchcodec is unavailable; video audio-track detection and audio decoding via AudioDecoder are disabled: No module named 'torchcodec'

\\\[2026-12-19 06:39:42 TP1] Multimodal data loading enabled with 16 worker threads (auto).

\\\[2026-12-19 06:39:42 TP0] Multimodal data loading enabled with 16 worker threads (auto).

\\\[2026-12-19 06:39:42 TP0] Memory baseline taken. mem usage=0.00 GB

\\\[2026-12-19 06:39:42 TP1] Memory baseline taken. mem usage=-0.00 GB

\\\[2026-12-19 06:39:42 TP0] Ignore import error when loading sglang.srt.models.falcon\\\_mamba: cannot import name 'causal\\\_conv1d\\\_fn\\\_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)

\\\[2026-12-19 06:39:42 TP1] Ignore import error when loading sglang.srt.models.falcon\\\_mamba: cannot import name 'causal\\\_conv1d\\\_fn\\\_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)

\\\[2026-12-19 06:39:42 TP1] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'

\\\[2026-12-19 06:39:42 TP0] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'

\\\[2026-12-19 06:39:42 TP0] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal\\\_conv1d\\\_fn\\\_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)

\\\[2026-12-19 06:39:42 TP1] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal\\\_conv1d\\\_fn\\\_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)

\\\[2026-12-19 06:39:42 TP0] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'

\\\[2026-12-19 06:39:42 TP1] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'

\\\[2026-12-19 06:39:42 TP0] Load weight begin. avail mem=60.50 GB

\\\[2026-12-19 06:39:42 TP1] Load weight begin. avail mem=60.56 GB

/root/sgl-workspace/sglang/python/sglang/srt/models/qwen3\\\_vl.py:237: DeprecationWarning: VisionAttention(head\\\_size=...) is deprecated; use head\\\_dim=...

\&#x20; self.attn = VisionAttention(

/root/sgl-workspace/sglang/python/sglang/srt/models/qwen3\\\_vl.py:237: DeprecationWarning: VisionAttention(head\\\_size=...) is deprecated; use head\\\_dim=...

\&#x20; self.attn = VisionAttention(

\\\[2026-12-19 06:39:42 TP0] Using ascend\\\_attn as multimodal attention backend.

\\\[2026-12-19 06:39:42 TP1] Using ascend\\\_attn as multimodal attention backend.

\\\[2026-12-19 06:39:43 TP0] using attn output gate!

\\\[2026-12-19 06:39:43 TP1] using attn output gate!

Multi-thread loading shards:  89% Completed | 16/18 \\\[00:07<00:00,  2.22it/s]\\\[2026-12-19 06:39:52 TP1] Load weight end. elapsed=9.55 s, type=Qwen3\\\_5ForConditionalGeneration, avail mem=34.57 GB, mem usage=25.99 GB.

Multi-thread loading shards: 100% Completed | 18/18 \\\[00:07<00:00,  2.29it/s]

\\\[2026-12-19 06:39:52 TP0] Load weight end. elapsed=10.12 s, type=Qwen3\\\_5ForConditionalGeneration, avail mem=34.51 GB, mem usage=25.99 GB.

/root/sgl-workspace/sglang/python/sglang/srt/utils/common.py:2720: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /pytorch/torch/csrc/utils/tensor\\\_numpy.cpp:213.)

\&#x20; tensor\\\_data = torch.ByteTensor(

\\\[2026-12-19 06:39:54 TP0] Memory baseline taken. mem usage=0.00 GB

\\\[2026-12-19 06:39:54 TP1] Memory baseline taken. mem usage=0.00 GB

\\\[2026-12-19 06:39:54 TP0] Load weight begin. avail mem=34.37 GB

\\\[2026-12-19 06:39:54 TP1] Load weight begin. avail mem=34.43 GB

Multi-thread loading shards: 100% Completed | 18/18 \\\[00:00<00:00, 43.48it/s]

\\\[2026-12-19 06:39:54 TP1] Load weight end. elapsed=0.55 s, type=Qwen3\\\_5ForCausalLMMTP, avail mem=31.64 GB, mem usage=2.79 GB.

\\\[2026-12-19 06:39:54 TP0] Load weight end. elapsed=0.57 s, type=Qwen3\\\_5ForCausalLMMTP, avail mem=31.58 GB, mem usage=2.79 GB.

\\\[2026-12-19 06:39:55 TP1] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).

\\\[2026-12-19 06:39:55 TP0] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).

\\\[2026-12-19 06:39:55 TP0] max\\\_running\\\_requests is capped to 31 by the mamba state cache (max\\\_mamba\\\_cache\\\_size=158, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.

\\\[2026-12-19 06:39:55 TP1] max\\\_running\\\_requests is capped to 31 by the mamba state cache (max\\\_mamba\\\_cache\\\_size=158, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.

\\\[2026-12-19 06:39:55 TP1] Mamba Cache is allocated. max\\\_mamba\\\_cache\\\_size: 158, conv\\\_state size: 0.44GB, ssm\\\_state size: 5.59GB intermediate\\\_ssm\\\_state\\\_cache size: 4.50GB intermediate\\\_conv\\\_window\\\_cache size: 0.18GB 

\\\[2026-12-19 06:39:55 TP0] Mamba Cache is allocated. max\\\_mamba\\\_cache\\\_size: 158, conv\\\_state size: 0.44GB, ssm\\\_state size: 5.59GB intermediate\\\_ssm\\\_state\\\_cache size: 4.50GB intermediate\\\_conv\\\_window\\\_cache size: 0.18GB 

\\\[2026-12-19 06:39:56 TP1] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 390528, K size: 5.96 GB, V size: 5.96 GB

\\\[2026-12-19 06:39:56 TP1] Memory pool end. avail mem=8.93 GB

\\\[2026-12-19 06:39:56 TP1] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 390528, K size: 0.37 GB, V size: 0.37 GB

\\\[2026-12-19 06:39:56 TP1] Memory pool end. avail mem=8.18 GB

\\\[2026-12-19 06:39:56 TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 390528, K size: 5.96 GB, V size: 5.96 GB

\\\[2026-12-19 06:39:56 TP0] Memory pool end. avail mem=8.87 GB

\\\[2026-12-19 06:39:56 TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 390528, K size: 0.37 GB, V size: 0.37 GB

\\\[2026-12-19 06:39:56 TP0] Memory pool end. avail mem=8.12 GB

\\\[2026-12-19 06:39:56 TP1] Using hybrid linear attention backend for hybrid GDN models.

\\\[2026-12-19 06:39:56 TP1] Using hybrid linear attention backend for hybrid GDN models.

\\\[2026-12-19 06:39:56 TP0] Linear attention kernel backend: decode=triton, prefill=triton, verify=triton

\\\[2026-12-19 06:39:56 TP0] Using hybrid linear attention backend for hybrid GDN models.

\\\[2026-12-19 06:39:56 TP0] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed\\\_decode=False

\\\[2026-12-19 06:39:56 TP0] Linear attention kernel backend: decode=triton, prefill=triton, verify=triton

\\\[2026-12-19 06:39:56 TP0] Using hybrid linear attention backend for hybrid GDN models.

\\\[2026-12-19 06:39:56 TP0] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed\\\_decode=False

\\\[2026-12-19 06:39:56 TP1] Disable prefill CUDA graph because cuda\\\_graph\\\_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).

\\\[2026-12-19 06:39:56 TP1] Capture target verify NPU graph begin. backend=full, num\\\_tokens\\\_per\\\_req=4, avail mem=10.54 GB

\\\[2026-12-19 06:39:56 TP0] Disable prefill CUDA graph because cuda\\\_graph\\\_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).

\\\[2026-12-19 06:39:56 TP0] Capture target verify NPU graph begin. backend=full, num\\\_tokens\\\_per\\\_req=4, avail mem=10.48 GB

Capturing batches (bs=31 avail\\\_mem=10.36 GB):   0%|                                                      | 0/6 \\\[00:00<?, ?it/s]\\\[2026-12-19 06:39:59 TP0] multimem all-gather disabled (SymmetricMemory does not support device type cuda)

\\\[2026-12-19 06:39:59 TP1] multimem all-gather disabled (SymmetricMemory does not support device type cuda)

Capturing batches (bs=8 avail\\\_mem=8.87 GB): 100%|████████████████████████████████████████████████| 6/6 \\\[00:06<00:00,  1.14s/it]

\\\[2026-12-19 06:40:04 TP1] Capture target verify NPU graph end. bs=\\\[8, 12, 16, 20, 24, 31], elapsed=7.99 s, mem usage=1.61 GB, avail mem=8.92 GB.

\\\[2026-12-19 06:40:04 TP1] Disable prefill CUDA graph because cuda\\\_graph\\\_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).

\\\[2026-12-19 06:40:04 TP0] Capture target verify NPU graph end. bs=\\\[8, 12, 16, 20, 24, 31], elapsed=8.07 s, mem usage=1.61 GB, avail mem=8.86 GB.

\\\[2026-12-19 06:40:04 TP0] Disable prefill CUDA graph because cuda\\\_graph\\\_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).

\\\[2026-12-19 06:40:04 TP0] Capture draft decode CUDA graph begin. backend=full, num\\\_tokens\\\_per\\\_req=1, bs=\\\[8, 12, 16, 20, 24, 31], avail mem=8.86 GB

Capturing batches (bs=31 avail\\\_mem=8.86 GB):   0%|                                                       | 0/6 \\\[00:00<?, ?it/s]\\\[2026-12-19 06:40:05 TP1] multimem all-gather disabled (SymmetricMemory does not support device type cuda)

\\\[2026-12-19 06:40:05 TP0] multimem all-gather disabled (SymmetricMemory does not support device type cuda)

Capturing batches (bs=8 avail\\\_mem=8.21 GB): 100%|████████████████████████████████████████████████| 6/6 \\\[00:00<00:00, 12.40it/s]

\\\[2026-12-19 06:40:06 TP0] Capture draft decode CUDA graph end. elapsed=1.80 s, mem usage=0.65 GB, avail mem=8.21 GB.

\\\[2026-12-19 06:40:06 TP0] Capture draft extend CUDA graph begin. backend=full, num\\\_tokens\\\_per\\\_req=4, bs=\\\[8, 12, 16, 20, 24, 31], avail mem=8.21 GB

Capturing batches (bs=8 avail\\\_mem=7.86 GB): 100%|████████████████████████████████████████████████| 6/6 \\\[00:00<00:00, 29.57it/s]

\\\[2026-12-19 06:40:07 TP1] Using the Python TreeCore: PyTorch 2.10.0+cpu is outside the Rust TreeCore support range

\\\[2026-12-19 06:40:07 TP1] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: UnifiedTreeCore

\\\[2026-12-19 06:40:07 TP1] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid\\\_swa=False hybrid\\\_ssm=True hicache\\\_attached=False

\\\[2026-12-19 06:40:07 TP0] Capture draft extend CUDA graph end. elapsed=1.24 s, mem usage=0.36 GB, avail mem=7.86 GB.

\\\[2026-12-19 06:40:07 TP0] max\\\_total\\\_num\\\_tokens=390528, chunked\\\_prefill\\\_size=-1, max\\\_prefill\\\_tokens=16384, max\\\_running\\\_requests=31, context\\\_len=262144, available\\\_gpu\\\_mem=7.86 GB

\\\[2026-12-19 06:40:07 TP0] Using the Python TreeCore: PyTorch 2.10.0+cpu is outside the Rust TreeCore support range

\\\[2026-12-19 06:40:07 TP0] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: UnifiedTreeCore

\\\[2026-12-19 06:40:07 TP0] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid\\\_swa=False hybrid\\\_ssm=True hicache\\\_attached=False

\\\[2026-12-19 06:40:09] Engine startup timings (s): load\\\_weight=10.69, kv\\\_cache\\\_allocation=1.50, scheduler\\\_e2e=34.28, cuda\\\_graph={prefill=0.00, decode=0.00, target\\\_verify=8.07, draft\\\_prefill=0.00, draft\\\_decode=1.90, draft\\\_extend=1.24}, tokenizer\\\_e2e=54.20

\\\[2026-12-19 06:40:09] INFO:     Started server process \\\[18580]

\\\[2026-12-19 06:40:09] INFO:     Waiting for application startup.

\\\[2026-12-19 06:40:09] Using default chat sampling params from model generation config: {'temperature': 1.0, 'top\\\_k': 20, 'top\\\_p': 0.95}

\\\[2026-12-19 06:40:09] OpenAI Responses API (/v1/responses) disabled: OpenAIServingResponses init failed (ImportError: cannot import name 'ResponseFunctionShellToolCall' from 'openai.types.responses' (/usr/local/python3.12.13/lib/python3.12/site-packages/openai/types/responses/\\\_\\\_init\\\_\\\_.py))

\\\[2026-12-19 06:40:09] INFO:     Application startup complete.

\\\[2026-12-19 06:40:09] INFO:     Uvicorn running on http://127.0.0.1:6688 (Press CTRL+C to quit)

\\\[2026-12-19 06:40:10] INFO:     127.0.0.1:39552 - "GET /model\\\_info HTTP/1.1" 200 OK

\\\[W1219 06:40:12.750132174 NPUCachingAllocator.cpp:204] Warning: The current CANN and HDK(driver) versions require processing for 32 padding size, with memory allocation. (function operator())

/usr/local/python3.12.13/lib/python3.12/site-packages/transformers/image\\\_processing\\\_backends.py:147: UserWarning: Cannot create tensor with interal format while allow\\\_internel\\\_format=False, tensor will be created with base format. (Triggered internally at ../torch\\\_npu/csrc/aten/common/TensorFactories.cpp:437.)

\&#x20; image = image.to(device)

Warning: torch.save with "\\\_use\\\_new\\\_zipfile\\\_serialization = False" is not recommended for NPU tensors, which may cause unexpected errors. It is better to set "\\\_use\\\_new\\\_zipfile\\\_serialization = True". If it is necessary to use this, please convert the NPU tensors to CPU tensors for saving.

Warning: since the loaded file is not a zipfile, only "torch.device" and "str" type parameters are currently supported for map\\\_location. If the parameter type of map\\\_location is "Callable\\\[\\\[torch.Tensor, str], torch.Tensor]" or "Dict\\\[str, str]", which is supported only for zipfile, all tensors are currently loaded onto the CPU, which may introduce problems.

Warning: torch.save with "\\\_use\\\_new\\\_zipfile\\\_serialization = False" is not recommended for NPU tensors, which may cause unexpected errors. It is better to set "\\\_use\\\_new\\\_zipfile\\\_serialization = True". If it is necessary to use this, please convert the NPU tensors to CPU tensors for saving.

Warning: since the loaded file is not a zipfile, only "torch.device" and "str" type parameters are currently supported for map\\\_location. If the parameter type of map\\\_location is "Callable\\\[\\\[torch.Tensor, str], torch.Tensor]" or "Dict\\\[str, str]", which is supported only for zipfile, all tensors are currently loaded onto the CPU, which may introduce problems.

\\\[2026-12-19 06:40:13 TP0] Prefill batch, #new-seq: 1, #new-token: 122, #cached-token: 0, full token usage: 0.00, mamba usage: 0.02, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: False, input throughput (token/s): 21.90

\\\[2026-12-19 06:40:13] INFO:     127.0.0.1:39564 - "POST /v1/chat/completions HTTP/1.1" 200 OK

\\\[2026-12-19 06:40:13] INFO:     127.0.0.1:36250 - "POST /freeze\\\_gc HTTP/1.1" 200 OK

\\\[2026-12-19 06:40:13] The server is fired up and ready to roll!
```

资源占用情况

```Plain Text
+------------------------------------------------------------------------------------------------+

| npu-smi 25.5.2                   Version: 25.5.2                                               |

+---------------------------+---------------+----------------------------------------------------+

| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|

| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |

+===========================+===============+====================================================+

| 4     910B2               | OK            | 90.7        34                0    / 0             |

| 0                         | 0000:81:00.0  | 0           0    / 0          57802/ 65536         |

+===========================+===============+====================================================+

| 7     910B2               | OK            | 89.2        35                0    / 0             |

| 0                         | 0000:42:00.0  | 0           0    / 0          57698/ 65536         |

+===========================+===============+====================================================+

+---------------------------+---------------+----------------------------------------------------+

| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |

+===========================+===============+====================================================+

| 4       0                 | 9424          | sglang                   | 148                     |

| 4       0                 | 9708          | sglangschedul            | 54296                   |

+===========================+===============+====================================================+

| 7       0                 | 9709          | sglangschedul            | 54296                   |

+===========================+===============+====================================================+

```

### 对话测试

```Bash
unset http\\\_proxy https\\\_proxy all\\\_proxy HTTP\\\_PROXY HTTPS\\\_PROXY ALL\\\_PROXY



curl http://127.0.0.1:6688/v1/chat/completions \\\\

\&#x20;   -H "Content-Type: application/json" \\\\

\&#x20;   -d '{

\&#x20;       "model": "qwen3\\\_8",

\&#x20;       "messages": \\\[{"role": "user", "content": "简单讲述一下华为昇腾910B2这个算力，他的算力是多少，HBM大小，L2 Cache大小参数"}]

\&#x20;   }'

```

推理信息

```Plain Text
\\\[2026-12-19 06:40:36 TP0] Prefill batch, #new-seq: 1, #new-token: 79, #cached-token: 0, full token usage: 0.00, mamba usage: 0.02, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: False, input throughput (token/s): 3.45

\\\[2026-12-19 06:40:38 TP0] Decode batch, #running-req: 1, #full token: 256, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.88, accept rate: 0.62, npu graph: True, gen throughput (token/s): 3.75, #queue-req: 0

\\\[2026-12-19 06:40:40 TP0] Decode batch, #running-req: 1, #full token: 384, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 1.80, accept rate: 0.27, npu graph: True, gen throughput (token/s): 30.40, #queue-req: 0

\\\[2026-12-19 06:40:43 TP0] Decode batch, #running-req: 1, #full token: 384, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.55, accept rate: 0.52, npu graph: True, gen throughput (token/s): 43.10, #queue-req: 0

\\\[2026-12-19 06:40:45 TP0] Decode batch, #running-req: 1, #full token: 512, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.27, accept rate: 0.42, npu graph: True, gen throughput (token/s): 38.45, #queue-req: 0

\\\[2026-12-19 06:40:47 TP0] Decode batch, #running-req: 1, #full token: 640, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.80, accept rate: 0.60, npu graph: True, gen throughput (token/s): 47.04, #queue-req: 0

\\\[2026-12-19 06:40:50 TP0] Decode batch, #running-req: 1, #full token: 768, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.90, accept rate: 0.63, npu graph: True, gen throughput (token/s): 48.86, #queue-req: 0

\\\[2026-12-19 06:40:52 TP0] Decode batch, #running-req: 1, #full token: 896, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.55, accept rate: 0.52, npu graph: True, gen throughput (token/s): 42.94, #queue-req: 0

\\\[2026-12-19 06:40:55 TP0] Decode batch, #running-req: 1, #full token: 896, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.58, accept rate: 0.53, npu graph: True, gen throughput (token/s): 43.31, #queue-req: 0

\\\[2026-12-19 06:40:57 TP0] Decode batch, #running-req: 1, #full token: 1024, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.35, accept rate: 0.45, npu graph: True, gen throughput (token/s): 39.62, #queue-req: 0

\\\[2026-12-19 06:40:59 TP0] Decode batch, #running-req: 1, #full token: 1152, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.38, accept rate: 0.46, npu graph: True, gen throughput (token/s): 40.08, #queue-req: 0

\\\[2026-12-19 06:41:02 TP0] Decode batch, #running-req: 1, #full token: 1280, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 3.12, accept rate: 0.71, npu graph: True, gen throughput (token/s): 52.66, #queue-req: 0

\\\[2026-12-19 06:41:04 TP0] Decode batch, #running-req: 1, #full token: 1408, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.83, accept rate: 0.61, npu graph: True, gen throughput (token/s): 47.59, #queue-req: 0

\\\[2026-12-19 06:41:06 TP0] Decode batch, #running-req: 1, #full token: 1408, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.12, accept rate: 0.38, npu graph: True, gen throughput (token/s): 35.81, #queue-req: 0

\\\[2026-12-19 06:41:09 TP0] Decode batch, #running-req: 1, #full token: 1536, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.52, accept rate: 0.51, npu graph: True, gen throughput (token/s): 42.50, #queue-req: 0

\\\[2026-12-19 06:41:11 TP0] Decode batch, #running-req: 1, #full token: 1664, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.48, accept rate: 0.49, npu graph: True, gen throughput (token/s): 41.54, #queue-req: 0

\\\[2026-12-19 06:41:14 TP0] Decode batch, #running-req: 1, #full token: 1792, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.12, accept rate: 0.38, npu graph: True, gen throughput (token/s): 35.76, #queue-req: 0

\\\[2026-12-19 06:41:16 TP0] Decode batch, #running-req: 1, #full token: 1792, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.08, accept rate: 0.36, npu graph: True, gen throughput (token/s): 34.94, #queue-req: 0

\\\[2026-12-19 06:41:18 TP0] Decode batch, #running-req: 1, #full token: 1920, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.17, accept rate: 0.39, npu graph: True, gen throughput (token/s): 36.66, #queue-req: 0

\\\[2026-12-19 06:41:21 TP0] Decode batch, #running-req: 1, #full token: 2048, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 2.50, accept rate: 0.50, npu graph: True, gen throughput (token/s): 41.97, #queue-req: 0

\\\[2026-12-19 06:41:23 TP0] Decode batch, #running-req: 1, #full token: 2176, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 2.60, accept rate: 0.53, npu graph: True, gen throughput (token/s): 43.50, #queue-req: 0

\\\[2026-12-19 06:41:25 TP0] Decode batch, #running-req: 1, #full token: 2176, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 1.95, accept rate: 0.32, npu graph: True, gen throughput (token/s): 32.61, #queue-req: 0

\\\[2026-12-19 06:41:28 TP0] Decode batch, #running-req: 1, #full token: 2304, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 1.98, accept rate: 0.33, npu graph: True, gen throughput (token/s): 33.07, #queue-req: 0

\\\[2026-12-19 06:41:30 TP0] Decode batch, #running-req: 1, #full token: 2432, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 2.75, accept rate: 0.58, npu graph: True, gen throughput (token/s): 46.02, #queue-req: 0

\\\[2026-12-19 06:41:33 TP0] Decode batch, #running-req: 1, #full token: 2560, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 3.17, accept rate: 0.72, npu graph: True, gen throughput (token/s): 53.11, #queue-req: 0

\\\[2026-12-19 06:41:35 TP0] Decode batch, #running-req: 1, #full token: 2688, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 3.15, accept rate: 0.72, npu graph: True, gen throughput (token/s): 52.63, #queue-req: 0

```

输出结果

```JSON
{"id":"400a0850075a406dad28c9e2e3ae8b1d","object":"chat.completion","created":1797662497,"model":"qwen3\\\_8","choices":\\\[{"index":0,"message":{"role":"assistant","content":"用户用中文询问“简单讲述一下华为昇腾910B2这个算力，他的算力是多少，HBM大小，L2 Cache大小参数”。需要用中文回答。需要提供昇腾910B2的算力、HBM容量、L2 Cache大小。需要先确认参数。昇腾910系列：Ascend 910, 910B, 910B1, 910B2? 华为未完全公开详细规格，可能存在不同子型号。我需要谨慎，说明官方公开有限，常见规格可能来自行业资料。昇腾910B通常 FP16 约320 TFLOPS? H100 SXM FP16 dense 989 TFLOPS (sparse 1979), H100 NVL 669? 910B1 可能 FP16 376 TFLOPS? 910B2? 我看到过 Ascend 910B2 参数：FP16 256 TFLOPS? BF16? FP32 128? INT8 512 TOPS? HBM 32GB? HBM2e 64GB? L2 Cache? 华为 Atlas 800T A2 8卡 910B。910B1: 64GB HBM2e, 320 TFLOPS FP16? 910B2: 48GB? 32GB? 我需要避免编造。可以表述：公开资料不统一/非官方完整，常见口径。查记忆：华为 Ascend 910B：2023/2024，对标H100，支持CANN，AI Core 128 cores? 910B 有 HBM2e 64GB? 带宽 1.6TB/s? 910B1 和 910B2 是不同功耗/频率/显存？有说法：910B1: 64GB HBM, 320 TFLOPS FP16; 910B2: 48GB HBM, 256 TFLOPS FP16? 910B3? 32GB? 不确定。\\\\n\\\\n让我回忆公开报道：华为 Atlas 800T A2 服务器搭载 8 个 Ascend 910B，单卡 FP16 算力 320 TFLOPS，HBM 容量 64GB，内存带宽 1.6TB/s？ 有些文章说 Atlas 800T A2: 8x Ascend 910B, FP16 2.56 PFLOPS, HBM 512GB (8\\\*64), HCCS 64GB/s? 单卡 64GB。另有 910B2? 可能是 48GB? \\\\n\\\\n搜索记忆：国产算力：昇腾910B1 320TFLOPS FP16, 64GB HBM; 910B2 310TFLOPS? 48GB? 910B3 260TFLOPS? 48GB? 寒武纪 MLU590 128GB? 海光 DCU。有说 910B2: FP16 256 TFLOPS, HBM 32GB, L2 32MB? 昇腾910 (初代) 有 16GB HBM2? L2 cache 32MB? \\\\n\\\\n问题明确“华为昇腾910B2这个算力，他的算力是多少，HBM大小，L2 Cache大小参数”。用户可能期望具体参数。我需要尽量给“常见参数”，并提示不同批次/官方未完全披露。可以列：\\\\n- 算力：FP16/BF16 约 256\\\~320 TFLOPS（不同来源；910B2常见口径约 256 TFLOPS FP16 / 512 TOPS INT8；若按 910B1/标准 910B 可能 320 TFLOPS）。\\\\n- HBM：常见为 48GB 或 32GB？ 哪个更可信？\\\\n\\\\n需要确定 910B2 HBM。华为昇腾910B2：我回忆看过的表格：\\\\nAscend 910B1: 64GB HBM2E, 1.6TB/s, FP16 320 TFLOPS, TDP 350W?\\\\nAscend 910B2: 48GB HBM2E, 1.6TB/s? FP16 310? TDP 300W?\\\\nAscend 910B3: 32GB HBM2E, 1.0TB/s? FP16 260? TDP 250W?\\\\n或者 910B2 是 64GB 但 256W? \\\\n\\\\n另一些资料：昇腾910B2 是 48GB HBM，带宽 1.4TB/s，FP16 256 TFLOPS。910B1 64GB，FP16 320，带宽 1.6TB/s。910B3 32GB，256TF? 不确定。\\\\n\\\\nL2 Cache: 华为达芬奇架构，AI Core 有 Cube Unit? 910 初代每核？ L2 cache 可能 32MB。昇腾910B可能 L2 32MB? 达芬奇310 有 1MB L2? 910 有 2MB? 需要谨慎。华为公开资料中 910B 可能 “L2 Cache 32MB” 或 “64MB”。 \\\\n\\\\nAscend 910 (2019) spec: 16 cores? each core 16x16x16 cube? 256TOPS INT8, 32 TFLOPS FP16. HBM 32GB? L2? 华为 Atlas 800: 8x910, 32GB HBM per chip? Actually Atlas 800 Training: 8\\\* Ascend 910, FP16 256 TFLOPS, 8\\\*16GB? 910 HBM 16GB? 后来 910B 64GB. \\\\n\\\\nL2 Cache for 910B: could be 32MB per chip. Some GPU/Accelerator have 32MB L2. NVIDIA H100 SXM has 50MB L2. A100 40MB. 910B maybe 32MB. \\\\n\\\\n我应该回答“简单讲述”，不要过长。给出表格：指标、参数（常见公开/行业口径）、备注。强调：华为对910B2细分规格未完整公开，不同渠道数字略有差异，采购以官方配置为准。\\\\n\\\\n如果用户只想要直接参数，可以给“通常口径：FP16/BF16 约256 TFLOPS，INT8 约512 TOPS；HBM 48GB（也有64GB版本/批次，需确认）；L2 Cache 32MB（公开资料常见值，未官方统一披露）”。\\\\n\\\\n但需要不要误导。可以写：\\\\n“如果你说的是常见数据中心版昇腾 910B2，行业内较常见的参数口径为：\\\\n- 算力：FP16/BF16 约 256 TFLOPS（稠密），INT8 约 512 TOPS；部分资料把 910B 系列标到 320 TFLOPS，通常对应 910B1/满配或不同批次。\\\\n- HBM：约 48GB HBM2e（部分同系列型号有 64GB；910B2 常见为 48GB，需以具体型号/供货版本为准）。\\\\n- L2 Cache：约 32MB（公开资料常见，非官方逐芯片公开参数）。\\\\n”\\\\n\\\\n是否应该包含 FP32? 可能 128 TFLOPS? 用户只问算力。可说一般看 FP16/BF16。\\\\n\\\\n我也可以提供“若按910B1/通用910B：320 TFLOPS, 64GB HBM”。但问题910B2。可对比：910B1=64GB 320; 910B2=48GB 256? 如果不确定，说“常见渠道”。 \\\\n\\\\n需要最终中文。\\\\n\\\\n需要避免声称确定官方。可以建议核实华为官网/销售规格书。 \\\\n\\\\nLet's craft concise but thorough. Include note: 910B2 是 910B 的子型号，公开信息有限，很多数字来自集成商/媒体/行业评测，非统一官方白皮书。 \\\\n\\\\nMaybe L2 Cache: 如果错误，风险。 Can say “通常资料提到 L2/统一缓存约 32MB 量级；若你们做容量规划，建议以华为规格书为准。” Good.\\\\n\\\\nNeed maybe mention HBM bandwidth? Not asked, but could add optional: 常见 HBM2e 带宽约 1.2\\\~1.6TB/s. But user only asked parameters. Could include “HBM2e”。\\\\n\\\\nLet's final.\\\\n</think>\\\\n\\\\n简单说：\\\*\\\*华为昇腾 910B2 属于 910B 系列训练/推理加速卡的子型号\\\*\\\*。华为对 910B1/910B2 等细分版本的完整规格公开得不太统一，所以不同渠道会有差异。比较常见的行业口径大致如下：\\\\n\\\\n| 参数 | 常见公开/行业口径 | 说明 |\\\\n|---|---:|---|\\\\n| \\\*\\\*算力\\\*\\\* | \\\*\\\*FP16/BF16 约 256 TFLOPS\\\*\\\*；INT8 约 \\\*\\\*512 TOPS\\\*\\\* | 通常看 FP16/BF16 稠密算力。部分资料会把 910B 系列标到 \\\*\\\*320 TFLOPS\\\*\\\*，但一般更常对应 \\\*\\\*910B1/满配 910B\\\*\\\* 或不同批次。 |\\\\n| \\\*\\\*HBM 容量\\\*\\\* | \\\*\\\*约 48GB HBM2e\\\*\\\* | 910B 系列里有 64GB 版本，910B2 常见说法是 48GB；具体以供货型号/华为规格书为准。 |\\\\n| \\\*\\\*L2 Cache\\\*\\\* | \\\*\\\*约 32MB 量级\\\*\\\* | 公开资料常提到 L2/统一缓存约 32MB；非官方逐项公开参数，做容量规划建议核对正式规格书。 |\\\\n\\\\n可以简化记成：\\\\n\\\\n> \\\*\\\*昇腾 910B2：FP16/BF16 约 256 TFLOPS，HBM 常见 48GB，L2 Cache 常见 32MB。\\\*\\\*\\\\n\\\\n如果你要用于采购对比、建模或论文参数表，建议以华为官方/代理商提供的具体型号规格书为准，因为 \\\*\\\*910B1、910B2、不同功耗/频率批次\\\*\\\* 的数字可能会混在一起传播。","reasoning\\\_content":null},"logprobs":null,"finish\\\_reason":"stop","matched\\\_stop":248046}],"usage":{"prompt\\\_tokens":79,"total\\\_tokens":2637,"completion\\\_tokens":2558,"prompt\\\_tokens\\\_details":null,"reasoning\\\_tokens":0,"completion\\\_tokens\\\_details":null},"metadata":{"weight\\\_version":"default","weight\\\_versions":\\\[{"version":"default","start":0,"end":2558}]}}

```

### 精度测试

安装

```Bash
pip install evalscope
```

进行测试

```bash
evalscope eval \\\\

\&#x20;--model /workspace/shared\\\_assets/OssSGLangMeetup/model/Qwen3.8-27B \\\\

\&#x20;--api-url http://localhost:6688/v1 \\\\

\&#x20;--api-key EMPTY \\\\

\&#x20;--eval-type openai\\\_api \\\\

\&#x20;--datasets gsm8k \\\\

\&#x20;--limit 200

```

测试结果

```Bash
2026-12-19 06:50:36,871 - math\\\_verify.parser - WARNING: Timeout is disabled as parsing\\\_timeout is None or <= 0, you must provide                         the logic for timeout interuption yourself to prevent code getting stuck.

2026-12-19 06:50:36,996 - math\\\_verify.grader - WARNING: Timeout is disabled as timeout\\\_seconds is None or <= 0, you must provide                         the logic for timeout interuption yourself to prevent code getting stuck.

2026-12-19 06:51:15 - evalscope - INFO: Evaluating\\\[gsm8k]   6%| 13/200 \\\[Elapsed: 01:00 < Remaining: 09:40,  3.10s/it]          

2026-12-19 06:52:15 - evalscope - INFO: Evaluating\\\[gsm8k]  28%| 55/200 \\\[Elapsed: 02:00 < Remaining: 02:36,  1.08s/it]          

2026-12-19 06:53:15 - evalscope - INFO: Evaluating\\\[gsm8k]  48%| 97/200 \\\[Elapsed: 03:00 < Remaining: 03:33,  2.08s/it]          

2026-12-19 06:54:15 - evalscope - INFO: Evaluating\\\[gsm8k]  68%| 135/200 \\\[Elapsed: 04:00 < Remaining: 01:09,  1.08s/it]         

2026-12-19 06:55:16 - evalscope - INFO: Evaluating\\\[gsm8k]  88%| 176/200 \\\[Elapsed: 05:00 < Remaining: 00:30,  1.28s/it]         

2026-12-19 06:56:16 - evalscope - INFO: Evaluating\\\[gsm8k]  99%| 198/200 \\\[Elapsed: 06:00 < Remaining: 00:05,  2.53s/it]         

2026-12-19 06:57:16 - evalscope - INFO: Evaluating\\\[gsm8k] 100%| 199/200 \\\[Elapsed: 07:01 < Remaining: 00:13, 13.73s/it]         

2026-12-19 06:58:16 - evalscope - INFO: Evaluating\\\[gsm8k] 100%| 199/200 \\\[Elapsed: 08:01 < Remaining: 00:13, 13.73s/it]         

2026-12-19 06:59:16 - evalscope - INFO: Evaluating\\\[gsm8k] 100%| 199/200 \\\[Elapsed: 09:01 < Remaining: 00:13, 13.73s/it]         

2026-12-19 06:59:31 - evalscope - INFO: Evaluating\\\[gsm8k] 100%| 200/200 \\\[Elapsed: 09:15 < Remaining: 00:00, 35.04s/it]         

Evaluating\\\[gsm8k]: 100%|█████████████████████████████████████████████████████████████████████| 200/200 \\\[09:15<00:00,  2.78s/it]

2026-12-19 06:59:31 - evalscope - INFO: gsm8k: predictions complete, aggregating scores...                                     

2026-12-19 06:59:31 - evalscope - INFO: Aggregating scores for subset: main                                                    

2026-12-19 06:59:31 - evalscope - INFO: Generating report...                                                                   

2026-12-19 06:59:31 - evalscope - INFO:                                                                                        

gsm8k report table:

┌─────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐

│ Model       │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │

├─────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤

│ Qwen3.8-27B │ GSM8K     │ Accuracy ↑ │ main     │   200 │       198 │ 99%     │

└─────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘ 



2026-12-19 06:59:31 - evalscope - INFO: Dump report to: ./outputs/20261219\\\_065015/reports/Qwen3.8-27B/gsm8k.json               



2026-12-19 06:59:31 - evalscope - INFO:                                                                                        

gsm8k perf table:

Model        Dataset      Num  Avg Lat    Avg TTFT    Avg TPOT    Avg Thpt       Avg In    Avg Out

\\-----------  ---------  -----  ---------  ----------  ----------  -----------  --------  ---------

Qwen3.8-27B  GSM8K        200  14.214 s   —           —           40.21 tok/s       729        572



2026-12-19 06:59:31 - evalscope - INFO: Benchmark gsm8k evaluation finished.                                                   

2026-12-19 06:59:31 - evalscope - INFO: Running\\\[eval] 100%| 1/1 \\\[Elapsed: 09:15 < Remaining: 00:00, 556.00s/benchmark]         

Running\\\[eval]: 100%|█████████████████████████████████████████████████████████████████████| 1/1 \\\[09:15<00:00, 556.00s/benchmark]

2026-12-19 06:59:31 - evalscope - INFO: Overall report table: 

┌─────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐

│ Model       │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │

├─────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤

│ Qwen3.8-27B │ GSM8K     │ Accuracy ↑ │ main     │   200 │       198 │ 99%     │

└─────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘ 



2026-12-19 06:59:31 - evalscope - INFO: Overall perf table: 

Model        Dataset      Num  Avg Lat    Avg TTFT    Avg TPOT    Avg Thpt       Avg In    Avg Out

\\-----------  ---------  -----  ---------  ----------  ----------  -----------  --------  ---------

Qwen3.8-27B  GSM8K        200  14.214 s   —           —           40.21 tok/s       729        572 



2026-12-19 06:59:32 - evalscope - INFO: HTML report generated: /outputs/20261219\\\_065015/reports/report.html

2026-12-19 06:59:32 - evalscope - INFO: Finished evaluation for Qwen3.8-27B on \\\['gsm8k']

2026-12-19 06:59:32 - evalscope - INFO: Output directory: ./outputs/20261219\\\_065015

```

## 模型调优

### 部署命令

```Bash
# ============================================================

\\# Before running, update the following variables:

\\#   MODEL\\\_PATH: path to the model weights directory

\\# ============================================================



MODEL\\\_PATH=/tmp/models/Qwen3.8-27B



source /usr/local/Ascend/ascend-toolkit/set\\\_env.sh

source /usr/local/Ascend/nnal/atb/set\\\_env.sh



export ASCEND\\\_USE\\\_FIA=1

export GDN\\\_ATTN\\\_BACKEND\\\_TRITON=1

export GLOO\\\_SOCKET\\\_IFNAME=lo

export HCCL\\\_OP\\\_EXPANSION\\\_MODE=AIV

export HCCL\\\_SOCKET\\\_IFNAME=lo

export PYTORCH\\\_NPU\\\_ALLOC\\\_CONF=expandable\\\_segments:True

export SGLANG\\\_ENABLE\\\_OVERLAP\\\_PLAN\\\_STREAM=1

export SGLANG\\\_ENABLE\\\_SPEC\\\_V2=1

export SGLANG\\\_SET\\\_CPU\\\_AFFINITY=1

export STREAMS\\\_PER\\\_DEVICE=32



sglang serve \\\\

\&#x20;   --model-path $MODEL\\\_PATH \\\\

\&#x20;   --host 127.0.0.1 --port 6688 \\\\

\&#x20;   --served-model-name qwen3\\\_8 \\\\

\&#x20;   --nnodes 1 \\\\

\&#x20;   --attention-backend ascend \\\\

\&#x20;   --device npu \\\\

\&#x20;   --chunked-prefill-size 32768 \\\\

\&#x20;   --max-prefill-tokens 32768 \\\\

\&#x20;   --mamba-radix-cache-strategy extra\\\_buffer \\\\

\&#x20;   --trust-remote-code \\\\

\&#x20;   --max-running-requests 20 \\\\

\&#x20;   --max-mamba-cache-size 160 \\\\

\&#x20;   --mem-fraction-static 0.82 \\\\

\&#x20;   --cuda-graph-bs-decode 1 2 5 10 15 17 19 20 \\\\

\&#x20;   --dtype bfloat16 \\\\

\&#x20;   --mamba-ssm-dtype bfloat16 \\\\

\&#x20;   --speculative-algorithm NEXTN \\\\

\&#x20;   --speculative-num-steps 3 \\\\

\&#x20;   --speculative-eagle-topk 1 \\\\

\&#x20;   --speculative-num-draft-tokens 4 \\\\

\&#x20;   --reasoning-parser qwen3 \\\\

\&#x20;   --tool-call-parser qwen3\\\_coder \\\\

\&#x20;   --tp 2

```

### 性能测试

```Bash
unset http\\\_proxy https\\\_proxy all\\\_proxy HTTP\\\_PROXY HTTPS\\\_PROXY ALL\\\_PROXY



python3 -m sglang.benchmark.serving \\\\

\&#x20;   --dataset-name generated-shared-prefix \\\\

\&#x20;   --backend sglang \\\\

\&#x20;   --host 127.0.0.1 \\\\

\&#x20;   --port 6688 \\\\

\&#x20;   --gsp-num-groups 1 \\\\

\&#x20;   --gsp-prompts-per-group 20 \\\\

\&#x20;   --gsp-system-prompt-len 57600 \\\\

\&#x20;   --gsp-question-len 6400 \\\\

\&#x20;   --gsp-output-len 1000 \\\\

\&#x20;   --max-concurrency 20 \\\\

\&#x20;   --num-prompts 20 \\\\

\&#x20;   --request-rate inf

```

性能测试时资源占用情况

```Plain Text
+------------------------------------------------------------------------------------------------+

| npu-smi 25.5.2                   Version: 25.5.2                                               |

+---------------------------+---------------+----------------------------------------------------+

| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|

| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |

+===========================+===============+====================================================+

| 4     910B2               | OK            | 406.9       55                0    / 0             |

| 0                         | 0000:81:00.0  | 100         0    / 0          59692/ 65536         |

+===========================+===============+====================================================+

| 7     910B2               | OK            | 381.2       57                0    / 0             |

| 0                         | 0000:42:00.0  | 100         0    / 0          59582/ 65536         |

+===========================+===============+====================================================+

+---------------------------+---------------+----------------------------------------------------+

| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |

+===========================+===============+====================================================+

| 4       0                 | 34644         | sglang                   | 154                     |

| 4       0                 | 35126         | sglangschedul            | 56180                   |

+===========================+===============+====================================================+

| 7       0                 | 35127         | sglangschedul            | 56180                   |

+===========================+===============+====================================================+

```

测试结果

```
============ Serving Benchmark Result ============

Backend:                                 sglang    

Traffic request rate:                    inf       

Max request concurrency:                 20        

Successful requests:                     20        

Benchmark duration (s):                  100.29    

Total input tokens:                      1313724   

Total input text tokens:                 1313724   

Total generated tokens:                  20000     

Total generated tokens (retokenized):    17484     

Request throughput (req/s):              0.20      

Input token throughput (tok/s):          13099.18  

Output token throughput (tok/s):         199.42    

Peak output token throughput (tok/s):    746.00    

Peak concurrent requests:                20        

Total token throughput (tok/s):          13298.60  

Concurrency:                             18.72     

Accept length:                           3.56      

\\----------------End-to-End Latency----------------

Mean E2E Latency (ms):                   93858.66  

Median E2E Latency (ms):                 92308.35  

P90 E2E Latency (ms):                    98940.31  

P95 E2E Latency (ms):                    99651.05  

P99 E2E Latency (ms):                    100101.91 

\\---------------Time to First Token----------------

Mean TTFT (ms):                          42181.75  

Median TTFT (ms):                        48377.70  

P90 TTFT (ms):                           48419.27  

P95 TTFT (ms):                           48426.49  

P99 TTFT (ms):                           48429.40  

\\-----Time per Output Token (excl. 1st token)------

Mean TPOT (ms):                          51.73     

Median TPOT (ms):                        45.80     

P90 TPOT (ms):                           65.84     

P95 TPOT (ms):                           73.41     

P99 TPOT (ms):                           80.77     

\\---------------Inter-Token Latency----------------

Mean ITL (ms):                           51.78     

Median ITL (ms):                         25.47     

P90 ITL (ms):                            34.03     

P95 ITL (ms):                            55.86     

P99 ITL (ms):                            741.97    

Max ITL (ms):                            37082.54  

==================================================

```

## 最佳性能

### 部署命令

```Bash
# ============================================================

\\# 回退版：保留投机解码，去掉 Attention DP / Prefill Delayer

\\# 说明：当前 SGLang 版本在 NPU 上 DP + EAGLE draft graph runner 有崩溃 bug

\\# ============================================================



MODEL\\\_PATH=/tmp/models/Qwen3.8-27B



source /usr/local/Ascend/ascend-toolkit/set\\\_env.sh

source /usr/local/Ascend/nnal/atb/set\\\_env.sh



export ASCEND\\\_USE\\\_FIA=1

export GDN\\\_ATTN\\\_BACKEND\\\_TRITON=1

export GLOO\\\_SOCKET\\\_IFNAME=lo

export HCCL\\\_OP\\\_EXPANSION\\\_MODE=AIV

export HCCL\\\_SOCKET\\\_IFNAME=lo

export PYTORCH\\\_NPU\\\_ALLOC\\\_CONF=expandable\\\_segments:True

export SGLANG\\\_ENABLE\\\_OVERLAP\\\_PLAN\\\_STREAM=1

export SGLANG\\\_ENABLE\\\_SPEC\\\_V2=1

export SGLANG\\\_SET\\\_CPU\\\_AFFINITY=1

export STREAMS\\\_PER\\\_DEVICE=32

export TASK\\\_QUEUE\\\_ENABLE=1



sglang serve \\\\

\&#x20;   --model-path $MODEL\\\_PATH \\\\

\&#x20;   --host 127.0.0.1 --port 6688 \\\\

\&#x20;   --served-model-name qwen3\\\_8 \\\\

\&#x20;   --nnodes 1 \\\\

\&#x20;   --attention-backend ascend \\\\

\&#x20;   --device npu \\\\

\&#x20;   --tp 2 \\\\

\&#x20;   --chunked-prefill-size 32768 \\\\

\&#x20;   --max-prefill-tokens 32768 \\\\

\&#x20;   --mamba-radix-cache-strategy extra\\\_buffer\\\_lazy \\\\

\&#x20;   --trust-remote-code \\\\

\&#x20;   --max-running-requests 32 \\\\

\&#x20;   --max-mamba-cache-size 160 \\\\

\&#x20;   --mem-fraction-static 0.85 \\\\

\&#x20;   --cuda-graph-bs-decode 1 2 5 10 15 20 25 30 32 \\\\

\&#x20;   --dtype bfloat16 \\\\

\&#x20;   --mamba-ssm-dtype bfloat16 \\\\

\&#x20;   --speculative-algorithm NEXTN \\\\

\&#x20;   --speculative-num-steps 3 \\\\

\&#x20;   --speculative-eagle-topk 1 \\\\

\&#x20;   --speculative-num-draft-tokens 4 \\\\

\&#x20;   --reasoning-parser qwen3 \\\\

\&#x20;   --tool-call-parser qwen3\\\_coder

```

### 性能测试

```Bash
unset http\\\_proxy https\\\_proxy all\\\_proxy HTTP\\\_PROXY HTTPS\\\_PROXY ALL\\\_PROXY



python3 -m sglang.benchmark.serving \\\\

\&#x20;   --dataset-name generated-shared-prefix \\\\

\&#x20;   --backend sglang \\\\

\&#x20;   --host 127.0.0.1 \\\\

\&#x20;   --port 6688 \\\\

\&#x20;   --gsp-num-groups 1 \\\\

\&#x20;   --gsp-prompts-per-group 20 \\\\

\&#x20;   --gsp-system-prompt-len 57600 \\\\

\&#x20;   --gsp-question-len 6400 \\\\

\&#x20;   --gsp-output-len 1000 \\\\

\&#x20;   --max-concurrency 20 \\\\

\&#x20;   --num-prompts 20 \\\\

\&#x20;   --request-rate inf

```

测试结果

```
============ Serving Benchmark Result ============

Backend:                                 sglang    

Traffic request rate:                    inf       

Max request concurrency:                 20        

Successful requests:                     20        

Benchmark duration (s):                  75.42     

Total input tokens:                      1313724   

Total input text tokens:                 1313724   

Total generated tokens:                  20000     

Total generated tokens (retokenized):    17488     

Request throughput (req/s):              0.27      

Input token throughput (tok/s):          17418.92  

Output token throughput (tok/s):         265.18    

Peak output token throughput (tok/s):    754.00    

Peak concurrent requests:                20        

Total token throughput (tok/s):          17684.11  

Concurrency:                             18.29     

Accept length:                           3.56      

\\----------------End-to-End Latency----------------

Mean E2E Latency (ms):                   68986.14  

Median E2E Latency (ms):                 67447.98  

P90 E2E Latency (ms):                    74165.70  

P95 E2E Latency (ms):                    74635.67  

P99 E2E Latency (ms):                    75209.81  

\\---------------Time to First Token----------------

Mean TTFT (ms):                          36519.83  

Median TTFT (ms):                        41590.61  

P90 TTFT (ms):                           41632.37  

P95 TTFT (ms):                           41639.44  

P99 TTFT (ms):                           41642.30  

\\-----Time per Output Token (excl. 1st token)------

Mean TPOT (ms):                          32.50     

Median TPOT (ms):                        27.49     

P90 TPOT (ms):                           43.97     

P95 TPOT (ms):                           51.58     

P99 TPOT (ms):                           59.60     

\\---------------Inter-Token Latency----------------

Mean ITL (ms):                           32.53     

Median ITL (ms):                         25.54     

P90 ITL (ms):                            26.92     

P95 ITL (ms):                            34.38     

P99 ITL (ms):                            102.15    

Max ITL (ms):                            33316.03  

==================================================

```

### 优化报告

#### 本次优化变更

|项目|原始|优化后|目的|
|-|-|-|-|
|max-running-requests|20|32|扩大 Decode batch|
|cuda-graph-bs-decode|1 2 5 10 15 17 19 20|1 2 5 10 15 20 25 30 32|扩展 NPU Graph 覆盖|
|mamba-radix-cache-strategy|extra\_buffer|extra\_buffer\_lazy|节省 Mamba 状态内存|
|mem-fraction-static|0.82|0.85|扩大 KV Cache|
|TASK\_QUEUE\_ENABLE|未显式|1|混合节点 + NPU Graph 安全值|
|attn-dp-size|—|去掉|规避 NPU DP + EAGLE draft graph 崩溃|
|enable-prefill-delayer|—|去掉|无 DP 时收益有限|

#### 结果对比

|指标|基线|优化后|变化|
|-|-|-|-|
|Mean TPOT (ms)|51.73|**32.50**|**-37.2%**|
|Median TPOT (ms)|45.80|**27.49**|**-40.0%**|
|P90 TPOT (ms)|65.84|43.97|-33.2%|
|P95 TPOT (ms)|73.41|51.58|-29.7%|
|P99 TPOT (ms)|80.77|59.60|-26.2%|
|P99 ITL (ms)|741.97|**102.15**|**-86.2%**|
|Max ITL (ms)|37082.54|33316.03|-10.2%|
|Mean TTFT (ms)|42181.75|36519.83|-13.4%|
|Median TTFT (ms)|48377.70|41590.61|-14.0%|
|Accept length|3.56|3.56|持平|
|Mean E2E (ms)|93858.66|68986.14|-26.5%|
|Benchmark duration (s)|100.29|75.42|-24.8%|
|Output throughput (tok/s)|199.42|265.18|**+33.0%**|
|Total throughput (tok/s)|13298.60|17684.11|+33.0%|
|请求成功率|20/20|20/20|保持|

#### 结论

* **TPOT 显著改善**：Mean 51.73 → 32.50 ms（-37.2%），Median 45.80 → 27.49 ms（-40.0%）。
* **长尾延迟大幅收敛**：P99 ITL 741.97 → 102.15 ms（-86.2%），Prefill 对 Decode 的干扰明显缓解。
* **吞吐提升**：Output/Total 吞吐均 +33%，benchmark 时长缩短 24.8%。
* **投机解码收益稳定**：Accept length 维持 3.56，未因配置变更退化。
* **仍未达 20ms 目标**：Mean TPOT 32.50 ms，距 20 ms 还有约 38% 空间。

#### 残留问题

* **Max ITL 仍高达 33.3s**：说明仍有长 Prefill 阻塞 Decode。启动日志显示 KV pool 仅 39552 tokens，**单请求 64000 tokens 放不下**，共享前缀无法完整缓存，长请求被拒绝或截断。
* **P99 TPOT 59.60 ms** 明显高于 Median 27.49 ms，长尾仍受 Prefill 突发影响。
* `- max\\\_running\\\_requests` 日志中被自动降为 16，需确认实际生效值。

