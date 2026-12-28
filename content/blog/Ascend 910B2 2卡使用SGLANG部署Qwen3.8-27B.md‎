# 环境信息

Python：3.12

CANN版本：CANN 9.2.1

Torch：2.10.0+cpu

TorchNPU：2.10.0.post6

SGLang：0.5.23+npu

sgl_kernel_npu：2026.9.0

# 环境配置

## 安装CANN

```Bash
# Ascend-cann为驱动、Toolkit合一包
wget https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann_9.2.1_linux-aarch64.run
bash ./Ascend-cann_9.2.1_linux-aarch64.run --install

wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-910b-ops_9.2.1_linux-aarch64.run
bash ./Ascend-cann-910b-ops_9.2.1_linux-aarch64.run --install

# 配置Toolkit环境变量（如下命令以root用户为例，请以实际安装路径为准）
source /usr/local/Ascend/cann/set_env.sh

wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-nnal_9.2.1_linux-aarch64.run
bash ./Ascend-cann-nnal_9.2.1_linux-aarch64.run --install

# 配置NNAL包ATB加速库环境变量（如下命令以root用户为例，请以实际安装路径为准）
source /usr/local/Ascend/nnal/atb/set_env.sh
```

## 安装Pytorch

```Bash
pip install torch==2.10 torchvision torchaudio==2.10 --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.10.post7
```

## 安装Triton-Ascend

```Bash
pip install triton-ascend==3.2.2 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

## 安装MemFabric

```Bash
pip install memfabric-hybrid==1.2.1
mfcli kernel install --soc-version A2
pip install memfabric-zbal==1.3.1
pip install memcache_hybrid==1.2.1
```

## 安装SGL-Kernel

```Bash
git clone https://github.com/sgl-project/sgl-kernel-npu -b 2026.9.0.post9 --depth 1
cd sgl-kernel-npu
# 安装SGL-Kernel
bash build.sh -a kernels
pip install output/sgl_kernel_npu-*
cd ..
```

## 从源码安装 SGLang

```Bash
git clone https://github.com/sgl-project/sglang.git -b v0.5.23 --depth 1
cd sglang
mv python/pyproject_npu.toml python/pyproject.toml
pip install -e python[all_npu]
cd ..
```

# Qwen3.8-27B

## 模型下载

```Bash
pip install modelscope
modelscope download --model Qwen/Qwen3.8-27B --local_dir ./models/Qwen3.8-27B
```

## 部署模型

### 部署命令

```Bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export STREAMS_PER_DEVICE=32
export HCCL_BUFFSIZE=500
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

MODEL_PATH=/tmp/models/Qwen3.8-27B

NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"

sglang serve \
    --model-path ${MODEL_PATH} \
    --served-model-name qwen3_8 \
    --attention-backend ascend --device npu \
    --chunked-prefill-size -1 --max-prefill-tokens 16384 \
    --trust-remote-code \
    --host 127.0.0.1 --port 6688 \
    --mem-fraction-static 0.85 \
    --max-running-requests 64 \
    --dtype bfloat16 --mamba-ssm-dtype bfloat16 \
    --enable-multimodal --mm-attention-backend ascend_attn \
    --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
    --attn-dp-size 1 --enable-dp-lm-head \
    --cuda-graph-bs-decode 8 12 16 20 24 32 \
    --tp 2
```

部署完成的信息

```Text
[2026-12-19 06:39:10] Skipping automatic detection for serve backend 'diffusion': Failed to import diffusers.pipelines.pipeline_utils because of the following error (look up to see its traceback):
Failed to import diffusers.models.autoencoders.autoencoder_kl because of the following error (look up to see its traceback):
Failed to import diffusers.loaders.peft because of the following error (look up to see its traceback):
cannot import name 'HybridCache' from 'transformers' (/usr/local/python3.12.13/lib/python3.12/site-packages/transformers/__init__.py)
[2026-12-19 06:39:15] server_args={'model_path': '/tmp/models/Qwen3.8-27B', 'tokenizer_path': '/tmp/models/Qwen3.8-27B', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': True, 'context_length': None, 'is_embedding': False, 'enable_multimodal': True, 'revision': None, 'model_impl': 'auto', 'model_config_parser': 'auto', 'json_model_override_args': '{}', 'dtype': 'bfloat16', 'quantization': None, 'quantization_param_path': None, 'kv_cache_dtype': 'auto', 'enable_fp32_lm_head': False, 'modelopt_quant': None, 'modelopt_checkpoint_restore_path': None, 'modelopt_checkpoint_save_path': None, 'modelopt_export_path': None, 'quantize_and_serve': False, 'rl_quant_profile': None, 'enable_tf32_matmul': False, 'mem_fraction_static': 0.85, 'max_running_requests': 64, 'max_queued_requests': None, 'max_total_tokens': None, 'chunked_prefill_size': -1, 'prefill_decode_interval': 0, 'enable_dynamic_chunking': False, 'max_prefill_tokens': 16384, 'prefill_max_requests': None, 'schedule_policy': 'fcfs', 'enable_priority_scheduling': False, 'disable_priority_preemption': False, 'default_priority_value': None, 'abort_on_priority_when_disabled': False, 'schedule_low_priority_values_first': False, 'priority_scheduling_preemption_threshold': 10, 'retraction_policy': 'length', 'schedule_conservativeness': 1.0, 'page_size': 128, 'c128_page_size': 16, 'swa_full_tokens_ratio': 0.8, 'disable_hybrid_swa_memory': False, 'radix_eviction_policy': 'lru', 'radix_eviction_policy_config': None, 'prefill_only_disable_kv_cache': False, 'disable_radix_cache': False, 'enable_page_major_kv_layout': False, 'enable_unified_memory': False, 'disable_chunked_prefix_cache': False, 'disable_overlap_schedule': False, 'num_continuous_decode_steps': 1, 'scheduler_recv_interval': 1, 'enable_mixed_chunk': False, 'nccl_port': None, 'dist_timeout': None, 'dist_init_addr': None, 'gated_launch_port': None, 'nnodes': 1, 'node_rank': 0, 'tp_size': 2, 'dcp_size': 1, 'pp_size': 1, 'pp_max_micro_batch_size': None, 'pp_async_batch_depth': 0, 'dp_size': 1, 'attn_dp_size': 1, 'load_balance_method': 'round_robin', 'attn_cp_size': 1, 'moe_dp_size': 1, 'dwdp_size': 1, 'dcp_comm_backend': 'ag_rs', 'dcp_replicate_q_proj': None, 'enable_prefill_cp': False, 'cp_strategy': None, 'enable_dsa_cache_layer_split': False, 'enable_cp_decode_attn_tp': False, 'enable_kv_cache_sharding': False, 'enable_dp_attention': False, 'enable_dp_attention_local_control_broadcast': False, 'enable_dp_lm_head': False, 'enable_tp_lm_head_all_to_all': False, 'enable_attn_tp_input_scattered': False, 'enable_shared_experts_attn_tp': False, 'shared_experts_tp_size': None, 'enable_dense_mlp_attn_tp': False, 'enable_layernorm_sp': False, 'disable_attn_tp_gather': False, 'enable_p2p_check': False, 'device': 'npu', 'base_gpu_id': 0, 'gpu_id_step': 1, 'random_seed': 53879202, 'mlx_enable_sampling': False, 'watchdog_timeout': 300, 'soft_watchdog_timeout': None, 'sleep_on_idle': False, 'use_ray': False, 'custom_sigquit_handler': None, 'numa_node': None, 'gc_threshold': None, 'host': '127.0.0.1', 'port': 6688, 'fastapi_root_path': '', 'smg_grpc_mode': False, 'grpc_mode': False, 'grpc_port': None, 'grpc_worker_threads': 4, 'sidecar': None, 'sidecar_args': None, 'skip_server_warmup': False, 'warmups': None, 'enable_http2': False, 'http2_max_concurrent_streams': 200, 'http2_initial_connection_window_size': 1048576, 'ssl_keyfile': None, 'ssl_certfile': None, 'ssl_ca_certs': None, 'ssl_keyfile_password': None, 'enable_ssl_refresh': False, 'api_key': None, 'admin_api_key': None, 'served_model_name': 'qwen3_8', 'weight_version': 'default', 'chat_template': None, 'trust_request_chat_template': False, 'hf_chat_template_name': None, 'completion_template': None, 'file_storage_path': None, 'enable_cache_report': False, 'return_input_ids': False, 'return_output_ids': False, 'reasoning_parser': None, 'default_chat_template_kwargs': None, 'strip_thinking_cache': False, 'enable_strict_thinking': False, 'tool_call_parser': None, 'tool_server': None, 'sampling_defaults': 'model', 'asr_max_buffer_seconds': 60, 'asr_max_concurrent_sessions': 32, 'preferred_sampling_params': None, 'allow_auto_truncate': False, 'stream_interval': 1, 'batch_notify_size': 16, 'stream_response_default_include_usage': False, 'incremental_streaming_output': False, 'enable_streaming_session': False, 'enable_session_radix_cache': False, 'log_level': 'info', 'log_level_http': None, 'log_requests': False, 'log_requests_level': 2, 'log_requests_format': 'text', 'log_requests_target': None, 'uvicorn_access_log_exclude_prefixes': [], 'crash_dump_folder': None, 'show_time_cost': False, 'enable_metrics': False, 'smg_http_sidecar_port': None, 'enable_mfu_metrics': False, 'enable_metrics_for_all_schedulers': False, 'load_snapshot_publish_interval': 15, 'tokenizer_metrics_custom_labels_header': 'x-custom-labels', 'tokenizer_metrics_allowed_custom_labels': None, 'extra_metric_labels': None, 'bucket_time_to_first_token': None, 'bucket_inter_token_latency': None, 'bucket_e2e_request_latency': None, 'prompt_tokens_buckets': None, 'generation_tokens_buckets': None, 'gc_warning_threshold_secs': 0.0, 'decode_log_interval': 40, 'enable_request_time_stats_logging': False, 'kv_events_config': None, 'load_publish_endpoint': None, 'enable_forward_pass_metrics': False, 'forward_pass_metrics_worker_id': '', 'forward_pass_metrics_ipc_name': None, 'enable_trace': False, 'trace_modules': 'request', 'otlp_traces_endpoint': 'localhost:4317', 'export_metrics_to_file': False, 'export_metrics_to_file_dir': None, 'stat_loggers': None, 'constrained_json_whitespace_pattern': None, 'constrained_json_disable_any_whitespace': False, 'constrained_json_max_whitespace_cnt': None, 'attention_backend': 'ascend', 'decode_attention_backend': 'ascend', 'enable_lean_attention': None, 'prefill_attention_backend': 'ascend', 'sampling_backend': 'pytorch', 'grammar_backend': 'xgrammar', 'radix_cache_backend': None, 'mm_attention_backend': 'ascend_attn', 'fp8_gemm_runner_backend': 'auto', 'fp4_gemm_runner_backend': 'auto', 'bf16_gemm_backend': 'auto', 'dsa_prefill_backend': None, 'dsv4_prefill_backend': 'auto', 'dsa_decode_backend': None, 'dsa_paged_mqa_logits_backend': 'auto', 'dsa_topk_backend': 'sgl-kernel', 'disable_flashinfer_autotune': False, 'flashinfer_autotune_skip_ops': None, 'mamba_backend': 'triton', 'cuda_graph_config': {'decode': {'backend': 'full', 'max_bs': 32, 'bs': [8, 12, 16, 20, 24, 32], 'tc_compiler': 'eager', 'max_context_size': None, 'full_prefill_max_req': None, 'full_prefill_prefix_chunk_tokens': None, 'max_seq_len': None}, 'prefill': {'backend': 'disabled', 'max_bs': -1, 'bs': [], 'tc_compiler': 'eager', 'max_context_size': None, 'full_prefill_max_req': None, 'full_prefill_prefix_chunk_tokens': None, 'max_seq_len': None}}, 'cuda_graph_backend_decode': None, 'cuda_graph_backend_prefill': None, 'cuda_graph_max_bs_decode': None, 'cuda_graph_max_bs_prefill': None, 'cuda_graph_bs_decode': [8, 12, 16, 20, 24, 32], 'cuda_graph_bs_prefill': None, 'cuda_graph_prefill_max_context': None, 'disable_prefill_cuda_graph': False, 'disable_decode_cuda_graph': False, 'disable_cuda_graph': False, 'disable_cuda_graph_padding': False, 'enable_profile_cuda_graph': False, 'enable_cudagraph_gc': False, 'debug_cuda_graph': False, 'enable_layerwise_nvtx_marker': False, 'enable_nccl_nvls': False, 'enable_symm_mem': False, 'triton_attention_reduce_in_fp32': False, 'triton_attention_num_kv_splits': 8, 'triton_attention_split_tile_size': None, 'flashinfer_mla_disable_ragged': False, 'enable_fused_qk_norm_rope': None, 'enable_precise_embedding_interpolation': False, 'enable_fused_moe_sum_all_reduce': False, 'enable_deepseek_v4_fp4_indexer': False, 'disable_custom_all_reduce': True, 'enable_mscclpp': False, 'enable_torch_symm_mem': False, 'enable_scattered_sconv': False, 'pre_warm_nccl': False, 'boundary_reduction': 'rs+rsv', 'enable_quant_communications': False, 'enable_flashinfer_allreduce_fusion': False, 'enforce_disable_flashinfer_allreduce_fusion': False, 'flashinfer_allreduce_fusion_backend': None, 'enable_aiter_allreduce_fusion': False, 'enable_torch_compile': False, 'enable_torch_compile_debug_mode': False, 'torch_compile_max_bs': 32, 'speculative_algorithm': 'EAGLE', 'uno_lora_path': None, 'speculative_draft_model_path': None, 'speculative_draft_model_revision': None, 'speculative_draft_load_format': None, 'speculative_num_steps': 3, 'speculative_eagle_topk': 1, 'speculative_num_draft_tokens': 4, 'speculative_dflash_block_size': None, 'speculative_dspark_block_size': None, 'speculative_dspark_sps_table_path': None, 'speculative_dspark_confidence_sts_path': None, 'speculative_dspark_align_verify_tokens_to_graph_tier': False, 'speculative_accept_threshold_single': 1.0, 'speculative_accept_threshold_acc': 1.0, 'speculative_use_rejection_sampling': False, 'speculative_token_map': None, 'speculative_attention_mode': 'prefill', 'speculative_draft_attention_backend': None, 'speculative_dsa_topk_backend': 'sgl-kernel', 'speculative_draft_kv_cache_dtype': None, 'speculative_draft_window_size': None, 'speculative_moe_runner_backend': 'auto', 'speculative_moe_a2a_backend': None, 'speculative_enable_w4a4_mxfp4_megamoe': None, 'speculative_draft_model_quantization': None, '_speculative_draft_quantization_explicitly_set': False, 'enable_multi_layer_eagle': False, 'speculative_adaptive': False, 'speculative_adaptive_config': None, 'decoupled_spec_bind_endpoint': None, 'decoupled_spec_connect_endpoints': None, 'decoupled_spec_rank': None, 'decoupled_spec_role': 'null', 'spec_trace_dir': None, 'speculative_ngram_min_bfs_breadth': 1, 'speculative_ngram_max_bfs_breadth': 10, 'speculative_ngram_match_type': 'BFS', 'speculative_ngram_max_trie_depth': 18, 'speculative_ngram_capacity': 10000000, 'speculative_ngram_external_corpus_path': None, 'speculative_ngram_external_sam_budget': 0, 'speculative_ngram_external_corpus_max_tokens': 10000000, 'ep_size': 1, 'moe_a2a_backend': 'none', 'enable_w4a4_mxfp4_megamoe': False, 'deepep_v2_mode': 'direct', 'moe_runner_backend': 'auto', 'flashinfer_mxfp4_moe_precision': 'default', 'deepep_mode': 'auto', 'fuseep_mode': 2, 'deepep_dispatcher_output_dtype': 'auto', 'ep_num_redundant_experts': 0, 'ep_dispatch_algorithm': None, 'init_expert_location': 'trivial', 'enable_eplb': False, 'eplb_algorithm': 'auto', 'eplb_rebalance_num_iterations': 1000, 'eplb_rebalance_layers_per_chunk': None, 'eplb_min_rebalancing_utilization_threshold': 1.0, 'expert_distribution_recorder_mode': None, 'expert_distribution_recorder_buffer_size': 1000, 'expert_balancedness_report_mode': 'off', 'deepep_config': None, 'moe_dense_tp_size': None, 'elastic_ep_backend': None, 'enable_elastic_expert_backup': False, 'mooncake_ib_device': None, 'enable_waterfill': False, 'ep_join_mode': None, 'ep_join_rank_offset': 0, 'elastic_ep_initial_size': None, 'max_ep_size': None, 'elastic_ep_scale_timeout': 600, 'disable_flashinfer_cutlass_moe_fp4_allgather': False, 'disable_shared_experts_fusion': False, 'enforce_shared_experts_fusion': False, 'max_mamba_cache_size': None, 'mamba_ssm_dtype': 'bfloat16', 'mamba_max_states_per_path': -1, 'enable_mamba_cache_stochastic_rounding': False, 'mamba_cache_philox_rounds': 0, 'mamba_full_memory_ratio': 0.9, 'mamba_radix_cache_strategy': 'extra_buffer', 'uses_mamba_radix_cache': True, 'mamba_track_interval': 256, 'enable_int8_mamba_checkpoint': False, 'int8_mamba_ckpt_size': None, 'linear_attn_backend': 'triton', 'linear_attn_decode_backend': None, 'linear_attn_prefill_backend': None, 'linear_attn_verify_backend': None, 'enable_linear_replayssm': False, 'linear_replayssm_cache_len': 16, 'enable_linear_replayssm_spec': False, 'enable_hierarchical_cache': False, 'hicache_host_memory_mode': 'cache', 'hicache_ratio': 2.0, 'hicache_size': 0, 'hicache_write_policy': 'write_through', 'hicache_io_backend': 'kernel', 'hicache_mem_layout': 'page_first', 'hicache_storage_backend': None, 'hicache_storage_prefetch_policy': 'timeout', 'hicache_storage_backend_extra_config': None, 'hicache_storage_prefetch_retry_poll_interval': 8, 'hicache_storage_prefetch_retry_max_attempts': 8, 'enable_unified_cache_external_linker': False, 'unified_cache_external_linker_backend': 'mooncake', 'enable_hisparse': False, 'hisparse_config': None, 'enable_broadcast_mm_inputs_process': False, 'enable_prefix_mm_cache': False, 'mm_enable_dp_encoder': False, 'mm_process_config': {}, 'mm_processor_worker_num': 0, 'mm_io_worker_num': 0, 'allowed_media_domains': [], 'media_url_max_file_size_mb': 64, 'mm_preprocess_cache_size_mb': None, 'trust_mm_content_hashes': False, 'limit_mm_data_per_request': None, 'enable_mm_global_cache': False, 'image_processor_backend': 'auto', 'mm_global_cache_backend': 'mooncake', 'disable_fast_image_processor': False, 'mm_feature_transport': 'cpu', 'enable_lora': None, 'enable_lora_overlap_loading': None, 'max_lora_rank': None, 'lora_target_modules': None, 'lora_paths': None, 'max_loaded_loras': None, 'max_loras_per_batch': 8, 'lora_eviction_policy': 'lru', 'lora_backend': 'csgmv', 'max_lora_chunk_size': 16, 'experts_shared_outer_loras': None, 'lora_use_virtual_experts': False, 'lora_strict_loading': False, 'lora_drain_wait_threshold': 0.0, 'enable_two_batch_overlap': False, 'enable_single_batch_overlap': False, 'tbo_token_distribution_threshold': 0.48, 'cpu_offload_gb': 0, 'offload_group_size': -1, 'offload_num_in_group': 1, 'offload_prefetch_step': 1, 'offload_mode': 'cpu', 'enable_lmcache': False, 'lmcache_config_file': None, 'enable_flexkv': False, 'flexkv_config_file': None, 'kt_weight_path': None, 'kt_method': 'AMXINT4', 'kt_cpuinfer': None, 'kt_threadpool_count': 2, 'kt_num_gpu_experts': None, 'kt_max_deferred_experts_per_token': None, 'dllm_algorithm': None, 'dllm_algorithm_config': None, 'dllm_fdfo': True, 'disaggregation_mode': 'null', 'disaggregation_transfer_backend': 'mooncake', 'disaggregation_bootstrap_port': 8998, 'disaggregation_ib_device': None, 'disaggregation_decode_enable_radix_cache': False, 'disaggregation_decode_enable_offload_kvcache': False, 'disaggregation_decode_retraction_backup': None, 'num_reserved_decode_tokens': 512, 'disaggregation_decode_extra_slots': None, 'disaggregation_decode_polling_interval': 1, 'optimistic_prefill_attempts': 0, 'encoder_only': False, 'language_only': False, 'language_model_only': False, 'encoder_transfer_backend': 'zmq_to_scheduler', 'encoder_urls': [], 'encoder_bootstrap_port': 8997, 'encoder_register_urls': [], 'enable_adaptive_dispatch_to_encoder': False, 'enable_pdmux': False, 'pdmux_config_path': None, 'sm_group_num': 8, 'startup_weight_load_mode': 'serial', 'custom_weight_loader': [], 'weight_loader_disable_mmap': False, 'weight_loader_prefetch_checkpoints': False, 'weight_loader_prefetch_num_threads': 4, 'weight_loader_drop_cache_after_load': False, 'remote_instance_weight_loader_seed_instance_ip': None, 'remote_instance_weight_loader_seed_instance_service_port': None, 'remote_instance_weight_loader_send_weights_group_ports': None, 'remote_instance_weight_loader_backend': 'nccl', 'remote_instance_weight_loader_start_seed_via_transfer_engine': False, 'engine_info_bootstrap_port': 6789, 'modelexpress_config': None, 'download_dir': None, 'model_checksum': None, 'delete_ckpt_after_loading': False, 'decrypted_config_file': None, 'decrypted_draft_config_file': None, 'checkpoint_engine_wait_weights_before_ready': False, 'enable_prefill_delayer': False, 'prefill_delayer_max_delay_passes': 30, 'prefill_delayer_token_usage_low_watermark': None, 'prefill_delayer_forward_passes_buckets': None, 'prefill_delayer_wait_seconds_buckets': None, 'prefill_delayer_queue_min_ratio': None, 'prefill_delayer_max_delay_ms': None, 'min_free_slots_delay': None, 'enable_deterministic_inference': False, 'rl_on_policy_target': None, 'kv_canary': 'none', 'kv_canary_real_data': 'none', 'kv_canary_sweep_interval': 0, 'enable_dynamic_batch_tokenizer': False, 'dynamic_batch_tokenizer_batch_size': 32, 'dynamic_batch_tokenizer_batch_timeout': 0.002, 'enable_tokenizer_batch_encode': False, 'disable_tokenizer_batch_decode': False, 'debug_tensor_dump_output_folder': None, 'debug_tensor_dump_layers': None, 'debug_tensor_dump_input_file': None, 'enable_memory_saver': False, 'enable_weights_cpu_backup': False, 'enable_draft_weights_cpu_backup': False, 'enable_custom_logit_processor': False, 'enable_return_hidden_states': False, 'return_hidden_states_mode': None, 'enable_return_routed_experts': False, 'enable_return_indexer_topk': False, 'sampling_mask_max_tokens': 4096, 'disable_outlines_disk_cache': False, 'enable_mis': False, 'weight_cache_mode': 'off', 'weight_cache_socket': None, 'weight_cache_timeout': 1800, 'forward_hooks': None, 'msprobe_dump_config': None, 'ple_offload_embedding': None, 'ple_offload_backend': 'pinned', 'ple_offload_dir': None, 'disaggregation_enable_kv_checksum': False, 'enable_pd_role_switch': False, 'speculative_domino_candidate_pool_size': 2048, 'flashinfer_a2a_dispatch_type': None, 'cuda_graph_max_seq_len_prefill': None, 'prefill_kv_cache_dequant_dtype': 'auto', 'dsv4_attn_backend': 'auto', 'otlp_service_name': None, '_radix_eviction_policy_explicitly_set': False, 'hicache_host_memory_fraction': 0.8, 'enable_linker_mla_dedup': False, '_swa_full_tokens_ratio_explicitly_set': False, 'swa_prefix_tails': None, 'enable_encoder_swa_bounded_replay': False, 'enable_decoder_swa_bounded_replay': None, 'enable_response_store': False, 'disaggregation_decode_host_receive_threshold': 1.0, 'qsa_indexer_dtype': 'auto', 'disaggregation_decode_allocation_policy': 'early', 'speculative_boundary_reduction': 'rs+rsv', 'speculative_use_block_verification': False, 'speculative_draft_sink_size': None, 'disable_aiter_allreduce_fusion_in_prefill': False, 'disable_aiter_allreduce_fusion_in_decode': False, 'enable_amd_monokernel': False, 'dsa_triton_union': 0, 'enable_dsa_fused_indexer': None, 'enable_cp_tp_group_sharing': False, 'enable_watermark': False, 'watermark_config': '<redacted>', 'watermark_key': '<redacted>', 'watermark_key_b': '<redacted>', 'watermark_context_window': 4, 'watermark_mixing_probability': 0.5, 'watermark_max_probability': 1.0, 'watermark_default_enabled': False, 'watermark_enforce_all': False, 'grpc_response_timeout_secs': 300, 'enable_paged_experts': False, 'paged_experts_num_resident': None, 'enable_nvidia_megakernel': False, 'enable_megamoe_for_layernorm_sp': False, 'enable_http_worker_reuseport': False, 'prefill_decode_interval_min_bs': 0, 'unified_cache_external_linker_config': None, 'enable_return_aux_hidden_states': False, 'aux_hidden_state_capture': None, 'return_aux_hidden_state_layer_ids': None}

[2026-12-19 06:39:15] Cannot detect CUDA architecture.
[2026-12-19 06:39:15] NPU custom kernel packages unavailable: No module named 'custom_ops'
[2026-12-19 06:39:16] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-12-19 06:39:16] torchcodec is unavailable; video audio-track detection and audio decoding via AudioDecoder are disabled: No module named 'torchcodec'
[2026-12-19 06:39:18] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-12-19 06:39:18] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-12-19 06:39:18] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-12-19 06:39:18] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-12-19 06:39:19] Multimodal data loading enabled with 16 worker threads (auto).
[2026-12-19 06:39:19] Using default HuggingFace chat template with detected content format: openai
[2026-12-19 06:39:20] Auto-detected template features: reasoning_config=ReasoningToggleConfig(toggle_param='enable_thinking', default_enabled=True, special_case=None, effort_kwarg=None), reasoning_parser=qwen3, tool_call_parser=qwen3_coder
[2026-12-19 06:39:35 TP1] Init parallel begin.
[2026-12-19 06:39:35 TP1] NPU custom kernel packages unavailable: No module named 'custom_ops'
[2026-12-19 06:39:35 TP0] Init parallel begin.
[2026-12-19 06:39:35 TP0] NPU custom kernel packages unavailable: No module named 'custom_ops'
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:427: ImportWarning:
    *********************************************************
    The torch.Tensor.cuda and torch.nn.Module.cuda are replaced with torch.Tensor.npu and torch.nn.Module.npu now..
    The torch.cuda.DoubleTensor is replaced with torch.npu.FloatTensor cause the double type is not supported now..
    The backend in torch.distributed.init_process_group set to hccl now..
    The torch.cuda.* and torch.cuda.amp.* are replaced with torch.npu.* and torch.npu.amp.* now..
    The device parameters have been replaced with npu in the function below:
    torch.logspace, torch.randint, torch.hann_window, torch.rand, torch.full_like, torch.ones_like, torch.rand_like, torch.randperm, torch.arange, torch.frombuffer, torch.normal, torch._empty_per_channel_affine_quantized, torch.empty_strided, torch.empty_like, torch.scalar_tensor, torch.tril_indices, torch.bartlett_window, torch.ones, torch.sparse_coo_tensor, torch.randn, torch.kaiser_window, torch.tensor, torch.triu_indices, torch.as_tensor, torch.zeros, torch.randint_like, torch.full, torch.eye, torch._sparse_csr_tensor_unsafe, torch.empty, torch._sparse_coo_tensor_unsafe, torch.blackman_window, torch.zeros_like, torch.range, torch.sparse_csr_tensor, torch.randn_like, torch.from_file, torch._cudnn_init_dropout_state, torch._empty_affine_quantized, torch.linspace, torch.hamming_window, torch.empty_quantized, torch._pin_memory, torch.load, torch.set_default_device, torch.get_device_module, torch.sparse_compressed_tensor, torch.Tensor.new_empty, torch.Tensor.new_empty_strided, torch.Tensor.new_full, torch.Tensor.new_ones, torch.Tensor.new_tensor, torch.Tensor.new_zeros, torch.Tensor.to, torch.Tensor.pin_memory, torch.nn.Module.to, torch.nn.Module.to_empty
    *********************************************************

    warnings.warn(msg, ImportWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:340: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them. If you need to enable them, please do not use transfer_to_npu.
    warnings.warn(msg, RuntimeWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:427: ImportWarning:
    *********************************************************
    The torch.Tensor.cuda and torch.nn.Module.cuda are replaced with torch.Tensor.npu and torch.nn.Module.npu now..
    The torch.cuda.DoubleTensor is replaced with torch.npu.FloatTensor cause the double type is not supported now..
    The backend in torch.distributed.init_process_group set to hccl now..
    The torch.cuda.* and torch.cuda.amp.* are replaced with torch.npu.* and torch.npu.amp.* now..
    The device parameters have been replaced with npu in the function below:
    torch.logspace, torch.randint, torch.hann_window, torch.rand, torch.full_like, torch.ones_like, torch.rand_like, torch.randperm, torch.arange, torch.frombuffer, torch.normal, torch._empty_per_channel_affine_quantized, torch.empty_strided, torch.empty_like, torch.scalar_tensor, torch.tril_indices, torch.bartlett_window, torch.ones, torch.sparse_coo_tensor, torch.randn, torch.kaiser_window, torch.tensor, torch.triu_indices, torch.as_tensor, torch.zeros, torch.randint_like, torch.full, torch.eye, torch._sparse_csr_tensor_unsafe, torch.empty, torch._sparse_coo_tensor_unsafe, torch.blackman_window, torch.zeros_like, torch.range, torch.sparse_csr_tensor, torch.randn_like, torch.from_file, torch._cudnn_init_dropout_state, torch._empty_affine_quantized, torch.linspace, torch.hamming_window, torch.empty_quantized, torch._pin_memory, torch.load, torch.set_default_device, torch.get_device_module, torch.sparse_compressed_tensor, torch.Tensor.new_empty, torch.Tensor.new_empty_strided, torch.Tensor.new_full, torch.Tensor.new_ones, torch.Tensor.new_tensor, torch.Tensor.new_zeros, torch.Tensor.to, torch.Tensor.pin_memory, torch.nn.Module.to, torch.nn.Module.to_empty
    *********************************************************

    warnings.warn(msg, ImportWarning)
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/contrib/transfer_to_npu.py:340: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them. If you need to enable them, please do not use transfer_to_npu.
    warnings.warn(msg, RuntimeWarning)
[rank1]:[W1219 06:39:38.232837175 NPUCachingAllocator.cpp:204] Warning: The current CANN and HDK(driver) versions require processing for 32 padding size, with memory allocation. (function operator())
[rank0]:[W1219 06:39:38.329285277 NPUCachingAllocator.cpp:204] Warning: The current CANN and HDK(driver) versions require processing for 32 padding size, with memory allocation. (function operator())
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 1 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 0 is connected to 1 peer ranks. Expected number of connected peer ranks is : 1
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[2026-12-19 06:39:39 TP1] Init parallel ends. elapsed=3.91 s
/root/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py:821: ResourceWarning: Unclosed context <zmq.Context() at 0xfff824e01df0>
  self.ipc_channels = SchedulerIpcChannels.create(
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[Gloo] Rank 0 is connected to 0 peer ranks. Expected number of connected peer ranks is : 0
[2026-12-19 06:39:39 TP0] Init parallel ends. elapsed=3.78 s
<frozen abc>:106: DeprecationWarning: MultiPlatformOp is deprecated; subclass sglang.kernels.fused_op.BaseFusedOp instead (RFC #29630).
<frozen abc>:106: DeprecationWarning: MultiPlatformOp is deprecated; subclass sglang.kernels.fused_op.BaseFusedOp instead (RFC #29630).
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/npu/__init__.py:598: UserWarning: You can set the device capability via the environment variable TORCH_NPU_DEVICE_CAPABILITY. The return value of get_device_capability is only for compatibility with PyTorch and does not represent the actual capability of the NPU device.
  warnings.warn(f"You can set the device capability via the environment variable TORCH_NPU_DEVICE_CAPABILITY. {warning_str}")
[2026-12-19 06:39:40 TP1] Cannot detect CUDA architecture.
/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/npu/__init__.py:598: UserWarning: You can set the device capability via the environment variable TORCH_NPU_DEVICE_CAPABILITY. The return value of get_device_capability is only for compatibility with PyTorch and does not represent the actual capability of the NPU device.
  warnings.warn(f"You can set the device capability via the environment variable TORCH_NPU_DEVICE_CAPABILITY. {warning_str}")
[2026-12-19 06:39:40 TP0] Cannot detect CUDA architecture.
[2026-12-19 06:39:41 TP1] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-12-19 06:39:41 TP0] Ignore import error when loading sglang.srt.multimodal.processors.inkling: No module named 'cutlass'
[2026-12-19 06:39:41 TP1] torchcodec is unavailable; video audio-track detection and audio decoding via AudioDecoder are disabled: No module named 'torchcodec'
[2026-12-19 06:39:42 TP0] torchcodec is unavailable; video audio-track detection and audio decoding via AudioDecoder are disabled: No module named 'torchcodec'
[2026-12-19 06:39:42 TP1] Multimodal data loading enabled with 16 worker threads (auto).
[2026-12-19 06:39:42 TP0] Multimodal data loading enabled with 16 worker threads (auto).
[2026-12-19 06:39:42 TP0] Memory baseline taken. mem usage=0.00 GB
[2026-12-19 06:39:42 TP1] Memory baseline taken. mem usage=-0.00 GB
[2026-12-19 06:39:42 TP0] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-12-19 06:39:42 TP1] Ignore import error when loading sglang.srt.models.falcon_mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-12-19 06:39:42 TP1] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-12-19 06:39:42 TP0] Ignore import error when loading sglang.srt.models.inkling: No module named 'cutlass'
[2026-12-19 06:39:42 TP0] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-12-19 06:39:42 TP1] Ignore import error when loading sglang.srt.models.mamba: cannot import name 'causal_conv1d_fn_triton' from 'sglang.srt.layers.attention.mamba.mamba' (/root/sgl-workspace/sglang/python/sglang/srt/layers/attention/mamba/mamba.py)
[2026-12-19 06:39:42 TP0] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-12-19 06:39:42 TP1] Ignore import error when loading sglang.srt.models.mindspore: No module named 'mindspore'
[2026-12-19 06:39:42 TP0] Load weight begin. avail mem=60.50 GB
[2026-12-19 06:39:42 TP1] Load weight begin. avail mem=60.56 GB
/root/sgl-workspace/sglang/python/sglang/srt/models/qwen3_vl.py:237: DeprecationWarning: VisionAttention(head_size=...) is deprecated; use head_dim=...
  self.attn = VisionAttention(
/root/sgl-workspace/sglang/python/sglang/srt/models/qwen3_vl.py:237: DeprecationWarning: VisionAttention(head_size=...) is deprecated; use head_dim=...
  self.attn = VisionAttention(
[2026-12-19 06:39:42 TP0] Using ascend_attn as multimodal attention backend.
[2026-12-19 06:39:42 TP1] Using ascend_attn as multimodal attention backend.
[2026-12-19 06:39:43 TP0] using attn output gate!
[2026-12-19 06:39:43 TP1] using attn output gate!
Multi-thread loading shards:  89% Completed | 16/18 [00:07<00:00,  2.22it/s][2026-12-19 06:39:52 TP1] Load weight end. elapsed=9.55 s, type=Qwen3_5ForConditionalGeneration, avail mem=34.57 GB, mem usage=25.99 GB.
Multi-thread loading shards: 100% Completed | 18/18 [00:07<00:00,  2.29it/s]
[2026-12-19 06:39:52 TP0] Load weight end. elapsed=10.12 s, type=Qwen3_5ForConditionalGeneration, avail mem=34.51 GB, mem usage=25.99 GB.
/root/sgl-workspace/sglang/python/sglang/srt/utils/common.py:2720: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /pytorch/torch/csrc/utils/tensor_numpy.cpp:213.)
  tensor_data = torch.ByteTensor(
[2026-12-19 06:39:54 TP0] Memory baseline taken. mem usage=0.00 GB
[2026-12-19 06:39:54 TP1] Memory baseline taken. mem usage=0.00 GB
[2026-12-19 06:39:54 TP0] Load weight begin. avail mem=34.37 GB
[2026-12-19 06:39:54 TP1] Load weight begin. avail mem=34.43 GB
Multi-thread loading shards: 100% Completed | 18/18 [00:00<00:00, 43.48it/s]
[2026-12-19 06:39:54 TP1] Load weight end. elapsed=0.55 s, type=Qwen3_5ForCausalLMMTP, avail mem=31.64 GB, mem usage=2.79 GB.
[2026-12-19 06:39:54 TP0] Load weight end. elapsed=0.57 s, type=Qwen3_5ForCausalLMMTP, avail mem=31.58 GB, mem usage=2.79 GB.
[2026-12-19 06:39:55 TP1] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-12-19 06:39:55 TP0] Reserving 0.10 GB of the KV budget for post-sizing multimodal allocations (feature-transport pools + embedding cache).
[2026-12-19 06:39:55 TP0] max_running_requests is capped to 31 by the mamba state cache (max_mamba_cache_size=158, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-12-19 06:39:55 TP1] max_running_requests is capped to 31 by the mamba state cache (max_mamba_cache_size=158, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-12-19 06:39:55 TP1] Mamba Cache is allocated. max_mamba_cache_size: 158, conv_state size: 0.44GB, ssm_state size: 5.59GB intermediate_ssm_state_cache size: 4.50GB intermediate_conv_window_cache size: 0.18GB
[2026-12-19 06:39:55 TP0] Mamba Cache is allocated. max_mamba_cache_size: 158, conv_state size: 0.44GB, ssm_state size: 5.59GB intermediate_ssm_state_cache size: 4.50GB intermediate_conv_window_cache size: 0.18GB
[2026-12-19 06:39:56 TP1] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 390528, K size: 5.96 GB, V size: 5.96 GB
[2026-12-19 06:39:56 TP1] Memory pool end. avail mem=8.93 GB
[2026-12-19 06:39:56 TP1] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 390528, K size: 0.37 GB, V size: 0.37 GB
[2026-12-19 06:39:56 TP1] Memory pool end. avail mem=8.18 GB
[2026-12-19 06:39:56 TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 390528, K size: 5.96 GB, V size: 5.96 GB
[2026-12-19 06:39:56 TP0] Memory pool end. avail mem=8.87 GB
[2026-12-19 06:39:56 TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 390528, K size: 0.37 GB, V size: 0.37 GB
[2026-12-19 06:39:56 TP0] Memory pool end. avail mem=8.12 GB
[2026-12-19 06:39:56 TP1] Using hybrid linear attention backend for hybrid GDN models.
[2026-12-19 06:39:56 TP1] Using hybrid linear attention backend for hybrid GDN models.
[2026-12-19 06:39:56 TP0] Linear attention kernel backend: decode=triton, prefill=triton, verify=triton
[2026-12-19 06:39:56 TP0] Using hybrid linear attention backend for hybrid GDN models.
[2026-12-19 06:39:56 TP0] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=False
[2026-12-19 06:39:56 TP0] Linear attention kernel backend: decode=triton, prefill=triton, verify=triton
[2026-12-19 06:39:56 TP0] Using hybrid linear attention backend for hybrid GDN models.
[2026-12-19 06:39:56 TP0] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=False
[2026-12-19 06:39:56 TP1] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-12-19 06:39:56 TP1] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=4, avail mem=10.54 GB
[2026-12-19 06:39:56 TP0] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-12-19 06:39:56 TP0] Capture target verify NPU graph begin. backend=full, num_tokens_per_req=4, avail mem=10.48 GB
Capturing batches (bs=31 avail_mem=10.36 GB):   0%|                                                      | 0/6 [00:00<?, ?it/s][2026-12-19 06:39:59 TP0] multimem all-gather disabled (SymmetricMemory does not support device type cuda)
[2026-12-19 06:39:59 TP1] multimem all-gather disabled (SymmetricMemory does not support device type cuda)
Capturing batches (bs=8 avail_mem=8.87 GB): 100%|████████████████████████████████████████████████| 6/6 [00:06<00:00,  1.14s/it]
[2026-12-19 06:40:04 TP1] Capture target verify NPU graph end. bs=[8, 12, 16, 20, 24, 31], elapsed=7.99 s, mem usage=1.61 GB, avail mem=8.92 GB.
[2026-12-19 06:40:04 TP1] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-12-19 06:40:04 TP0] Capture target verify NPU graph end. bs=[8, 12, 16, 20, 24, 31], elapsed=8.07 s, mem usage=1.61 GB, avail mem=8.86 GB.
[2026-12-19 06:40:04 TP0] Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled' (e.g. via --cuda-graph-backend-prefill=disabled or auto-disable rules).
[2026-12-19 06:40:04 TP0] Capture draft decode CUDA graph begin. backend=full, num_tokens_per_req=1, bs=[8, 12, 16, 20, 24, 31], avail mem=8.86 GB
Capturing batches (bs=31 avail_mem=8.86 GB):   0%|                                                       | 0/6 [00:00<?, ?it/s][2026-12-19 06:40:05 TP1] multimem all-gather disabled (SymmetricMemory does not support device type cuda)
[2026-12-19 06:40:05 TP0] multimem all-gather disabled (SymmetricMemory does not support device type cuda)
Capturing batches (bs=8 avail_mem=8.21 GB): 100%|████████████████████████████████████████████████| 6/6 [00:00<00:00, 12.40it/s]
[2026-12-19 06:40:06 TP0] Capture draft decode CUDA graph end. elapsed=1.80 s, mem usage=0.65 GB, avail mem=8.21 GB.
[2026-12-19 06:40:06 TP0] Capture draft extend CUDA graph begin. backend=full, num_tokens_per_req=4, bs=[8, 12, 16, 20, 24, 31], avail mem=8.21 GB
Capturing batches (bs=8 avail_mem=7.86 GB): 100%|████████████████████████████████████████████████| 6/6 [00:00<00:00, 29.57it/s]
[2026-12-19 06:40:07 TP1] Using the Python TreeCore: PyTorch 2.10.0+cpu is outside the Rust TreeCore support range
[2026-12-19 06:40:07 TP1] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: UnifiedTreeCore
[2026-12-19 06:40:07 TP1] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=True hicache_attached=False
[2026-12-19 06:40:07 TP0] Capture draft extend CUDA graph end. elapsed=1.24 s, mem usage=0.36 GB, avail mem=7.86 GB.
[2026-12-19 06:40:07 TP0] max_total_num_tokens=390528, chunked_prefill_size=-1, max_prefill_tokens=16384, max_running_requests=31, context_len=262144, available_gpu_mem=7.86 GB
[2026-12-19 06:40:07 TP0] Using the Python TreeCore: PyTorch 2.10.0+cpu is outside the Rust TreeCore support range
[2026-12-19 06:40:07 TP0] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: UnifiedTreeCore
[2026-12-19 06:40:07 TP0] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=True hicache_attached=False
[2026-12-19 06:40:09] Engine startup timings (s): load_weight=10.69, kv_cache_allocation=1.50, scheduler_e2e=34.28, cuda_graph={prefill=0.00, decode=0.00, target_verify=8.07, draft_prefill=0.00, draft_decode=1.90, draft_extend=1.24}, tokenizer_e2e=54.20
[2026-12-19 06:40:09] INFO:     Started server process [18580]
[2026-12-19 06:40:09] INFO:     Waiting for application startup.
[2026-12-19 06:40:09] Using default chat sampling params from model generation config: {'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}
[2026-12-19 06:40:09] OpenAI Responses API (/v1/responses) disabled: OpenAIServingResponses init failed (ImportError: cannot import name 'ResponseFunctionShellToolCall' from 'openai.types.responses' (/usr/local/python3.12.13/lib/python3.12/site-packages/openai/types/responses/__init__.py))
[2026-12-19 06:40:09] INFO:     Application startup complete.
[2026-12-19 06:40:09] INFO:     Uvicorn running on http://127.0.0.1:6688 (Press CTRL+C to quit)
[2026-12-19 06:40:10] INFO:     127.0.0.1:39552 - "GET /model_info HTTP/1.1" 200 OK
[W1219 06:40:12.750132174 NPUCachingAllocator.cpp:204] Warning: The current CANN and HDK(driver) versions require processing for 32 padding size, with memory allocation. (function operator())
/usr/local/python3.12.13/lib/python3.12/site-packages/transformers/image_processing_backends.py:147: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
  image = image.to(device)
Warning: torch.save with "_use_new_zipfile_serialization = False" is not recommended for NPU tensors, which may cause unexpected errors. It is better to set "_use_new_zipfile_serialization = True". If it is necessary to use this, please convert the NPU tensors to CPU tensors for saving.
Warning: since the loaded file is not a zipfile, only "torch.device" and "str" type parameters are currently supported for map_location. If the parameter type of map_location is "Callable[[torch.Tensor, str], torch.Tensor]" or "Dict[str, str]", which is supported only for zipfile, all tensors are currently loaded onto the CPU, which may introduce problems.
Warning: torch.save with "_use_new_zipfile_serialization = False" is not recommended for NPU tensors, which may cause unexpected errors. It is better to set "_use_new_zipfile_serialization = True". If it is necessary to use this, please convert the NPU tensors to CPU tensors for saving.
Warning: since the loaded file is not a zipfile, only "torch.device" and "str" type parameters are currently supported for map_location. If the parameter type of map_location is "Callable[[torch.Tensor, str], torch.Tensor]" or "Dict[str, str]", which is supported only for zipfile, all tensors are currently loaded onto the CPU, which may introduce problems.
[2026-12-19 06:40:13 TP0] Prefill batch, #new-seq: 1, #new-token: 122, #cached-token: 0, full token usage: 0.00, mamba usage: 0.02, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: False, input throughput (token/s): 21.90
[2026-12-19 06:40:13] INFO:     127.0.0.1:39564 - "POST /v1/chat/completions HTTP/1.1" 200 OK
[2026-12-19 06:40:13] INFO:     127.0.0.1:36250 - "POST /freeze_gc HTTP/1.1" 200 OK
[2026-12-19 06:40:13] The server is fired up and ready to roll!
```

资源占用情况

```Text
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
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

curl http://127.0.0.1:6688/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen3_8",
        "messages": [{"role": "user", "content": "简单讲述一下华为昇腾910B2这个算力，他的算力是多少，HBM大小，L2 Cache大小参数"}]
    }'
```

推理信息

```Text
[2026-12-19 06:40:36 TP0] Prefill batch, #new-seq: 1, #new-token: 79, #cached-token: 0, full token usage: 0.00, mamba usage: 0.02, #running-req: 0, #queue-req: 0, #pending-token: 0, npu graph: False, input throughput (token/s): 3.45
[2026-12-19 06:40:38 TP0] Decode batch, #running-req: 1, #full token: 256, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.88, accept rate: 0.62, npu graph: True, gen throughput (token/s): 3.75, #queue-req: 0
[2026-12-19 06:40:40 TP0] Decode batch, #running-req: 1, #full token: 384, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 1.80, accept rate: 0.27, npu graph: True, gen throughput (token/s): 30.40, #queue-req: 0
[2026-12-19 06:40:43 TP0] Decode batch, #running-req: 1, #full token: 384, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.55, accept rate: 0.52, npu graph: True, gen throughput (token/s): 43.10, #queue-req: 0
[2026-12-19 06:40:45 TP0] Decode batch, #running-req: 1, #full token: 512, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.27, accept rate: 0.42, npu graph: True, gen throughput (token/s): 38.45, #queue-req: 0
[2026-12-19 06:40:47 TP0] Decode batch, #running-req: 1, #full token: 640, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.80, accept rate: 0.60, npu graph: True, gen throughput (token/s): 47.04, #queue-req: 0
[2026-12-19 06:40:50 TP0] Decode batch, #running-req: 1, #full token: 768, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.90, accept rate: 0.63, npu graph: True, gen throughput (token/s): 48.86, #queue-req: 0
[2026-12-19 06:40:52 TP0] Decode batch, #running-req: 1, #full token: 896, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.55, accept rate: 0.52, npu graph: True, gen throughput (token/s): 42.94, #queue-req: 0
[2026-12-19 06:40:55 TP0] Decode batch, #running-req: 1, #full token: 896, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.58, accept rate: 0.53, npu graph: True, gen throughput (token/s): 43.31, #queue-req: 0
[2026-12-19 06:40:57 TP0] Decode batch, #running-req: 1, #full token: 1024, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.35, accept rate: 0.45, npu graph: True, gen throughput (token/s): 39.62, #queue-req: 0
[2026-12-19 06:40:59 TP0] Decode batch, #running-req: 1, #full token: 1152, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.38, accept rate: 0.46, npu graph: True, gen throughput (token/s): 40.08, #queue-req: 0
[2026-12-19 06:41:02 TP0] Decode batch, #running-req: 1, #full token: 1280, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 3.12, accept rate: 0.71, npu graph: True, gen throughput (token/s): 52.66, #queue-req: 0
[2026-12-19 06:41:04 TP0] Decode batch, #running-req: 1, #full token: 1408, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.83, accept rate: 0.61, npu graph: True, gen throughput (token/s): 47.59, #queue-req: 0
[2026-12-19 06:41:06 TP0] Decode batch, #running-req: 1, #full token: 1408, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.12, accept rate: 0.38, npu graph: True, gen throughput (token/s): 35.81, #queue-req: 0
[2026-12-19 06:41:09 TP0] Decode batch, #running-req: 1, #full token: 1536, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.52, accept rate: 0.51, npu graph: True, gen throughput (token/s): 42.50, #queue-req: 0
[2026-12-19 06:41:11 TP0] Decode batch, #running-req: 1, #full token: 1664, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.48, accept rate: 0.49, npu graph: True, gen throughput (token/s): 41.54, #queue-req: 0
[2026-12-19 06:41:14 TP0] Decode batch, #running-req: 1, #full token: 1792, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.12, accept rate: 0.38, npu graph: True, gen throughput (token/s): 35.76, #queue-req: 0
[2026-12-19 06:41:16 TP0] Decode batch, #running-req: 1, #full token: 1792, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.08, accept rate: 0.36, npu graph: True, gen throughput (token/s): 34.94, #queue-req: 0
[2026-12-19 06:41:18 TP0] Decode batch, #running-req: 1, #full token: 1920, full token usage: 0.00, mamba num: 3, mamba usage: 0.02, accept len: 2.17, accept rate: 0.39, npu graph: True, gen throughput (token/s): 36.66, #queue-req: 0
[2026-12-19 06:41:21 TP0] Decode batch, #running-req: 1, #full token: 2048, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 2.50, accept rate: 0.50, npu graph: True, gen throughput (token/s): 41.97, #queue-req: 0
[2026-12-19 06:41:23 TP0] Decode batch, #running-req: 1, #full token: 2176, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 2.60, accept rate: 0.53, npu graph: True, gen throughput (token/s): 43.50, #queue-req: 0
[2026-12-19 06:41:25 TP0] Decode batch, #running-req: 1, #full token: 2176, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 1.95, accept rate: 0.32, npu graph: True, gen throughput (token/s): 32.61, #queue-req: 0
[2026-12-19 06:41:28 TP0] Decode batch, #running-req: 1, #full token: 2304, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 1.98, accept rate: 0.33, npu graph: True, gen throughput (token/s): 33.07, #queue-req: 0
[2026-12-19 06:41:30 TP0] Decode batch, #running-req: 1, #full token: 2432, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 2.75, accept rate: 0.58, npu graph: True, gen throughput (token/s): 46.02, #queue-req: 0
[2026-12-19 06:41:33 TP0] Decode batch, #running-req: 1, #full token: 2560, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 3.17, accept rate: 0.72, npu graph: True, gen throughput (token/s): 53.11, #queue-req: 0
[2026-12-19 06:41:35 TP0] Decode batch, #running-req: 1, #full token: 2688, full token usage: 0.01, mamba num: 3, mamba usage: 0.02, accept len: 3.15, accept rate: 0.72, npu graph: True, gen throughput (token/s): 52.63, #queue-req: 0
```

输出结果

```JSON
{"id":"400a0850075a406dad28c9e2e3ae8b1d","object":"chat.completion","created":1797662497,"model":"qwen3_8","choices":[{"index":0,"message":{"role":"assistant","content":"用户用中文询问“简单讲述一下华为昇腾910B2这个算力，他的算力是多少，HBM大小，L2 Cache大小参数”。需要用中文回答。需要提供昇腾910B2的算力、HBM容量、L2 Cache大小。需要先确认参数。昇腾910系列：Ascend 910, 910B, 910B1, 910B2? 华为未完全公开详细规格，可能存在不同子型号。我需要谨慎，说明官方公开有限，常见规格可能来自行业资料。昇腾910B通常 FP16 约320 TFLOPS? H100 SXM FP16 dense 989 TFLOPS (sparse 1979), H100 NVL 669? 910B1 可能 FP16 376 TFLOPS? 910B2? 我看到过 Ascend 910B2 参数：FP16 256 TFLOPS? BF16? FP32 128? INT8 512 TOPS? HBM 32GB? HBM2e 64GB? L2 Cache? 华为 Atlas 800T A2 8卡 910B。910B1: 64GB HBM2e, 320 TFLOPS FP16? 910B2: 48GB? 32GB? 我需要避免编造。可以表述：公开资料不统一/非官方完整，常见口径。查记忆：华为 Ascend 910B：2023/2024，对标H100，支持CANN，AI Core 128 cores? 910B 有 HBM2e 64GB? 带宽 1.6TB/s? 910B1 和 910B2 是不同功耗/频率/显存？有说法：910B1: 64GB HBM, 320 TFLOPS FP16; 910B2: 48GB HBM, 256 TFLOPS FP16? 910B3? 32GB? 不确定。\n\n让我回忆公开报道：华为 Atlas 800T A2 服务器搭载 8 个 Ascend 910B，单卡 FP16 算力 320 TFLOPS，HBM 容量 64GB，内存带宽 1.6TB/s？ 有些文章说 Atlas 800T A2: 8x Ascend 910B, FP16 2.56 PFLOPS, HBM 512GB (8*64), HCCS 64GB/s? 单卡 64GB。另有 910B2? 可能是 48GB? \n\n搜索记忆：国产算力：昇腾910B1 320TFLOPS FP16, 64GB HBM; 910B2 310TFLOPS? 48GB? 910B3 260TFLOPS? 48GB? 寒武纪 MLU590 128GB? 海光 DCU。有说 910B2: FP16 256 TFLOPS, HBM 32GB, L2 32MB? 昇腾910 (初代) 有 16GB HBM2? L2 cache 32MB? \n\n问题明确“华为昇腾910B2这个算力，他的算力是多少，HBM大小，L2 Cache大小参数”。用户可能期望具体参数。我需要尽量给“常见参数”，并提示不同批次/官方未完全披露。可以列：\n- 算力：FP16/BF16 约 256~320 TFLOPS（不同来源；910B2常见口径约 256 TFLOPS FP16 / 512 TOPS INT8；若按 910B1/标准 910B 可能 320 TFLOPS）。\n- HBM：常见为 48GB 或 32GB？ 哪个更可信？\n\n需要确定 910B2 HBM。华为昇腾910B2：我回忆看过的表格：\nAscend 910B1: 64GB HBM2E, 1.6TB/s, FP16 320 TFLOPS, TDP 350W?\nAscend 910B2: 48GB HBM2E, 1.6TB/s? FP16 310? TDP 300W?\nAscend 910B3: 32GB HBM2E, 1.0TB/s? FP16 260? TDP 250W?\n或者 910B2 是 64GB 但 256W? \n\n另一些资料：昇腾910B2 是 48GB HBM，带宽 1.4TB/s，FP16 256 TFLOPS。910B1 64GB，FP16 320，带宽 1.6TB/s。910B3 32GB，256TF? 不确定。\n\nL2 Cache: 华为达芬奇架构，AI Core 有 Cube Unit? 910 初代每核？ L2 cache 可能 32MB。昇腾910B可能 L2 32MB? 达芬奇310 有 1MB L2? 910 有 2MB? 需要谨慎。华为公开资料中 910B 可能 “L2 Cache 32MB” 或 “64MB”。 \n\nAscend 910 (2019) spec: 16 cores? each core 16x16x16 cube? 256TOPS INT8, 32 TFLOPS FP16. HBM 32GB? L2? 华为 Atlas 800: 8x910, 32GB HBM per chip? Actually Atlas 800 Training: 8* Ascend 910, FP16 256 TFLOPS, 8*16GB? 910 HBM 16GB? 后来 910B 64GB. \n\nL2 Cache for 910B: could be 32MB per chip. Some GPU/Accelerator have 32MB L2. NVIDIA H100 SXM has 50MB L2. A100 40MB. 910B maybe 32MB. \n\n我应该回答“简单讲述”，不要过长。给出表格：指标、参数（常见公开/行业口径）、备注。强调：华为对910B2细分规格未完整公开，不同渠道数字略有差异，采购以官方配置为准。\n\n如果用户只想要直接参数，可以给“通常口径：FP16/BF16 约256 TFLOPS，INT8 约512 TOPS；HBM 48GB（也有64GB版本/批次，需确认）；L2 Cache 32MB（公开资料常见值，未官方统一披露）”。\n\n但需要不要误导。可以写：\n“如果你说的是常见数据中心版昇腾 910B2，行业内较常见的参数口径为：\n- 算力：FP16/BF16 约 256 TFLOPS（稠密），INT8 约 512 TOPS；部分资料把 910B 系列标到 320 TFLOPS，通常对应 910B1/满配或不同批次。\n- HBM：约 48GB HBM2e（部分同系列型号有 64GB；910B2 常见为 48GB，需以具体型号/供货版本为准）。\n- L2 Cache：约 32MB（公开资料常见，非官方逐芯片公开参数）。\n”\n\n是否应该包含 FP32? 可能 128 TFLOPS? 用户只问算力。可说一般看 FP16/BF16。\n\n我也可以提供“若按910B1/通用910B：320 TFLOPS, 64GB HBM”。但问题910B2。可对比：910B1=64GB 320; 910B2=48GB 256? 如果不确定，说“常见渠道”。 \n\n需要最终中文。\n\n需要避免声称确定官方。可以建议核实华为官网/销售规格书。 \n\nLet's craft concise but thorough. Include note: 910B2 是 910B 的子型号，公开信息有限，很多数字来自集成商/媒体/行业评测，非统一官方白皮书。 \n\nMaybe L2 Cache: 如果错误，风险。 Can say “通常资料提到 L2/统一缓存约 32MB 量级；若你们做容量规划，建议以华为规格书为准。” Good.\n\nNeed maybe mention HBM bandwidth? Not asked, but could add optional: 常见 HBM2e 带宽约 1.2~1.6TB/s. But user only asked parameters. Could include “HBM2e”。\n\nLet's final.\n</think>\n\n简单说：**华为昇腾 910B2 属于 910B 系列训练/推理加速卡的子型号**。华为对 910B1/910B2 等细分版本的完整规格公开得不太统一，所以不同渠道会有差异。比较常见的行业口径大致如下：\n\n| 参数 | 常见公开/行业口径 | 说明 |\n|---|---:|---|\n| **算力** | **FP16/BF16 约 256 TFLOPS**；INT8 约 **512 TOPS** | 通常看 FP16/BF16 稠密算力。部分资料会把 910B 系列标到 **320 TFLOPS**，但一般更常对应 **910B1/满配 910B** 或不同批次。 |\n| **HBM 容量** | **约 48GB HBM2e** | 910B 系列里有 64GB 版本，910B2 常见说法是 48GB；具体以供货型号/华为规格书为准。 |\n| **L2 Cache** | **约 32MB 量级** | 公开资料常提到 L2/统一缓存约 32MB；非官方逐项公开参数，做容量规划建议核对正式规格书。 |\n\n可以简化记成：\n\n> **昇腾 910B2：FP16/BF16 约 256 TFLOPS，HBM 常见 48GB，L2 Cache 常见 32MB。**\n\n如果你要用于采购对比、建模或论文参数表，建议以华为官方/代理商提供的具体型号规格书为准，因为 **910B1、910B2、不同功耗/频率批次** 的数字可能会混在一起传播。","reasoning_content":null},"logprobs":null,"finish_reason":"stop","matched_stop":248046}],"usage":{"prompt_tokens":79,"total_tokens":2637,"completion_tokens":2558,"prompt_tokens_details":null,"reasoning_tokens":0,"completion_tokens_details":null},"metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":2558}]}}
```

### 精度测试

安装

```Bash
pip install evalscope
```

进行测试

```Bash
evalscope eval \
  --model /workspace/shared_assets/OssSGLangMeetup/model/Qwen3.8-27B \
  --api-url http://localhost:6688/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets gsm8k \
  --limit 200
```

测试结果

```Text
2026-12-19 06:50:36,871 - math_verify.parser - WARNING: Timeout is disabled as parsing_timeout is None or <= 0, you must provide                         the logic for timeout interuption yourself to prevent code getting stuck.
2026-12-19 06:50:36,996 - math_verify.grader - WARNING: Timeout is disabled as timeout_seconds is None or <= 0, you must provide                         the logic for timeout interuption yourself to prevent code getting stuck.
2026-12-19 06:51:15 - evalscope - INFO: Evaluating[gsm8k]   6%| 13/200 [Elapsed: 01:00 < Remaining: 09:40,  3.10s/it]
2026-12-19 06:52:15 - evalscope - INFO: Evaluating[gsm8k]  28%| 55/200 [Elapsed: 02:00 < Remaining: 02:36,  1.08s/it]
2026-12-19 06:53:15 - evalscope - INFO: Evaluating[gsm8k]  48%| 97/200 [Elapsed: 03:00 < Remaining: 03:33,  2.08s/it]
2026-12-19 06:54:15 - evalscope - INFO: Evaluating[gsm8k]  68%| 135/200 [Elapsed: 04:00 < Remaining: 01:09,  1.08s/it]
2026-12-19 06:55:16 - evalscope - INFO: Evaluating[gsm8k]  88%| 176/200 [Elapsed: 05:00 < Remaining: 00:30,  1.28s/it]
2026-12-19 06:56:16 - evalscope - INFO: Evaluating[gsm8k]  99%| 198/200 [Elapsed: 06:00 < Remaining: 00:05,  2.53s/it]
2026-12-19 06:57:16 - evalscope - INFO: Evaluating[gsm8k] 100%| 199/200 [Elapsed: 07:01 < Remaining: 00:13, 13.73s/it]
2026-12-19 06:58:16 - evalscope - INFO: Evaluating[gsm8k] 100%| 199/200 [Elapsed: 08:01 < Remaining: 00:13, 13.73s/it]
2026-12-19 06:59:16 - evalscope - INFO: Evaluating[gsm8k] 100%| 199/200 [Elapsed: 09:01 < Remaining: 00:13, 13.73s/it]
2026-12-19 06:59:31 - evalscope - INFO: Evaluating[gsm8k] 100%| 200/200 [Elapsed: 09:15 < Remaining: 00:00, 35.04s/it]
Evaluating[gsm8k]: 100%|█████████████████████████████████████████████████████████████████████| 200/200 [09:15<00:00,  2.78s/it]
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
2026-12-19 06:59:31 - evalscope - INFO: Dump report to: ./outputs/20261219_065015/reports/Qwen3.8-27B/gsm8k.json
2026-12-19 06:59:31 - evalscope - INFO:
gsm8k perf table:
Model        Dataset      Num  Avg Lat    Avg TTFT    Avg TPOT    Avg Thpt       Avg In    Avg Out
-----------  ---------  -----  ---------  ----------  ----------  -----------  --------  ---------
Qwen3.8-27B  GSM8K        200  14.214 s   —           —           40.21 tok/s       729        572
2026-12-19 06:59:31 - evalscope - INFO: Benchmark gsm8k evaluation finished.
2026-12-19 06:59:31 - evalscope - INFO: Running[eval] 100%| 1/1 [Elapsed: 09:15 < Remaining: 00:00, 556.00s/benchmark]
Running[eval]: 100%|█████████████████████████████████████████████████████████████████████| 1/1 [09:15<00:00, 556.00s/benchmark]
2026-12-19 06:59:31 - evalscope - INFO: Overall report table:
┌─────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐
│ Model       │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │
├─────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤
│ Qwen3.8-27B │ GSM8K     │ Accuracy ↑ │ main     │   200 │       198 │ 99%     │
└─────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘
2026-12-19 06:59:31 - evalscope - INFO: Overall perf table:
Model        Dataset      Num  Avg Lat    Avg TTFT    Avg TPOT    Avg Thpt       Avg In    Avg Out
-----------  ---------  -----  ---------  ----------  ----------  -----------  --------  ---------
Qwen3.8-27B  GSM8K        200  14.214 s   —           —           40.21 tok/s       729        572
2026-12-19 06:59:32 - evalscope - INFO: HTML report generated: /outputs/20261219_065015/reports/report.html
2026-12-19 06:59:32 - evalscope - INFO: Finished evaluation for Qwen3.8-27B on ['gsm8k']
2026-12-19 06:59:32 - evalscope - INFO: Output directory: ./outputs/20261219_065015
```

## 模型调优

### 部署命令

```Bash
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/tmp/models/Qwen3.8-27B

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export GDN_ATTN_BACKEND_TRITON=1
export GLOO_SOCKET_IFNAME=lo
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

sglang serve \
    --model-path $MODEL_PATH \
    --host 127.0.0.1 --port 6688 \
    --served-model-name qwen3_8 \
    --nnodes 1 \
    --attention-backend ascend \
    --device npu \
    --chunked-prefill-size 32768 \
    --max-prefill-tokens 32768 \
    --mamba-radix-cache-strategy extra_buffer \
    --trust-remote-code \
    --max-running-requests 20 \
    --max-mamba-cache-size 160 \
    --mem-fraction-static 0.82 \
    --cuda-graph-bs-decode 1 2 5 10 15 17 19 20 \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --tp 2
```

### 性能测试

```Bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

python3 -m sglang.benchmark.serving \
    --dataset-name generated-shared-prefix \
    --backend sglang \
    --host 127.0.0.1 \
    --port 6688 \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group 20 \
    --gsp-system-prompt-len 57600 \
    --gsp-question-len 6400 \
    --gsp-output-len 1000 \
    --max-concurrency 20 \
    --num-prompts 20 \
    --request-rate inf
```

性能测试时资源占用情况

```Text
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

```Text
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
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   93858.66
Median E2E Latency (ms):                 92308.35
P90 E2E Latency (ms):                    98940.31
P95 E2E Latency (ms):                    99651.05
P99 E2E Latency (ms):                    100101.91
---------------Time to First Token----------------
Mean TTFT (ms):                          42181.75
Median TTFT (ms):                        48377.70
P90 TTFT (ms):                           48419.27
P95 TTFT (ms):                           48426.49
P99 TTFT (ms):                           48429.40
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          51.73
Median TPOT (ms):                        45.80
P90 TPOT (ms):                           65.84
P95 TPOT (ms):                           73.41
P99 TPOT (ms):                           80.77
---------------Inter-Token Latency----------------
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
# 回退版：保留投机解码，去掉 Attention DP / Prefill Delayer
# 说明：当前 SGLang 版本在 NPU 上 DP + EAGLE draft graph runner 有崩溃 bug
# ============================================================

MODEL_PATH=/tmp/models/Qwen3.8-27B

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export GDN_ATTN_BACKEND_TRITON=1
export GLOO_SOCKET_IFNAME=lo
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32
export TASK_QUEUE_ENABLE=1

sglang serve \
    --model-path $MODEL_PATH \
    --host 127.0.0.1 --port 6688 \
    --served-model-name qwen3_8 \
    --nnodes 1 \
    --attention-backend ascend \
    --device npu \
    --tp 2 \
    --chunked-prefill-size 32768 \
    --max-prefill-tokens 32768 \
    --mamba-radix-cache-strategy extra_buffer_lazy \
    --trust-remote-code \
    --max-running-requests 32 \
    --max-mamba-cache-size 160 \
    --mem-fraction-static 0.85 \
    --cuda-graph-bs-decode 1 2 5 10 15 20 25 30 32 \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder
```

### 性能测试

```Bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

python3 -m sglang.benchmark.serving \
    --dataset-name generated-shared-prefix \
    --backend sglang \
    --host 127.0.0.1 \
    --port 6688 \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group 20 \
    --gsp-system-prompt-len 57600 \
    --gsp-question-len 6400 \
    --gsp-output-len 1000 \
    --max-concurrency 20 \
    --num-prompts 20 \
    --request-rate inf
```

测试结果

```Text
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
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   68986.14
Median E2E Latency (ms):                 67447.98
P90 E2E Latency (ms):                    74165.70
P95 E2E Latency (ms):                    74635.67
P99 E2E Latency (ms):                    75209.81
---------------Time to First Token----------------
Mean TTFT (ms):                          36519.83
Median TTFT (ms):                        41590.61
P90 TTFT (ms):                           41632.37
P95 TTFT (ms):                           41639.44
P99 TTFT (ms):                           41642.30
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          32.50
Median TPOT (ms):                        27.49
P90 TPOT (ms):                           43.97
P95 TPOT (ms):                           51.58
P99 TPOT (ms):                           59.60
---------------Inter-Token Latency----------------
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
|mamba-radix-cache-strategy|extra_buffer|extra_buffer_lazy|节省 Mamba 状态内存|
|mem-fraction-static|0.82|0.85|扩大 KV Cache|
|TASK_QUEUE_ENABLE|未显式|1|混合节点 + NPU Graph 安全值|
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
* `max_running_requests` 日志中被自动降为 16，需确认实际生效值。
