# v0.2.0: Zero-SDK CUDA IPC, FP8/TurboQuant25, and Multi-Engine Connectors

## Status entry
- **2026-12-26 (`feat/v0.2-cuda-ipc-codecs`)**:
  - Added zero-SDK `dlopen` `CUDA IPC` pools (`PoolKind::CudaIpc`) and native Rust `Fp8E4m3` (`1.97×`, `cos=0.99966`) + `TurboQuant25` (`5.44×`, `cos=0.98253`) codecs — live-verified on RTX 4090.
  - Added four new zero-ABI Python engine connector packages:
    - `shardiokv_trtllm` (`ShardioTrtLlmScheduler` + `ShardioTrtLlmWorker` for NVIDIA TensorRT-LLM PyTorch backend, supporting both `memfd` and `CUDA IPC` pools) — daemon E2E unit-tested (not yet live-GPU qualified on a TensorRT-LLM installation).
    - `shardiokv_llamacpp` (`ShardioLlamaCppBridge` for `llama-server --slot-save-path`) — **live-GPU verified on RTX 4090 (`llama.cpp v1.2.0`, `Qwen3-0.6B-Q8_0.gguf`)**: saved `232.6 MB` (`2,028` tokens) into `shardiokv-daemon`, restarted `llama-server` cold, rejected wrong `cache_salt`, restored all `2,028` tokens in `54.3 ms`, and achieved `cache_n = 2,000` (`prompt_n = 5` vs `2,005` cold) with exact passkey recall.
    - `shardiokv_tensorfold` (`ShardioTensorFoldBridge` for `tensorfold-native --prompt-cache-disk`) — daemon E2E unit-tested; confirmed live on `tensorfold-native 1.4.10` that CUDA `--prompt-cache-disk` applies to hybrid/stateful model families (Nemotron, GLM-5.3, Qwen3.5/Qwen4 hybrids, Gemma 4, Dory, Spark2.5).
    - `shardiokv_mlx` (`ShardioMlxCache` for Apple Silicon `mlx-lm` hybrid attention + recurrent prompt caches) — daemon E2E unit-tested (not yet live-qualified on Apple Silicon hardware).
  - End-to-end Keystone integration (`shardiolabs/keystone#537`) live-GPU verified on RTX 4090 against published `shardiokv v0.1.0` (`Qwen/Qwen3-0.6B`, vLLM `0.36.0`, `TurboQuant35`): `264.2 MB → 84.4 MB` (`3.13×`), exact passkey recall, `0` orphan daemons on `keystone stop deployment`.

## Release notes
### Added
- Zero-SDK `dlopen` `CUDA IPC` pools (`PoolKind::CudaIpc`) and native Rust `Fp8E4m3` and `TurboQuant25` codecs.
- Engine connectors for NVIDIA TensorRT-LLM (`shardiokv_trtllm`), `llama.cpp` `llama-server` (`shardiokv_llamacpp`), TensorFold native (`shardiokv_tensorfold`), and Apple Silicon `mlx-lm` (`shardiokv_mlx`) in the zero-ABI `shardiokv` wheel.
