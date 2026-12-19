# Validation record: KV-zero prototype

## What was checked

On CPU, in Release mode, the policy unit tests and real-model integration suite passed for both of the following local GGUF fixtures. Neither fixture is distributed with this repository; neither is suitable for substantive model-quality conclusions.

| Fixture | SHA-256 |
| --- | --- |
| [stories15M-q4_0.gguf](https://huggingface.co/ggml-org/models/tree/main/tinyllamas) | `66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739` |
| [tiny random Qwen2 q8_0](https://huggingface.co/julienkay/tiny-random-Qwen2ForCausalLM-GGUF) | `540ccf8af5bb3507860135b5aa65798cc55e421a3e72dc7c16bd6cfaf27590e4` |

The batch runner has additionally been smoke-tested on CPU with the stories fixture for perplexity and classification, including checkpoint resume and checksum rejection. This is not a benchmark validation. The latter model has grouped-query attention; weights are random. For each fixture the suite tests Flash Attention enabled and disabled, no-op equality, K/V/KV in layer 0 / KV head 0, second layer and second KV head, all layers and heads, invalid layer and head, and consistency of selected-byte/tensor counts. A zero operation reads each complete target tensor, constructs its expected post-operation bytes, writes it, reads it back, and verifies every byte. This detects deviations from the operation's **own computed byte mask**; it is not an independent oracle for whether the mask correctly encodes the intended coordinates.

To run the optional integration tests, point CMake at an existing GGUF. Repeat the configure/test for each fixture:

```bash
cmake -S . -B build -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DGGML_NATIVE=OFF -DKV_ABLATION_TEST_MODEL=/path/to/model.gguf
cmake --build build --target kv-ablation kv-ablation-tests kv-study kv-campaign -j 4
ctest --test-dir build --output-on-failure
```

No-op equality means the baseline and intervention mean NLL are exactly equal in these runs. For non-zero ablations, the suite does not assume NLL must increase. Tests are functional smoke tests, not estimates of model capability.

## Not yet validated

- Independent address/semantic oracle for each affected K/V element, attention output and RoPE interaction.
- CUDA compile, actual GPU offload, readback, graph-capture behavior, cross-device equivalence and hardware measurements.
- Hybrid/recurrent memory families (including Qwen3.5), quantized KV buffers, shared/reused KV layers, multi-stream/sequence memory, SWA, long contexts and production-scale models. Dense Qwen3 has a guarded ordinary-KV path and the 0.6B file has a CPU smoke only; this does not establish support for every Qwen3 checkpoint or backend.
- Equivalence to token deletion or pre-softmax masking: none is claimed. Zeroing a K changes its dot product to zero; it does not remove the position from softmax.
- Statistical significance, dataset-level metrics, quality impact and published eviction methods.

## Extended pilot checks (2026-12-18)

Both official archives WikiText-2 raw and SST-2 were downloaded and checked against the pinned SHA-256. Their C++ adapters and no-op statistical outputs were smoke-tested on CPU. Official Qwen2.5-0.5B-Instruct Q4_K_M was downloaded, its pinned hash verified, and one SST-2 dev example ran on CPU with no-op and K-zero conditions. The model file is not included. GPU monitoring was checked only for the unavailable/no-samples path: no NVIDIA GPU or CUDA compiler was available. Confidence interval and test outputs have simple no-op regression checks, not independent statistical validation; all prior limitations remain.


## Expanded dense-Qwen3 smoke (2026-12-18)

Downloaded the pinned Unsloth Qwen3-0.6B-Q4_K_M GGUF to a temporary validation directory; the local SHA-256 matched `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`. A CPU `kv-study --preflight` passed with `model_architecture=qwen3`, 28 layers, 8 KV heads, and no context failures. A CPU `kv-ablation` smoke applied K-zero and V-zero at layer 0 / head 0 (10 selected positions; 2,560 selected bytes per component), then K+V-zero across every layer and KV head (56 audited tensors; 1,146,880 selected bytes). The complete real-model integration script also passed on this Qwen3 checkpoint in both Flash Attention modes: no-op, K/V/KV, all layers/heads, second layer/head, invalid indices, and persistent-worker recovery. The audit confirms the requested byte operation executed on this checkpoint; it is not an independent semantic oracle. The expanded guard accepts dense `qwen3` only; hybrid/recurrent memory remains unsupported. No Qwen3-4B inference, CUDA build, GPU offload, or VRAM measurement was performed.

## Full-run execution changes

A persistent per-model worker, configurable prefix batches (default one token), incremental CSV output, automatic one-retry worker restart and sequential campaign runner were added. CPU campaign tests cover two datasets and rerun/resume; a synthetic fail-once worker recovered automatically. Manual SIGTERM during an in-flight worker request returned exit 130 and rerun completed. Against the earlier one-token prefill executable, this build gave identical per-token NLL and selected positions for one small Llama and one tiny random Qwen2 example on CPU; this is not an exhaustive numerical equivalence proof. CUDA, performance on RTX 4070, full-size datasets, and independent correctness oracles remain unvalidated.

## Prefill numerical discrepancy and guard

For a 482-token Llama prompt on CPU with Flash Attention disabled, changing the prefix from one-token decode to batches of 128 produced a maximum absolute per-token NLL difference of approximately 0.081 in the baseline and 0.048 after position deletion, relative to the prior one-token implementation. The cause has not been isolated. The default is therefore `prefill_batch=1`; with this setting the same example matched the earlier executable exactly in that run. Do not assume batch sizes are numerically interchangeable, and do not use larger values for primary results without independent validation. This does not establish correctness of the one-token baseline or GPU execution.


## Full-data launcher robustness (2026-12-18)

The clean CPU Release build previously passed all four CTests (policy, two-fixture runner integration, campaign integration, and study integration); after enabling the dense Qwen3 path, the rebuilt CPU Release binaries passed all four again. The persistent-worker integration test deliberately runs a valid K-zero treatment, then forces output-file creation to fail after inference, and confirms that the same worker answers a following request; the worker discards its Runtime on every request exception. An external `flock` holder was also used to verify a second `kv-study` process exits before touching an output directory already in use.

Both real archive adapters were rerun end-to-end with the local Stories fixture and a two-example smoke limit, then rerun from checkpoints with no inference jobs repeated. This validates the single-file checkpoint envelope, checksum verification, and reconstruction of `gpu-samples.csv`. Separately, `--preflight` tokenized every default archive row without truncation using the local Stories fixture: 836 WikiText chunks (maximum prompt/combined lengths 458/659 tokens) and 872 SST-2 examples (1,744 candidate continuations; maximum prompt/combined lengths 86/88), with zero failures at context 2048. This is only a dataset-adapter and fixture-tokenizer check; Qwen tokenization may differ. It is **not** a current seven-model preflight or a full 108,360-job campaign. The full-volume TOML defaults remain `max_examples = 0`; CUDA, RTX 4070 runtime, and the complete default inference campaign are not validated in this environment.
