# Model matrix for the RTX 4070 KV-cache study

Status: metadata and license review captured on 2026-12-18. The active list is identical in `experiment-4070.toml` and `experiment-4070-sst2.toml`. Every active weight is Q4_K_M and pinned to a file-repository revision plus the file SHA-256. The GGUF files themselves are not bundled in the study archive; `kv-study` downloads a missing file and verifies the configured digest.

## Active models

| Family / checkpoint | GGUF publisher · file size shown by HF | File revision | SHA-256 | Upstream license |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct · Q4_K_M | Qwen official · 491 MB | `9217f5db79a29953eb74d5343926648285ec7e67` | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` | Apache-2.0 |
| Qwen2.5-1.5B-Instruct · Q4_K_M | Qwen official · 1.12 GB | `91cad51170dc346986eccefdc2dd33a9da36ead9` | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` | Apache-2.0 |
| Qwen2.5-3B-Instruct · Q4_K_M | Qwen official · 2.1 GB | `7dabda4d13d513e3e842b20f0d435c732f172cbe` | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` | **Qwen Research License; non-commercial only** |
| Llama 3.2-1B-Instruct · Q4_K_M | bartowski (imatrix) · 808 MB | `9971ce1bbba2f8b55de026a783323a808b3eeedb` | `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83` | Meta Llama 3.2 Community License |
| Llama 3.2-3B-Instruct · Q4_K_M | bartowski (imatrix) · 2.02 GB | `c1f82a567baf4622ef1be9094a208511846e60df` | `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff` | Meta Llama 3.2 Community License |
| Qwen3-0.6B · Q4_K_M | Unsloth · 397 MB | `f2d6f9ca53a254cc379437c49e4b2eb447f779df` | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` | Apache-2.0 |
| Qwen3-4B-Instruct-2507 · Q4_K_M | Unsloth · 2.5 GB | `18727206c51467496bfba014368bd0a30e97f411` | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` | Apache-2.0 |

The original three Qwen2.5 entries retain their previous model names, paths, URLs, revisions, and hashes. The additions make the matrix seven models across three generations/families: Qwen2.5 (0.5/1.5/3B), Llama 3.2 (1/3B), and Qwen3 (0.6/4B). The Qwen3-0.6B checkpoint is the original Qwen3 post-trained model, not a 2507-specific Instruct checkpoint; the 4B checkpoint is the later Instruct-2507 variant.

### Pinned file and license references

- Qwen2.5-0.5B GGUF: [pinned file](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) · [upstream license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE)
- Qwen2.5-1.5B GGUF: [pinned file](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf) · [upstream license](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE)
- Qwen2.5-3B GGUF: [pinned file](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf) · [upstream license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)
- Llama 3.2-1B GGUF: [pinned file](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/blob/9971ce1bbba2f8b55de026a783323a808b3eeedb/Llama-3.2-1B-Instruct-Q4_K_M.gguf) · [Meta license](https://developer.meta.com/ai/llama3_2/license/)
- Llama 3.2-3B GGUF: [pinned file](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/c1f82a567baf4622ef1be9094a208511846e60df/Llama-3.2-3B-Instruct-Q4_K_M.gguf) · [Meta license](https://developer.meta.com/ai/llama3_2/license/)
- Qwen3-0.6B GGUF: [pinned file](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/f2d6f9ca53a254cc379437c49e4b2eb447f779df/Qwen3-0.6B-Q4_K_M.gguf) · [upstream license](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE)
- Qwen3-4B-Instruct-2507 GGUF: [pinned file](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/18727206c51467496bfba014368bd0a30e97f411/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) · [upstream license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE)

## License cautions for publication and redistribution

- Qwen2.5-0.5B/1.5B and the two Qwen3 checkpoints declare Apache-2.0. Preserve the required notices if redistributing model files or derivatives.
- Qwen2.5-3B is **not Apache-2.0**: its official license grants rights for non-commercial research/evaluation only and requires a separate license for commercial use. Treat any commercial publication pipeline, productization, or redistribution as a separate license review.
- Llama 3.2 uses Meta's custom Community License, not an OSI-style permissive license. It includes acceptable-use terms and a 700-million monthly-active-user threshold for an additional Meta license. If Llama materials or derivatives are distributed/made available, the agreement requires a copy of the license, a prescribed attribution notice, and “Built with Llama” display in related materials/product documentation. The two selected checkpoints are text-only; still review the complete agreement before distribution. This is a practical summary, not legal advice.
- The GGUF converters are third-party for Llama/Qwen3; upstream model licenses govern the derived weights. Keep the quantizer attribution and exact file hashes in the methods appendix.

## Quantization and memory notes

All active files carry the Q4_K_M label, but the quantization pipelines are not identical: the original Qwen2.5 conversions are from Qwen's GGUF repositories, Llama 3.2 uses bartowski imatrix files, and the Qwen3 files are Unsloth conversions. Therefore this is a controlled **nominal quantization type**, not a single shared quantization/calibration pipeline. Cross-family differences may include converter/calibration effects; report that limitation. Requantizing all checkpoints under one pinned toolchain would be a separate study version and would change the existing Qwen2.5 hashes.

The largest active weight file is the Qwen3-4B Q4_K_M at about 2.5 GB. Its F16 K/V cache at context 2048 is roughly 288 MiB from the GGUF dimensions (36 layers, 8 KV heads, 128-element K and V heads). Qwen3-0.6B's corresponding cache estimate is about 224 MiB (28 layers, 8 KV heads, dimension 128). These estimates exclude CUDA graph/work buffers, allocator overhead, display use, and any other GPU processes. The active files are therefore **plausible** on an 8-GB RTX 4070 at the configured 2048 context, but no CUDA load or VRAM measurement was possible in this environment; `gpu_layers=99` is only a request, not a fit guarantee. Verify preflight and actual offload on the target machine before starting the full campaign.

## Candidates deliberately not active

- Qwen2.5-7B-Instruct Q4_K_M: 4.68 GB; revision `8c2fd26a844d07c5b88ba9b1fd61989effec8593`; SHA-256 `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`; Apache-2.0. File reference: [bartowski GGUF](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/blob/8c2fd26a844d07c5b88ba9b1fd61989effec8593/Qwen2.5-7B-Instruct-Q4_K_M.gguf). Not in the default matrix because it consumes substantially more of the 8-GB headroom and is not tested here.
- Meta-Llama-3.1-8B-Instruct Q4_K_M: 4.92 GB; revision `4f0c246f125fc7594238ebe7beb1435a8335f519`; SHA-256 `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c`; Llama 3.1 Community License. File reference: [bartowski GGUF](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/blob/4f0c246f125fc7594238ebe7beb1435a8335f519/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf). Not active until VRAM/runtime fit is measured.
- Qwen3.5-0.8B (2026) is newer, but uses hybrid recurrent/attention state. Prospective Q4_K_M file: `https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf`; reported SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`. It is not active: this runner's exact-coordinate zero intervention is limited to ordinary per-layer K/V caches. The hybrid memory type is rejected; do not add it as a full-matrix model until a separate intervention definition and tests exist.

## Scope, resume and run count

Each of the two experiment configs keeps the full dataset (`max_examples = 0`), the same six interventions, and the same output-directory lock/checkpoint-resume behavior. With the current fixed dataset versions (836 WikiText chunks and 872 SST-2 dev examples with two candidate labels), the seven-model matrix gives **108,360 paired comparison jobs/checkpoints**: per model, `6 × (836 + 2 × 872) = 15,480`; × 7 = 108,360. Each comparison records baseline and ablated branches. This is 2.33× the previous three-model campaign. A linear estimate from the earlier CPU smoke is about 0.9 GB of checkpoint JSONs, but token counts and model-specific serialized results vary; reserve multiple GB and check inodes.

The active weights total about 9.4 GB if none are cached. Reserve at least 12–15 GB of disk for model downloads, outputs, logs, datasets, and free space. The new model list changes the config hash: `kv-study` will create a new identity-specific results directory rather than mixing these jobs with the earlier three-model campaign. Existing results are left intact. To resume the expanded campaign, rerun the same `kv-campaign` command with unchanged TOMLs and hashes; the output lock still prevents two concurrent studies from sharing `output_dir`.
