# nemochonk-gufo-extension

Standalone [Gufo](https://github.com/gufo-org/gufo) source extension for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** targeting [`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) on AMD ROCm / RDNA 3.5 (`gfx1151` Strix Halo).

## Supported Architecture

| Component | Specification |
|---|---|
| GGUF architecture | `nemochonk` (`gguf:nemochonk`), `d_model = 3072`, `vocab_size = 262144` (`tekken-num3`), NoPE (`context_length = 1,048,576`) |
| Residual backbone | 40 trunk layers (`blk.0..39`) with 3-stream Hyper-Connections (`hc_mult = 3`) |
| Linear attention (32 layers) | Gated DeltaProduct (GDP): 24 heads, `d_state = 128`, `v_head_dim = 64`, `r = 3` Householder updates/token, `conv_kernel = 4`, exact `[128, 64]` non-square state |
| Sparse attention (8 layers) | Multi-Query Attention (16 Q heads, 1 KV head, `head_dim = 256`, NoPE) + Lightning Indexer (4 heads, `dim = 128`, `top_k = 2048`, GPU radix Top-K) |
| Feed-forward / MoE | 4 dense FFNs, 8 no-FFN layers, 28 Latent MoE layers (`512` MXFP4 routed experts, `top_k = 10`, `latent = 768`, `n_ff_exp = 4096` + 1 BF16 shared expert), `(max(0, 16 * tanh(x / 16)))^2` activation |
| Speculative decoding | Embedded MTP layer (`blk.40`) with zero-recompute per-token GDP state rollback, Q4_0 SoA shadow draft head (`453 MB`, BF16 exact verify head), and single-pass GPU argmax/confidence drafting (`--speculative mtp`) |
| Vision (`mmproj`) | Pixtral ViT (30 blocks, `d_vit = 2048`, 2D RoPE, SwiGLU) + 2×2 spatial merger + GELU projector + `[IMG_BREAK]` / `[IMG_END]`, OpenCV `cv2.INTER_CUBIC` (`a = -0.75`, longest-edge `1540`, round-half-even, align `28`), auto-discovered from `mmproj*.gguf` alongside the model |
| Chat / Reasoning / Tools | Exact Mistral 5 chat template (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[INST]`/`[/INST]`, `[THINK]`/`[/THINK]`, `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_RESULTS]`, `[IMG]`) + Gufo component prefix cache |

## Benchmarks (AMD Strix Halo `gfx1151`, ROCm 10.1, 124 GiB RAM)

Measured on `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`56.19 GiB` resident GPU weights incl. `453 MB` Q4_0 MTP draft head) + `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (`3.15 GiB`):

| Workload / Metric | Result | Notes |
|---|---|---|
| Cold model load (56.19 GiB MXFP4+BF16+Q4 draft) | **22.5 s** | Streamed via `WeightUpload` + GPU AoS→SoA MXFP4 repack + Q4_0 draft head |
| Prompt prefill (`pp512`, trunk only) | **751.3 tok/s** | 681.5 ms — auto-tuned `hipBLASLt` + RDNA 3.5 WMMA grouped MXFP4 MoE |
| Prompt prefill (`pp512`, MTP sync on) | **720.8 tok/s** | 710.3 ms (3.75× faster than initial baseline) |
| Prompt prefill (`pp1024`, MTP sync on) | **770.9 tok/s** | 1328.4 ms (`kMaxPrefillChunk = 1024`, BF16 MoE mid buffer) |
| Decode (`--speculative off`, `--dense-quant bf16`) | **19.2–19.9 tok/s** | 51.0–52.0 ms/tok (`56.19 GiB` weights) |
| Decode (`--speculative mtp --mtp-drafts 3`, `--dense-quant bf16`) | **35.32 tok/s** | `cf=0.50`, 71.2% acceptance, 2.67 tok/round |
| On-the-fly `--dense-quant q8` (`52.50 GiB`, `-3.7 GiB`) | **28.6 / 46.77 tok/s** | no-MTP (`31.4` boost) / MTP `d=3 cf=0.50`; `pp1024`: **738.3 tok/s** |
| On-the-fly `--dense-quant q4` hybrid (`51.11 GiB`, `-5.1 GiB`) | **36.3 / 49.45 tok/s** | no-MTP (`41.4` boost) / MTP `d=4 cf=0.65` (`48.1` at `d=3`); `pp1024`: **740.3 tok/s** |
| Live `gufo serve llm` (`--speculative mtp --mtp-drafts 3`, `bf16`) | **33.6–38.6 tok/s** | Coding (`256` tok): **36.9 tok/s** (`67.1%` acc); Reasoning: **33.6 tok/s**; Tools: **38.6 tok/s** |
| Long context (`4815` tokens > `2048` sparse threshold) | **PASS** | Exact needle retrieval via Lightning Indexer + GPU Radix Top-2048 + Sparse MQA |
| Component RAM prefix cache restore | **0.88 ms** | `4096` cached tokens on `4815`-token multi-turn follow-up: `36.39 s → 5.64 s` |
| Pixtral Vision (`mmproj` BF16) | **1.81 s / 4.84 s** | Synthetic PNG (`111` prompt tok) / real JPEG (`276` prompt tok) |
| AMDGPU `gfx1151` kernel codegen | **0 spills / 0 B scratch** | Verified across all HIP kernels (`llvm-readelf --notes`) |

## Installation & Build

Requires Gufo Extension API `>= 0.3.111` (`v0.43.0+`), ROCm/HIP (`gfx1151`), `hipBLAS`, `hipBLASLt`, and `icu-uc`.

### Via `gufo extension install`

```bash
gufo extension install https://github.com/accemlcc/nemochonk-gufo-extension
```

### Direct CMake Build (inside a Gufo checkout)

```bash
cmake -S /path/to/gufo -B build/nemochonk -G Ninja \
  -DENGINE_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGUFO_EXTENSIONS=nemochonk \
  -DGUFO_EXTENSION_DIRS=/path/to/nemochonk-gufo-extension \
  -DGUFO_EXTENSIONS_FROM_LOCK=OFF \
  -DBUILD_TESTING=ON

cmake --build build/nemochonk --target gufo nemochonk_tests --parallel
ctest --test-dir build/nemochonk -R '^nemochonk\.' --output-on-failure
```

## Usage

### Serve OpenAI-compatible API (with MTP + auto-discovered Pixtral Vision)

Place `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` and `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` in the same directory (or pass `--mmproj /path/to/mmproj.gguf`):

```bash
gufo serve llm \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --context 32768 \
  --speculative mtp \
  --mtp-drafts 3 \
  --reasoning-effort high
```

### Provider Options

- `--mtp-drafts <1..7>`: Maximum tokens proposed per embedded MTP (`blk.40`) step (default `3`; confidence cutoff `0.50`).
- `--reasoning-effort <low|high|max>`: Default `reasoning_effort` in `[MODEL_SETTINGS]` when the request does not specify one (default `high`).
- `--dense-quant <bf16|q8|q4>`: On-the-fly GPU quantization of the BF16 dense projections at model load time (default `bf16`). `q8` quantizes all BF16 projections + `output.weight` to Q8_0 SoA (`-3.7 GiB`, ~lossless); `q4` uses a hybrid layout (large GDP/FFN/shared-expert matrices in Q4_0 SoA, sensitive MQA/latent/`ssm_alpha`/`ssm_beta`/`eh_proj`/`output.weight` in Q8_0 SoA, `-5.1 GiB`). Prefill (`N > 8`) dequantizes on the fly into a shared scratch buffer and runs auto-tuned `hipBLASLt` BF16 GEMM.

### One-shot CLI Prompt

```bash
gufo prompt \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --speculative mtp --mtp-drafts 3 \
  --prompt "Explain Gated DeltaProduct in three bullet points."
```

## Model Weight License

This extension code is licensed under Apache-2.0 (see [LICENSE](LICENSE)). The model weights (`NemoChonk-Nano-95B-A7B-Preview`) are distributed separately by Mistral AI / ggml-org under the **Mistral 5 Ecosystem Open Weight License** (`LICENSE.md` in the model repository).
