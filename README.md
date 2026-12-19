# nemochonk-gufo-extension

Standalone [Gufo](https://github.com/gufo-org/gufo) source extension for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**, targeting [`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) on AMD ROCm / RDNA 3.5 (`gfx1151` Strix Halo).

## Highlights

- **Up to `1,266.5 tok/s` prefill (`pp1024`) and `54–62 tok/s` MTP decode** (`q4` hybrid, `attention=all`, `kv_cache=fp8`) on a single Strix Halo (`gfx1151`).
- **Native Mistral 5 FP8 (`E4M3 + UE8M0`) KV (`528 B/tok`) & Indexer-K (`132 B/tok`) cache** (default): `-48.4%` KV/indexer VRAM and disk-cache footprint (`~2.90 GiB` per 512K session vs `~5.63 GiB` in FP16) and `2×` faster 91K single-token indexer scoring (`0.82 ms`).
- **Embedded MTP (`blk.40`) speculative decoding** with a 131K Q4 shortlist draft head, calibrated cost-based stopping policy (`--mtp-policy cost`), and O(1) per-token GDP state rollback.
- **Full RDNA 3.5 (`gfx1151`) custom kernel stack**: chunkwise-WY WMMA GDP prefill, direct Q4/Q8 → FP16 WMMA dense GEMM (zero BF16 weight scratch), `int8 + v_dot4` small-batch & `BN=32` FP16 WMMA grouped MXFP4 MoE, FP16 WMMA + Split-KV MQA Flash-Attention, and fused 3-stream Hyper-Connections.
- **Zero spills across all 180 HIP kernels** (`0` VGPR/SGPR spills, `0 B` scratch via `llvm-readelf --notes`), plus Pixtral Vision (`mmproj`) and Gufo component prefix/disk caching.

## Quick Start

Install the extension into Gufo:

```bash
gufo extension install https://github.com/accemlcc/nemochonk-gufo-extension
```

Place `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` and `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` in the same directory (auto-discovered, or pass `--mmproj /path/to/mmproj.gguf`), then serve the OpenAI-compatible API:

```bash
gufo serve llm \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -c 524288 \
  --dense-quant q4 \
  --nemochonk-attention all \
  --kv-cache fp8 \
  --speculative mtp \
  --mtp-drafts 5 \
  --mtp-policy cost \
  --reasoning-effort high
```

> For near-lossless all-Q8 dense projections (`+1.39 GiB` weights), switch to `--dense-quant q8 --mtp-policy conservative --mtp-drafts 3` (on Q8, `conservative d=3` currently outperforms `cost`).

One-shot CLI prompt:

```bash
gufo prompt \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --dense-quant q4 --nemochonk-attention all --kv-cache fp8 \
  --speculative mtp --mtp-drafts 5 --mtp-policy cost \
  --prompt "Explain Gated DeltaProduct in three bullet points."
```

## Benchmarks (AMD Strix Halo `gfx1151`, ROCm 10.1, 124 GiB RAM)

Measured on commit `c06cc01` with `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, `--attention all`, and `--kv-cache fp8`.

### Short-Context & Speculative Sweep (`nemochonk_eval_probe`)

| Metric | `q4` (Hybrid) | `q8` (All-Q8) |
| --- | ---: | ---: |
| Resident weights (`131K` draft / `262K` sweep) | `50.89 / 51.11 GiB` | `52.29 / 52.50 GiB` |
| Prefill `pp512` (`--bench 40` / `--profile`) | **`1,035.0 tok/s`** (`494.7 / 499.1 ms`) | `950.6 tok/s` (`538.6 / 540.6 ms`) |
| Prefill `pp1024` (`--bench 40` / `--profile`) | **`1,266.5 tok/s`** (`808.5 / 805.6 ms`) | `1,225.6 tok/s` (`835.5 / 833.6 ms`) |
| Decode `tg N=1` (`--profile`) | **`24.66 ms`** | `32.93 ms` |
| Verify `N=4` (breakdown) / `N=7` (`--profile`) | **`39.35 / 56.45 ms`** | `46.82 / 63.71 ms` |
| MTP 1-step (`dv=131072`) | `1.81 ms` | `1.88 ms` |
| `--bench 40` C++ (`no-MTP` / `131K` / peak) | `42.24` / **`54.05`** (`cost d=5`) / **`59.49 tok/s`** (`262K cost d=6`, `90.3%` acc) | `31.16` / `50.18` (`cons d=3`) / `53.73 tok/s` (`64K cons d=3`, `81.2%` acc) |
| `--bench 40` German (`no-MTP` / `131K` best) | `41.34` / **`46.34 tok/s`** (`cost d=3`; `46.22` at `d=5`) | `30.98` / `44.29 tok/s` (`cons d=3`; `44.78` at `64K`) |
| `--bench 40` greedy parity (30 sweeps) | **30/30 `exact=1`** | **30/30 `exact=1`** |

### Long-Context (`91,155` Tokens, Sparse Top-2048, FP8 KV/Indexer-K, Traced)

| Phase | `q4` (Hybrid) | `q8` (All-Q8) |
| --- | ---: | ---: |
| `prefill512_sync` | **`608.94 ms`** (`score 44.21 / topk 26.37 / mqa 22.11`) | `643.36 ms` (`43.00 / 25.70 / 21.20`) |
| `decode1_sync` | **`26.07 ms`** (`0.82 / 0.45 / 0.40`) | `33.95 ms` (`0.80 / 0.42 / 0.39`) |
| `verify4` | **`43.00 ms`** (`2.95 / 0.51 / 0.79`) | `49.74 ms` (`2.85 / 0.49 / 0.76`) |
| `mtp_draft` (3 drafts) | **`6.29 ms`** (`0.31 / 0.17 / 0.16`) | `6.47 ms` (`0.31 / 0.17 / 0.16`) |
| `greedy` (16 rounds, untraced) | **`56.72 tok/s`** (`48.49 ms/rnd`, `28/39` acc) | `44.90 tok/s` (`54.29 ms/rnd`, `23/35` acc) |

On `q4` at 91K, all 44 `greedy_ids` are bit-identical to FP16 KV (`c50e5a5`), and single-token indexer scoring drops `2×` (`1.63 → 0.82 ms`).

### Serving, Memory & Codegen

- **Live `gufo serve llm`** (`q4`, `512K` context × 2 sessions, FP8 KV, `mtp=5/cost`, Pixtral Vision `3.14 GiB`): cold load `22.7 s`, `64.2 / 122.9 GiB` GPU memory used (`50.3 GiB` host RAM free), `62.0 tok/s` (`69.1%` MTP acceptance) on initial HTTP smoke test.
- **KV + Indexer-K memory** (9 MQA layers: 8 trunk + 1 MTP): `5,940 B/tok` in FP8 (`~2.90 GiB` per 512K session) vs `11,520 B/tok` in FP16 (`~5.63 GiB`, `-48.4%`).
- **Pixtral Vision** (`mmproj` BF16): `1.81 s` (synthetic PNG, `111` prompt tokens) / `4.84 s` (real JPEG, `276` prompt tokens).
- **Kernel codegen**: **180 HIP kernels**, `0` VGPR spills, `0` SGPR spills, `0 B` scratch (`llvm-readelf --notes`).
- For the initial 91K attention-variant comparison baseline (`baseline` / `topk` / `tiled` / `paired` / `all`), see [docs/long-context-91k.md](docs/long-context-91k.md).

## Supported Architecture & Kernel Stack

| Component | Specification & Implementation |
| --- | --- |
| GGUF architecture | `nemochonk` (`gguf:nemochonk`), `d_model = 3072`, `vocab_size = 262144` (`tekken-num3`), NoPE (`context_length = 1,048,576`) |
| Hyper-Connections | 40 trunk layers (`blk.0..39`), `hc_mult = 3`, fused `HcWriteReadRmsNorm` / `HcWriteReadRmsNormPair` with `float4` loads |
| Linear attention (32L) | Gated DeltaProduct (GDP): 24 heads, `d_state = 128`, `v_head_dim = 64`, `r = 3` Householder updates/tok, `conv_kernel = 4`; chunkwise-WY RDNA 3.5 WMMA prefill + register-resident decode |
| Sparse attention (8L) | MQA (16 Q heads, 1 KV head, `head_dim = 256`, NoPE) + Lightning Indexer (4×128, `top_k = 2048`): FP8 (`E4M3 + UE8M0`) cache, parallel radix Top-K, WMMA Flash-Attention prefill, Split-KV FP32 decode/verify |
| Feed-forward / MoE | 4 dense FFNs, 8 no-FFN, 28 Latent MoE (`512` MXFP4 experts, `top_k = 10`, `latent = 768`, `n_ff_exp = 4096` + 1 shared expert), clamped squared ReLU `(max(0, 16 * tanh(x / 16)))^2`; `int8 + v_dot4` small-batch (`N<=8`) & `BN=32` FP16 WMMA grouped prefill (`N>8`), direct Q4/Q8 → FP16 WMMA dense GEMM |
| Speculative decoding | Embedded MTP (`blk.40`), O(1) per-token GDP state rollback, 131K Q4_0 SoA shortlist draft head (`--speculative mtp`), single-pass GPU argmax/confidence |
| Vision (`mmproj`) | Pixtral ViT (30 blocks, `d_vit = 2048`, 2D RoPE, SwiGLU) + 2×2 merger + GELU projector, `[IMG_BREAK]`/`[IMG_END]`, OpenCV bicubic (`a = -0.75`, max edge `1540`, align `28`), auto-discovered `mmproj*.gguf` |
| Chat / Reasoning / Tools | Exact Mistral 5 template (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[INST]`/`[/INST]`, `[THINK]`/`[/THINK]`, `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_RESULTS]`, `[IMG]`) + Gufo component prefix cache |

## Provider Options & Caching

| Option | Values (default) | Description |
| --- | --- | --- |
| `--dense-quant` | `bf16` \| `q8` \| `q4` (`bf16`) | On-the-fly GPU quantization of BF16 dense projections at load time. `q8` quantizes all BF16 projections + `output.weight` (`-3.7 GiB`); `q4` keeps sensitive MQA/latent/`ssm_alpha`/`ssm_beta`/`eh_proj`/`output.weight` in Q8 and large GDP/FFN/shared-expert matrices in Q4 (`-5.1 GiB`). |
| `--kv-cache` | `fp8` \| `fp16` (`fp8`) | KV and Lightning Indexer cache format. `fp8` uses native Mistral 5 `E4M3 + UE8M0` (`528 B/tok` KV, `132 B/tok` Indexer-K). |
| `--nemochonk-attention` | `baseline` \| `topk` \| `tiled` \| `paired` \| `wmma` \| `all` (`baseline`) | Attention and Lightning Indexer kernel path (see table below; the probe uses `--attention`). |
| `--mtp-drafts` | `1..7` (`3`) | Maximum tokens proposed per embedded MTP (`blk.40`) round. |
| `--mtp-policy` | `classic` \| `conservative` \| `cost` (`classic`) | Draft stopping rule: `classic` (per-step cutoff `0.50`), `conservative` (cumulative prefix prob `< 0.90`), or `cost` (calibrated expected-tokens/time ratio from `runtime/mtp_cost.hpp`). |
| `--reasoning-effort` | `low` \| `high` \| `max` (`high`) | Default `reasoning_effort` in `[MODEL_SETTINGS]` when omitted by the request. |

### `--nemochonk-attention` Modes

| Mode | Behavior |
| --- | --- |
| `baseline` | Original scalar radix Top-K, scoring, and MQA kernels. |
| `topk` | Multi-CU parallel radix Top-K (4–40 workgroups/query from `pos >= 8192`), deterministic ascending-index tie-breaking. |
| `tiled` | Reuses historical indexer keys across queries (`IndexerScoreFp8Dec` for `N<5`, FP16 WMMA for `N>=5`). |
| `paired` | Pairs two query heads with shared 128-bit KV loads for FP16 sparse MQA. |
| `wmma` | Single-pass FP16 WMMA Flash-Attention (`N>8`) + Split-KV FP32 MQA (`N<=8`). |
| `all` | Combines `topk`, `tiled`, `wmma`, and prefill-only `paired` (for FP16 KV). |

### Prefix Cache & Gufo Control

- **Disk-cache identity**: `fp8` uses `payload_layout=nemochonk-rocm-v3-fp8-mqa-idx-f32-gdp` (component layout v4) and `fp16` uses `payload_layout=nemochonk-rocm-v2-f16-mqa-idx-f32-gdp` (v3). Different quantization, attention, KV, and MTP modes keep separate cache identities.
- **Reuse verification**: The extension exposes shared system/tools/settings prefixes and stable boundaries before replaceable final user turns. Check `cached_tokens`, `prefill_tokens`, and `ttft_ms` in the server log across follow-up turns.
- **Gufo Control**: See the commented NemoChonk entry in [Gufo Control's example configuration](https://github.com/accemlcc/gufo-control/blob/main/config.example.yaml). Decode executes serially across sessions.

## Build, Tests & Profiling

Requires Gufo Extension API `>= 0.3.111` (`v0.43.0+`), ROCm/HIP (`gfx1151`), `hipBLAS`, `hipBLASLt`, and `icu-uc`.

### Direct CMake Build & CTest

```bash
cmake -S /path/to/gufo -B build/nemochonk -G Ninja \
  -DENGINE_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGUFO_EXTENSIONS=nemochonk \
  -DGUFO_EXTENSION_DIRS=/path/to/nemochonk-gufo-extension \
  -DGUFO_EXTENSIONS_FROM_LOCK=OFF \
  -DBUILD_TESTING=ON

cmake --build build/nemochonk --target gufo nemochonk_tests nemochonk_eval_probe --parallel
ctest --test-dir build/nemochonk -R '^nemochonk\.' --output-on-failure
```

This runs `3/3` tests: `nemochonk.chat_template` (CPU), `nemochonk.kernels` (GPU, incl. FP8 KV/indexer, WMMA/Split-KV MQA, Q4/Q8 WMMA, and MXFP4 MoE), and `nemochonk.vision` (GPU). To test the real GGUF tokenizer without GPU weights:

```bash
NEMOCHONK_TEST_GGUF=/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  ctest --test-dir build/nemochonk -R '^nemochonk[.]chat_template$' -V
```

### Benchmarking with `nemochonk_eval_probe`

On systems with a small default `ulimit -l` (e.g. `8 MiB`), launch standalone full-model GPU binaries with `LimitMEMLOCK=infinity` (for example via `systemd-run --user --wait --pipe --collect --property=LimitMEMLOCK=infinity`) and stop any competing server first:

```bash
PROBE=build/nemochonk/extensions/build/nemochonk/build/nemochonk_eval_probe
MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf

# Short-context breakdown (pp512, pp1024, tg N=1, verify N=1..7, MTP draft sweep)
"$PROBE" "$MODEL" --quant q4 --attention all --kv-cache fp8 --profile

# Prefill + MTP policy/vocab sweep with exact greedy parity check
"$PROBE" "$MODEL" --quant q4 --attention all --kv-cache fp8 --bench 40

# Traced 91K long-context profile (add --wall-only to omit HIP events, or omit --context for 512..256K sweep)
"$PROBE" "$MODEL" --quant q4 --profile-long --context 91155 --attention all --kv-cache fp8

# Compare attention variants from a cloned shared prefix
"$PROBE" "$MODEL" --quant q4 --profile-long --context 91155 --compare
```

## License

This extension code is licensed under the MIT License (see [LICENSE](LICENSE)). The model weights (`NemoChonk-Nano-95B-A7B-Preview`) are distributed separately by Mistral AI / ggml-org under the **Mistral 5 Ecosystem Open Weight License** (`LICENSE.md` in the model repository).
