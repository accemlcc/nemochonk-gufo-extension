# Long-context attention on Strix Halo

Measured 2026-12-18 on AMD Ryzen AI Max+ 395, Radeon 8060S (gfx1151),
ROCm 10.1 and Gufo v0.43.0. The model was NemoChonk-Nano-95B-A7B-Preview
MXFP4 with Q4 hybrid dense projections and embedded MTP. The serving unit
was stopped during the test.

The combined mode improved the median greedy rate by 11.1% and the final
512-token prefill rate by 53.0% (267.4 to 409.2 tokens/s). Paired MQA
slowed single-token decode in isolation, so the combined mode only uses it
for batches larger than eight. The other two optimizations are parallel
radix selection and 4-key tiles with up to four queries per wave.

## Reproduction

From the directory containing the evaluation probe, with MODEL pointing
to the GGUF, run

```bash
./nemochonk_eval_probe "$MODEL" --quant q4 --profile-long \
  --context 91155 --attention all --compare
```

The probe built one synthetic 90,643-token prefix in combined mode in
167.41 seconds (541.44 tokens/s). Every variant started with a copy of
that same state. The first and third passes used the order shown below,
and the second reversed it. The final greedy continuation started at
position 91,200 after the fixed profiling operations and instruction suffix.
This comparison measures continuation costs. It does not establish quality
equivalence over separately computed histories or predict chat throughput
for a different acceptance rate, sampler or prompt.

## Measurements at 91,155 tokens

The first table gives mean wall times over the two passes without HIP events. Prefill covers the final 512 tokens. Decode includes MTP synchronization. Verify excludes Keep. Draft requests up to three proposals with no confidence cutoff. All times are milliseconds per operation.

| Mode | Prefill 512 | Decode 1 | Verify 4 | Draft |
|---|---:|---:|---:|---:|
| `baseline` | 1914.62 | 32.25 | 53.13 | 10.96 |
| `topk` | 1863.29 | 29.69 | 50.78 | 10.01 |
| `tiled` | 1349.96 | 32.31 | 49.11 | 11.14 |
| `paired` | 1854.05 | 32.71 | 52.86 | 11.09 |
| `all` | 1251.26 | 29.48 | 46.97 | 9.92 |

The greedy phase uses no HIP events in any pass. It includes draft, verification, commit, and host argmax. Each run is limited to 16 rounds with up to three proposals and a confidence cutoff of 0.50.

| Mode | ms/round, median | ms/round, range | tok/s, median | Accepted / proposed, total |
|---|---:|---:|---:|---:|
| `baseline` | 62.76 | 62.56–63.37 | 43.82 | 84 / 113 |
| `topk` | 59.48 | 59.15–59.53 | 46.23 | 84 / 114 |
| `tiled` | 59.25 | 59.21–59.55 | 46.41 | 84 / 112 |
| `paired` | 63.32 | 63.11–64.35 | 43.43 | 84 / 116 |
| `all` | 56.51 | 56.39–56.84 | 48.67 | 84 / 115 |

All 15 runs produced the same 44 greedy tokens.

## HIP events in the first pass

Each pair shows the baseline and combined mode, in milliseconds summed over the layers within one operation.

| Operation | Indexer scoring | Top-K | MQA |
|---|---:|---:|---:|
| `prefill512_sync` | 879.335 → 323.029 | 84.232 → 35.074 | 129.715 → 84.402 |
| `decode1_sync` | 2.037 → 1.854 | 3.097 → 0.530 | 2.018 → 2.008 |
| `verify4` | 6.545 → 2.797 | 3.128 → 0.523 | 1.739 → 1.727 |
| `mtp_draft` | 0.710 → 0.622 | 1.117 → 0.180 | 0.789 → 0.794 |

## Recorded 90K agent turn MTP replay (`--quant q4 --attention all` + cache-only MTP sync)

Replayed against three recorded 90K–91K agent turns (1,729 total continuation tokens) using `--mtp-replay` after adding cache-only MTP synchronization (`Keep` skips `wq`/attention/MoE and drops to `0.45–0.56 ms/round`) and `--mtp-policy conservative` (cumulative prefix probability with `0.90` continuation cutoff):

| Turn (prompt + continuation) | Previous live (`baseline`, `d=3 classic`) | `d=3 classic` | `d=1 classic` | `d=2 classic` | `d=2 conservative` | `d=3 conservative` |
|---|---:|---:|---:|---:|---:|---:|
| `r42` (`90,725 + 379`, `40.1%` acc) | `27.7 tok/s` | `35.84 tok/s` | `38.49 tok/s` | `37.36 tok/s` | **`38.92 tok/s`** | `38.57 tok/s` |
| `r86` (`91,155 + 358`, `49.1%` acc) | `30.2 tok/s` | `38.62 tok/s` | `39.46 tok/s` | `39.60 tok/s` | **`40.54 tok/s`** | `40.33 tok/s` |
| `r18` (`89,718 + 992`, `53.7%` acc) | `32.1 tok/s` | `40.72 tok/s` | `42.35 tok/s` | `42.32 tok/s` | `43.11 tok/s` | **`43.14 tok/s`** |
| **Weighted mean (`1,729` tokens)** | *~30.5 tok/s* | `39.11 tok/s` | `40.83 tok/s` | `40.56 tok/s` | **`41.58 tok/s`** | **`41.46 tok/s`** |
