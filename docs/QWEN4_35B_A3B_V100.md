# Qwen4-35B-A3B on two Tesla V100s (q4_lite, GGUF)

Qwen4-35B-A3B is the first published model at the shape the engine calls `q4_lite`: hidden 2048, 40 layers
in ten groups of three Gated DeltaNet layers and one Qwen Sparse Attention layer, 256 routed experts with 8
active plus one shared, expert width 512, four hyper-connection streams with rank 256, and a 20B n-gram
("engram") table read as the per-layer embedding. The engine has the shape
(`include/strata/core/geometries/q4_lite.hpp`); the published Unsloth GGUF needs one conversion first.

The launch profile uses two 16 GB V100s and Unsloth UD-Q4_K_XL with MTP. The original single-card
measurements are included at the end for reference.

## Build

```sh
cmake -S . -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
      -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 8
```

`-DSTRATA_GEOMETRY=q4_lite` selects the shape (cmake/strata_geometry.cmake); without it the build is
Flash-Next's and is unchanged.

## Prepare the GGUF

```sh
# 1. the 40-block trunk view (drops blk.40 and the engram table; splits the merged tensors)
python tools/qwen4_split_gguf.py \
    --gguf Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --out  qwen4-35b-a3b-trunk40.gguf

# 2. the native pack (dense weights, tokenizer, expert table; the expert bytes stay in the GGUF)
python tools/iq_pack.py --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16

# 3. the expert ranking (40 layers x 256 experts)
python tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile.bin

# 4. optional, after representative traffic: rank the experts the runs really used. Add
#    `--dump-routing routes.bin` to the engine, send a few real requests, then:
python tools/make_profile.py --no-base --n-layer 40 --n-expert 256 routes.bin --out expert-profile.bin
```

`--ple-gguf` points at shard 2 (the file that holds `per_layer_token_embd.weight`), and
`--native-dense-gguf` names the trunk view.

The dual-card profile expects a runtime MTP pack at the path passed to `--mtp`. The GGUF sidecar
can be converted with [`tools/mtp_qwen4_rt.py`](../tools/mtp_qwen4_rt.py). Set `tokenizer` to the
tokenizer directory for the same model.

## Start Qwen4-35B-A3B

Set the model paths and GPU indices in [the dual-V100 profile](qwen4-35b-a3b-v100-x2.json) and set
`STRATA_API_KEY` for the configured LAN bind. The tested host uses GPU 1 for layers 0–19 and GPU 2
for layers 20–39. From the repository root, run

```sh
./scripts/start-strata-qwen4-35b.sh
```

## Dual-V100 prefill tuning

The profile reads prompts through the batched prompt path (`--short-read 0`). The chat template and the
tokenizer are the pack's (`qwen4` pre-tokenizer, 248,320-token vocabulary).

Commit [`7072bb20d`](https://github.com/chenjxdev/Strata-v100x2/commit/7072bb20d32992c0b4c78eabf0e301575e6427b9)
fixed the q4_lite batched path's attention and expert dimensions, including the FP16 expert
fallback. Qwen4-35B-A3B uses 16 query heads and 512-wide experts. The earlier code used Flash-Next
dimensions in parts of that path, which could produce incorrect replies or non-finite logits.

The measurements used the repaired binary, the same pair of V100s with the layer split at 20,
`--prefill 3072`, FP16 KV, `--kv-resident 20480`, and MTP with `--mtp-max-t 3`.
Each measurement read 31,538 tokens with zero prefix reuse, and both runs at each setting
returned `56` to the final question, “What is 7 multiplied by 8?”

| `--prefill-pipe` | Planned chunk size | Cold prefill samples (tok/s) | Mean (tok/s) |
| --- | ---: | ---: | ---: |
| `2` | 512 tokens, about 62 chunks | 1,383.6 / 1,390.1 | 1,386.9 |
| `1536` | 3,072 tokens, about 11 chunks | 3,488.5 / 3,507.8 | 3,498.2 |

[The planner](../src/prefill/prefill.cpp#L2609-L2677) treats values above 1 as `b/a`, the fixed
cost of processing one chunk expressed in units of per-token compute. Both settings ran a
two-stage pipeline. The higher estimate selected larger chunks for these long prompts and
reduced repeated expert transfers, dequantization, and hand-offs. The planner also considers
the buffer limit and prompt length, so different workloads can select different chunk sizes.

Compare settings with the same build, GPU order, KV format and MTP configuration. Put a unique
prefix on each benchmark request and confirm `0 reused` in the engine log. Measure the prompt
read separately from token generation. Keep a short marker-recall test and a long prompt with
a question at the end in the comparison so a faster run also has to produce the expected answer.

The deployed setting passed both marker phrasings in all nine requests and correctly answered
the 31K context test. A replay of the original 35,862-token ZCode request read its prompt at
3,159.4 tok/s with zero prefix reuse. Replay checks also verified that responses addressed the
HTML attachment and that the streamed response completed.

## Agent tool-call continuation

The launch profile enables `reasoning_close_retry` and
`tool_call_continuation`. The server closes an otherwise empty reasoning-only
reply once. If the model emits EOS in an already streamed native tool call,
it can resume the exact token prefix with the same call ID and original
output limit. The termination record separates the engine's finish and EOS
token from request stop strings and unfinished parser states.

## Historical single-card measurements

One Tesla V100-PCIE-16GB at PCIe 3.0 x4, Unsloth UD-Q4_K_S, 32K context, int8 KV, the engram table
locked in RAM, `--short-read 0`, thinking off, temperature 0. Single runs, not medians. Rows marked
"decode windows" are from the earlier profile that read prompts through `--short-read`.

| Test | Result |
| --- | ---: |
| chat, 128-token replies (three prompts) | 78.5 / 83.9 / 100.3 tok/s decode with `STRATA_QFUSE`; 73.1 on a 1.3K-token agent turn (base without it: 66.4 / 75.3 / 73.6 / 68.3) |
| 3,201-token prompt, decode windows | 167.9 tok/s read (19.1 s), 34.4 tok/s on its 24-token reply |
| 12,655-token prompt, decode windows | 222.8 tok/s read (57.5 s) |
| 2,048 / 8,192 / 32,768 / 65,536-token prompts, final profile (direct protocol) | 1,536 / 2,939 / 3,064 / 3,054 tok/s read |
| 4,146 / 8,789 / 29,497 / 65,534-token prompts, final profile (HTTP, 64-token replies) | 2,215 / 2,379 / 2,938 / 2,889 tok/s read; 79.6 / 77.3 / 73.7 / 60.2 tok/s decode |
| 32,768 tokens, `--prefill 8192`, `STRATA_SELECT_SIMT` off / on | 2,966 / 3,064 tok/s read (11.05 / 10.70 s) |
| 65,536 tokens, `--prefill 2048` / `8192` | 1,588 / 2,841 tok/s read (41.3 / 23.1 s; `STRATA_SELECT_SIMT` raises the 8,192 row to 3,054) |
| 65,536 tokens, expert cache 3,020 / 3,711 slots | 2,841 / 2,849 tok/s read: no prefill gain |
| expert cache, 3.2K read | 72.4 % hits (5,352 / 7,397) |
| expert cache, first short window | 67.1 % hits (613 / 914) |
| MTP Q2_0 drafter on vs off | 45.5 vs 58.5 tok/s (the drafter's 1.36 GiB cuts the cache from 6,590 to 5,831 slots) |

The capacity is real: 6,590 of the 10,240 (layer, expert) pairs fit the card (11.58 GiB). The profile in this
run is a uniform ranking; `--expert-profile-save` lets the engine learn the ranking from real traffic.

### Decode tuning (interleaved A/B, two rounds, medians)

The four numbers are the three short chats and the 1.3K-token agent turn, in tok/s.

| Knob | Base | With | Verdict |
| --- | --- | --- | --- |
| `STRATA_QFUSE=1` (the q4_opt default: producers write their consumer's q8_1 image) | 66.4 / 75.3 / 73.6 / 68.3 | 78.5 / 83.9 / 100.3 / 73.1 | kept: +7-36%, the largest single decode knob |
| `STRATA_HC_V100=1` (the fork's one-launch V100 hyper-connection read, now at rank 256) | 61.2 / 68.0 / 69.2 / 64.0 | 66.2 / 73.5 / 73.7 / 68.1 | kept: +5-8% on all four |
| `STRATA_VERIFY_ECAP=16` (on top of HC) | 66.2 / 73.5 / 73.7 / 68.1 | 64.1 / 73.4 / 73.6 / 68.5 | not kept: -3% on the first request, neutral after, and it changes the output |
| `STRATA_POOL_DEP=1` (on top of HC) | 66.2 / 73.5 / 73.7 / 68.1 | 66.5 / 73.7 / 73.0 / 68.4 | not kept: within the run-to-run noise |
| expert profile: uniform vs traced from `--dump-routing` | first request 56.7 decode / 120.4 read | first request 66.7 / 156.2; later turns +3-7 % | kept: a low-diversity workload's traces place the hot experts before the first turn |

`STRATA_HC_V100=1` and `STRATA_QFUSE=1` are in the single-card experiment config.

### Where a decode window goes

`STRATA_DECODE_TIMING=1` on a 128-token code reply: **17.78 ms/token, 1.00 tokens/window**, 93.8 % expert-cache
hits, 0.50 CPU expert entries and 0.00 ms of PCIe per token. The 16.9 ms of GPU work: resident expert products
7.57, hyper-connection read 2.62, router/plan/doorbell 1.75, GDN q8+qkv 1.44, shared expert + quant 1.31,
output projections 0.88, LM head 0.67, QSA attention 0.31, the rest in two pipeline waits. The window is
compute-bound, not PCIe-bound: 320 resident expert products per token.

1Cat-vLLM's Qwen4Exp decode gains come from TP4 with the model in 64 GB of VRAM (everything resident), FP16
tensor-core experts, DFlash2 speculative decode and compiled graphs. On one 16 GB card at x4 the portable
part is the q4_opt family: `STRATA_QFUSE` (on, +7-36 %), then the fused 256x8 router and the 2048-wide BF16
GEMV unrolls, which are not in this fork yet. The TP4 graph work does not transfer.

### Limits of the original single-card measurements

**The batched prompt path is fixed.** It used to produce non-finite logits at this shape because the
prompt expert scratch, the quantized activation rows and the SwiGLU output were sized and indexed by
Flash-Next's hard-coded FF width 640 (gate/up 1,280) instead of the compiled shape's 512/1,024. Those
widths now come from `kCompiledGeometry.n_ff`; the default Flash-Next build keeps 640/1,280. The
FP16 fallback's GU buffer also held T rows instead of the T*K routed rows it is indexed by, and now
holds T*K. The path
streams every non-resident expert once per prompt chunk, so its throughput falls as the chunk shrinks:
`--prefill 2048` reads 64K at 1,588 tok/s and `--prefill 8192` at 2,841 tok/s; `STRATA_SELECT_SIMT=1`
(the tiled FP32 block scorer, already in the daily Flash-Next profile) adds 7.5 % at 64K, to 3,054.
The profile ships both. A larger chunk borrows more cache slots from the expert cache, so the two
settings trade against each other. A V100 that reaches its 83 C limit downclocks hard; all numbers
above start below 60 C or 61 C. See
[the benchmark report](../benchmarks/2026-12-07-q4lite-batched-prefill.md) for the method and numbers.
`STRATA_MMQ_KQ=1` (the K-quant MMQ prompt kernels) measured within noise of the FP16 path on this card.

The original single-card measurements predate that repair: they used the decode-window path at about
170-220 tok/s, because the batched prompt path (the default, or `--short-read 0`) produced non-finite
logits. The dual-V100 profile uses the repaired batched prompt path.

- **The single-card experiment ran with MTP off.** The Q2_0 drafter loads and drafts, but its VRAM takes 759 expert slots
  from the cache and the net decode is slower (45.5 against 58.5 tok/s). A larger card or a pruned drafter
  could change that; it was not measured here.
- **Vision is not enabled.** `mmproj-F16.gguf` is downloaded, but the fork's 0.1.45 `strata-vision` reader
  has not been validated with Qwen4's `qwen3vl_merger` projector. Text only.
- The link is PCIe 3.0 x4 (2.9 GB/s measured); the expert streaming share and the prefill rates are for
  that link. A x16 slot will read prompts faster.
- The single-card experiment used the model's sampling defaults (temperature 1.0, top_p 0.95, top_k 20); the
  reasoning level is `low` there and can be changed per request (`off`, `low`, `high`, `xhigh`).

## What changed

- `include/strata/core/geometries/q4_lite.hpp` + `cmake/strata_geometry.cmake`: the shape is a build
  selection, as upstream does it; the default remains Flash-Next, byte for byte.
- The q4_lite config turns on `STRATA_QFUSE` (the q4_opt default): producers write their consumer's q8_1
  image, removing the separate quantize passes; +7-36 % decode here.
- The kernels and prefill host that restated Flash-Next's dimensions now read `kCompiledGeometry`
  (`n_embd`, `n_ff`, `hc_lr`, `ssm_v_heads`, `n_expert`, `n_expert_used`, `n_layers`); the top-k is no
  longer 10 in the prompt router/combine, and the prefill ring/layout checks use the compiled shape.
- `include/strata/kernels/ngram.hpp` + `src/kernels/ngram.cpp`: the PLE head width follows the shape
  (128 for q4_lite) and the hash constants (`layer_multipliers`, `head_vocab_sizes`, `head_offsets`) are
  read from the model file instead of Flash-Next's baked-in table.
- `include/strata/core/family_layout.hpp`: Qwen4's in-file MTP block is accepted for `qwen4exp`, and the
  trunk view and the published 41-block file both load.
- `tools/qwen4_split_gguf.py`, `tools/mtp_qwen4_rt.py`, `tools/make_profile.py --n-layer`,
  `tools/strata_tokenizer.py` (`qwen4` pre-tokenizer), `serve/frontend.py` (`{% generation %}` tags), and
  `tools/test_qwen4_split_gguf.py` (passes: the merged tensors become the canonical pairs, byte for byte).
