---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- qwen4
- gguf
- quantized
- amd
- strix-halo
- gfx1151
- loom
- dflash2
- mtp
- ciru
---

# Qwen4 35B A3B · Ciru MASTERCLASS v6.1

![Ciru MASTERCLASS v6.0 on AMD Strix Halo](assets/masterclass-v6.png)

Ciru MASTERCLASS v6.0 is a **100% 0-ULP lossless** drop-in text and vision release tuned for AMD Strix Halo with HRX / Loom. It pairs the v5.7 Wave32 G4 core (exact Col-GPTQ + Hessian CD, per-expert routed-cone MoE calibration, pure-coding `lm_head`, exact Q8_0 PLE shard, and BF16 vision projector) with a **285.5 MiB Hybrid Q4_K Burst-Gated `B=8 -> B=16` DFlash2 drafter**, **16-slot calibrated Logistic Dinkelbach verify-width selection**, **98K shortlist Wave32 G4 draft LM-head**, and **0-ULP bit-exact `M=1..16` verification parity**.

**v6.1** keeps v6.0's weights and kernels and changes how it serves: a 16-slot agent prefix cache on every preset, an 8K-prefill preset for lower memory use, and an opt-in `vision-dflash-64gb` preset for 64 GB machines.

All existing v5.7 presets (`vision-mtp-1m-c8`, `he-fast-c32`, `he-fast-c64`, etc.) and the `1207` MTP-3 draft remain co-resident and unchanged for high-concurrency (`c=32`) serving.

**[Full v5.2 -> v5.7 -> v6.0 Research Report & Charts (rcs.ciru.ai)](https://rcs.ciru.ai/research/ciru-masterclass)**

---

## v6.1 Patch Notes (Agent Cache, 8K Prefill Option, Opt-In 64 GB Mode)

### Agent prefix cache on every preset

Every preset sets `prefix_cache_capacity: 16`. Left automatic, Loom 0.3.0 keeps only 2 saved prefixes, so an agent that resends its whole history re-reads most of it each turn. This setting works on stock Loom 0.3.0.

Ciru's patched Loom (below) also saves a checkpoint at the end of each long prompt. In a 12-turn agent replay, every turn resumed within 770 tokens of the previous prompt's end, and 79.8% of all prompt tokens came from the cache.

### 8K prefill option (`vision-dflash-1m-c8-prefill8k`)

The default flagship keeps 16,384-token prefill chunks for the fastest bulk prefill. `--preset=vision-dflash-1m-c8-prefill8k` reads prompts in 8,192-token chunks instead: it frees about 11 GiB of working memory and shortens how long other streams pause while a long prompt is read, for 1–3% of bulk prefill speed.

| Prompt tokens (uncached) | `vision-dflash-1m-c8` (16K, default) | `vision-dflash-1m-c8-prefill8k` |
|---|---:|---:|
| ~16–20K | 3,941 tok/s | 3,893 tok/s |
| ~33–45K | 3,920 tok/s | 3,830 tok/s |
| ~66–79K | 3,868 tok/s | 3,756 tok/s |

### Opt-in 64 GB mode (`vision-dflash-64gb`)

Off unless you start it. It keeps every weight at full quality and fits a 64 GB Strix Halo:

| Kept | Left out |
|---|---|
| G4 core and exact Q8_0 PLE | MTP-3 draft (not loaded; DFlash2 is faster) |
| Hybrid Q4_K DFlash2 drafter (`draft_depth = 15`) | 8-, 32- and 64-row presets |
| BF16 vision projector | 1M context (each request holds up to 256K) |
| 4 rows, 4K prefill chunks, 16 prefix slots | |

`--memory_bytes=40802189312` caps Loom's pool at 38 GiB. Loom reads the 20.3 GiB PLE table through the file cache, outside that cap, so the whole server stays under 58.3 GiB. Measured on Sozo: four concurrent requests of 95K–123K prompt tokens all finished, peaking at 34.7 GiB pool plus 15.9 GiB of PLE in cache (50.6 GiB total). A 76K-token prompt prefilled at 3,773 tok/s.

Let the GPU map at least 40 GiB, e.g. kernel parameter `ttm.pages_limit=10485760`.

```bash
loom-serve --model=./ciru-masterclass/model.json \
  --preset=vision-dflash-64gb \
  '--device=amdgpu://?completion_spin_ns=4294967295' \
  --pool_backing=elastic --memory_bytes=40802189312 \
  --listen=127.0.0.1:8080 --heartbeat_ms=1000
```

[v6.1 Sozo receipt](benchmarks/v61-cache-64gb-sozo.json)

## v6.0 Patch Notes (Hybrid Q4_K Burst-Gated `B=16` DFlash2 & 0-ULP `M=1..16` Parity)

### Sealed Single-Stream A/B Results (AMD Strix Halo 128 GB · Loom 0.3.0)

Matched sealed 6-prompt suite on Sozo (AMD Ryzen AI Max+ 395 · 128 GB unified · `max_tokens = 256`, `temperature = 0`, `enable_thinking = False`, `1,530` post-first tokens). Every v6.0 output is verified **6/6 bit-exact (0-ULP)** against both Plain AR (`M=1`) and v5.7 `1207` MTP-3:

| Workload | Plain AR (`vision-ar`) | v5.7 `1207` MTP-3 (`vision-mtp-1m-c8`) | v6.0 DFlash2 (`vision-dflash-1m-c8`) | vs. v5.7 | vs. AR | Greedy Parity |
|---|---:|---:|---:|---:|---:|:---:|
| **Code** (Dijkstra w/ `heapq`) | 78.45 tok/s | 141.55 tok/s | **172.19 tok/s** | **+21.6%** | 2.19× | 0-ULP Exact |
| **Math** (Ridge derivation) | 80.54 tok/s | 157.23 tok/s | **215.51 tok/s** | **+37.1%** | 2.68× | 0-ULP Exact |
| **JSON** (4-node cluster spec) | 80.55 tok/s | 159.18 tok/s | **178.47 tok/s** | **+12.1%** | 2.22× | 0-ULP Exact |
| **Prose** (WHT PTQ essay) | 79.70 tok/s | 126.36 tok/s | **131.66 tok/s** | **+4.2%** | 1.65× | 0-ULP Exact |
| **Refactor** (`TokenBucketLimiter`) | 80.55 tok/s | 174.45 tok/s | **290.15 tok/s** | **+66.3%** | 3.60× | 0-ULP Exact |
| **Long Context** (8,539-tok retrieval) | 78.92 tok/s | 141.04 tok/s | **188.25 tok/s** | **+33.5%** | 2.39× | 0-ULP Exact |
| **Pooled 6-Prompt TG (1,530 tok)** | **79.78 tok/s** | **148.36 tok/s** | **185.16 tok/s** | **+24.8%** | **2.32×** | **6/6 Exact** |

- **Thinking mode (`enable_thinking=True`, greedy):** **`212.23 tok/s`** vs. `78.28 tok/s` Plain AR (**2.71×**, bit-exact `True`).
- **Default stochastic sampling (`T=1.0, top_p=0.95, top_k=20`, coupled Gumbel-Max):** **`170.78 tok/s`**.
- **Concurrent `c=4` on `vision-dflash-1m-c8`:** **`201.68 tok/s`** aggregate E2E (`65.98 / 69.39 / 67.57 / 55.13 tok/s`).
- **High-concurrency `c=32`:** Use co-resident `he-fast-c32` (`1207` MTP-3, `615.4 tok/s` HumanEvalSweep).

### v6.0 Ablation Ladder (Streaming SSE, 6-Prompt Pooled, 6/6 0-ULP Exact)

| Stage | Pooled TG | Step Latency | Mean Accepted | Parity |
|---|---:|---:|---:|:---:|
| Plain AR (`M=1`) | 79.78 tok/s | 12.53 ms | 1.00 | 6/6 |
| v5.7 Stock (`1207` MTP-3) | 155.09 tok/s | 18.90 ms | 2.93 | 6/6 |
| v6.0 Stage 1: Q8 DFlash2 `B=8` fixed (`%next_mixed` tap) | 159.39 tok/s | 25.53 ms | 4.07 | 6/6 |
| + 98K Shortlist Wave32 G4 Draft Head | 164.50 tok/s | 24.74 ms | 4.07 | 6/6 |
| + 16-Slot Logistic Dinkelbach (Strix Halo calibrated) | 182.27 tok/s | 21.86 ms | 3.99 | 6/6 |
| **+ Hybrid Q4_K Draft + Burst-Gated `B=8 -> B=16`** | **185.80 tok/s** | **22.14 ms** | **4.11** | **6/6** |

### What Changed Under the Hood in v6.0
1. **Exact Qwen4 DFlash2 feature tap (`%next_mixed`):** Tapped Loom’s post-HC mixed attention input (`layer[i+1].attn_boundary.prepare` at layers `[19, 23, 27, 31, 35]`) directly instead of averaging the 4-stream HC residual — cutting tap traffic 4× and jumping acceptance from `2.93` to `4.07+ tok/step`.
2. **0-ULP `M=1..16` target verification parity (`program/kernel/g4g3_vperm_tier.loom`):** Aligned `@g4_dense_dec_grp_m16`’s inner sub-block FMA reduction order with `@g4_dense_dec_grp_le4` (`fma(sum_sb(f*tg), xsc, acc)`), restoring 6/6 + thinking bit-exact parity across all batch sizes `M=1..16` while saving 14 vector multiplies per tile.
3. **Zero-resize burst-gated `B=8 -> B=16` (`K_max = 15`):** Promotes to `B=16` only when a full `B=8` block saturates (`r_prev >= 8`) using 2 `i32` hysteresis words in unused `%carry` header bytes, paired with half-block split-K LDS attention (`@dflash_attn_lds_split`) and `k=15` verbatim history lookup (`290.15 tok/s` refactor).
4. **Calibrated 16-slot Logistic Dinkelbach (`program/kernel/dflash_selector.loom`):** Replaced hardcoded latency constants with Strix Halo’s profiled `verify_le4 / verify_le8 / verify_m16` curve (`15.4–30.3 ms`) and smooth logistic survival calibration, lifting prose (`114.3 -> 131.7 tok/s`) without clipping code/math bursts.
5. **98K+control shortlist Wave32 G4 draft head & Hybrid Q4_K backbone (`parameter/dflash2-qwen4-q4_k.gguf`, 285.5 MiB):** Scores 3,074 vocab groups (`104 MiB` vs `263 MiB`, auto-fallback to full 248K via `draft_vocabulary`) and packs propose-only backbone matrices in GGML `Q4_K` (`cos = 0.9969`) while preserving `fc`, `attn_k/v`, and selector codebooks in `Q8_0`.

[Machine-readable v6.0 DFlash2 benchmark & parity receipt](benchmarks/v60-dflash2-sozo.json)

---

## Run on AMD Strix Halo

Use HRX / Loom 0.3.0 on Linux x86-64 with glibc 2.39 or newer, Python 3.12 or newer and an accessible AMD gfx1151 GPU. Ubuntu 24.04 LTS meets the wheel's OS baseline. The measured hardware used 128 GB of unified memory.

- **Recommended flagship preset (`vision-dflash-1m-c8`):** Up to 1,048,576 context tokens, 8 rows, 16,384-token prefill chunks (`vision-dflash-1m-c8-prefill8k` for 8,192), 16 prefix-cache slots, Hybrid Q4_K Burst-Gated `B=16` DFlash2 (`draft_depth = 15`).
- **64 GB machines (opt-in):** `vision-dflash-64gb` with `--memory_bytes=40802189312`; see the v6.1 notes.
- **Engine (`engine/`):** Loom 0.3.0 plus three Ciru patches: prompt-end prefix cache for agents, tool-call streaming, and wait-or-shed instead of failing when memory runs short. Linux x86_64; patches and checksums included. The 16-slot cache and presets also work on stock PyPI 0.3.0.
- **Co-resident presets:** `vision-dflash` (4 rows, 1M), `vision-dflash-256k` (8 rows, 256K), `vision-mtp-1m-c8` (1207 MTP-3), `he-fast-c32` / `he-fast-c64` (high-concurrency MTP-3), and `vision-ar` (target-only `M=1`).

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'hrx-loom[hf]==0.3.0' huggingface_hub
hf download ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS --local-dir ./ciru-masterclass
python -m pip install --force-reinstall --no-deps ./ciru-masterclass/engine/hrx_loom-0.3.0+ciru.1-py3-none-manylinux_2_39_x86_64.whl
loom-serve --model=./ciru-masterclass/model.json \
  --preset=vision-dflash-1m-c8 \
  '--device=amdgpu://?completion_spin_ns=4294967295' \
  --pool_backing=elastic --memory_bytes=110000000000 \
  --listen=127.0.0.1:8080 --heartbeat_ms=1000
```

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-Ciru-MASTERCLASS","messages":[{"role":"user","content":"Explain why the sky is blue in one paragraph."}]}'
```

| Weight file | Role | GiB |
|---|---|---:|
| `parameter/winner-v5e-core-00001-of-00002.gguf` | G4 core (v5.7, unchanged in v6.0) | 17.59 |
| `parameter/ple-00002-of-00002.gguf` | Exact Q8_0 PLE shard | 20.27 |
| `parameter/dflash2-qwen4-q4_k.gguf` | **v6.0 Hybrid Q4_K DFlash2 draft** | **0.28** |
| `parameter/mtp-foundry-g4.gguf` | MTP draft (`1207`, for `vision-mtp*` / `he-fast-*`) | 0.95 |
| `parameter/mmproj-Qwen4-35B-A3B-BF16.gguf` | BF16 vision projector | 0.84 |

---

## v5.7 Patch Notes (Packer Bug Fix, Per-Expert Calibration & `lm_head` Rebuild)

### What was wrong in v5.2
Auditing v5.2's quantizer (`pack_loom_winner.py`) uncovered a mathematical bug in the block-32 LDLQ error-propagation step alongside two calibration bottlenecks:

1. **Triangular-solve transpose bug in LDLQ (`pack_loom_winner.py`):** During block-32 Hessian error propagation, v5.2 called `torch.linalg.solve_triangular(U_d[j0:j1, j0:j1], err.T, upper=True).T`, solving $U X = E^T$ instead of $U^T X = E^T$ (missing `transpose=True`). That left within-block and cross-block quantization error under-compensated, compounded by single-pass rounding with zero coordinate-descent polishing and no Hessian-aware 4-bit block gain-tier search.
2. **Single shared Hessian across 256 MoE experts:** All 256 routed experts in `ffn_gate_exps` and `ffn_up_exps` (80 tensors, 63% of core weight bytes) shared one global `H_mlp_in` instead of each expert's routed activation cone.
3. **What our ablations caught before shipping:** Simply re-packing every tensor with a prose-heavy calibration corpus and unconstrained OLS row-scale refit (`rs = <w, q>_H / <q, q>_H`, internal candidate v5.6) cut teacher-forced KL by 21%, **but hurt live coding** — dropping 3-pass HumanEvalSweep from `154.00` to `150.33/164` (`-3.67` tasks), slowing `c=32` throughput (`601.3 -> 582.0 tok/s`), and triggering premature EOS stops before closing code fences. Controlled binary-search ablations isolated both causes:
   - OLS row-scale refit on a prose-diluted Hessian unevenly shrank `lm_head` (`output.weight`) row norms and shifted `<|im_end|>` logit bias by `+0.0522` logits relative to v5.2.
   - Re-packing `ffn_down_exps` (`moe_down`, 40 tensors) with pooled/prose-blended Hessians or OLS scale shrinkage degraded specialist 512-dim coding experts (`-5.00` HumanEval tasks, `-60 tok/s` `c=32`, `-3.24 pp` `c=1` MTP acceptance, and `4–8` premature EOS incomplete code fences across 3 passes).

### How v5.7 fixes it (0 extra bytes, faster live decode)
`parameter/winner-v5e-core-00001-of-00002.gguf` (`18,883,861,088` B exact, unchanged in v6.0) upgrades the core weights surgically:

- **Exact Col-GPTQ + Hessian Coordinate Descent + Tier Polish:** Replaced the buggy block triangular solve with exact column-by-column GPTQ error propagation, multi-sweep Hessian coordinate descent, and Hessian-aware 4-bit gain-tier polishing (`beta = 0`, `tau = 1`).
- **Per-Expert Routed-Cone MoE `gate_up` (80 tensors, 11.11 GB):** Calibrated every expert's `2048 × 2048` input Hessian on its own routed tokens across an 80K multi-domain corpus (`w_exp = 0.55`, `a_gu = 384`, `damp = 0.04`, Col-GPTQ + 2 CD sweeps).
- **Upgraded GDN Projections (60 tensors):** Blended 80K Col-GPTQ + 3 CD sweeps (`0.65 H_old + 0.35 H_new`, `damp = 0.05`).
- **Rebuilt Pure-Coding/Reasoning `lm_head` (`output.weight`, 263 MB):** Packed on `100% H_old` (16K coding/math/tools/reasoning, `0%` web prose, `damp = 0.01`), exact Col-GPTQ + Hessian block tier polish + 4 CD sweeps + **variance-matched (`iso_blend`) row scales** (`0.5 * rs_ols + 0.5 * sqrt(<w,w>_H / <q,q>_H)`), preventing row-norm shrinkage and neutralizing `<|im_end|>` logit bias (`-0.0065` vs `+0.0164`).
- **Preserved Clean v5.2 `QSA` (20) & `moe_down` (40):** Retained v5.2's clean per-expert `moe_down` and `QSA` tensors, keeping `0/492` incomplete code fences and full specialist coding sharpness.

### v5.7 vs. v5.2 Verified Results (Same Hardware, Same 1207 MTP Draft)

Matched back-to-back A/B on Sozo (AMD Ryzen AI Max+ 395 · 128 GB unified · Loom 0.3.0-ws128 · `1207` MTP-3) plus 3-pass 8-World Voxel World on Ciru (`120W`, `vision-mtp-1m-c8`, `thinking=low`, `vision=on`):

| Measurement | MASTERCLASS v5.2 (`1207` MTP) | MASTERCLASS v5.7 (`1207` MTP) | Delta |
|---|---:|---:|---:|
| HumanEvalSweep 3-pass mean (`c=32`, 164 × 3) | 154.00/164 (93.90%) · `155, 153, 154` | **154.33/164 (94.11%)** · `153, 155, 155` | **+0.33 tasks (+0.21 pp)** |
| HumanEvalSweep 3-pass total wall time | 299.57 s (`99.86 s`/pass) | **268.24 s** (`89.41 s`/pass) | **-10.5% faster** |
| HumanEvalSweep `c=32` aggregate throughput | 601.32 tok/s | **615.43 tok/s** (`612.3, 612.0, 622.0`) | **+14.1 tok/s (+2.35%)** |
| HumanEvalSweep incomplete fences / errors | 0 / 0 | **0 / 0** | Clean |
| Live 24-prompt `c=1` MTP-3 acceptance | 75.39% (`144.8 tok/s` mean) | **76.66%** (`143.9 agg / 146.6 mean tok/s`) | **+1.27 pp** |
| Live WikiText-2 4K KL divergence ↓ / PPL ↓ | 0.08535 / 7.431 | **0.07591 / 7.314** | **-11.1% KL, -0.117 PPL** |
| Live 12-seq Holdout KL divergence ↓ | 0.05011 | **0.04837** | **-3.5% KL** |
| 3-Pass 8-World Voxel World (Ciru, `120W`, `24` worlds) | *Dec 7 5-run mean: `693.8 s`, `170.7` agg out t/s* | **`2,205.1 s` (`735.0 s` mean), `24/24` OK, `215.2` agg out t/s** *(Pass 2: `249.0 t/s`)* | **24/24 OK, +44.5 t/s agg** |

[Machine-readable v5.7 upgrade, ablation, HumanEvalSweep and Voxel World receipt](benchmarks/v57-upgrade-sozo-ciru.json)

---

## Historical v5.2 Baseline · HumanEvalSweep vs. Halogen HT4

Three warm passes on one Ryzen AI Max+ 395 with Radeon 8060S, 128 GB unified memory and a 120 W TDP setting (recorded on the earlier v5.2 + `c06f0c19` MTP baseline). Both engines ran the same 164 official HumanEval tasks with the same sampler and thinking disabled. Each engine used its fastest tested concurrency configuration.

| Median across three runs | MASTERCLASS v5.2 | Halogen 0.22.0 HT4 |
|---|---:|---:|
| Suite wall time | **120.89 s** | 151.00 s |
| Aggregate output | **493.7 tok/s** | 353.7 tok/s |
| Pass@1 | **155/164 (94.51%)** | 153/164 (93.29%) |
| Server/request errors across all passes | 0/492 | 0/492 |
| Load configuration | 32 clients, 32 rows, MTP-3 | 96 clients, 64 KV slots |

MASTERCLASS cut median wall time by **19.9%** and raised aggregate output throughput by **39.6%**. [HumanEvalSweep benchmark, methodology and raw receipts](https://llm.ciru.ai/research/ciru-masterclass-vs-halogen/) · [Machine-readable results](benchmarks/humaneval-sweep.json)

## Serving and BF16 fidelity vs. Fast102

Both serving builds were tested on the same 128 GB Strix Halo system with Loom 0.3.0 and MTP-3 (recorded on the v5.2 + `c06f0c19` MTP baseline). The code prompt, eight-stream test and BF16 fidelity check use separate protocols.

| Measurement | MASTERCLASS v5.2 | Fast102 |
|---|---:|---:|
| Prefill at 11,664 input tokens | **3,887.25 tok/s** | 3,541.6 tok/s |
| Single-stream generation, interleaved runs | **109.93 tok/s** | 87.24 tok/s |
| Single-stream code prompt generation | **135.59 tok/s** | 111.13 tok/s |
| Eight-stream aggregate generation | **320.35 tok/s** | 285.34 tok/s |
| Core + MTP draft | **18.53 GiB** | 21.14 GiB |
| BF16 top-1 token agreement | **94.01%** | 93.75% |
| Mean KL divergence to BF16 ↓ | **0.049433** | 0.067321 |
| Perplexity on the fidelity corpus (BF16 7.079055) | 7.13324 | 6.9624 |

The **22.0%** code generation gain refers to the single-stream code prompt. [Fast102 comparison and fidelity methods](https://llm.ciru.ai/research/ciru-masterclass/) · [Fast102 model release](https://huggingface.co/ciruai/Qwen4-35B-A3B-CiruHalo-Fast102)

## Official Qwen4 1207 MTP draft update

`parameter/mtp-foundry-g4.gguf` ships with the official Dec 7 Qwen4 multi-step MTP weights ([`Qwen/Qwen4-35B-A3B@e45bb9529f`](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f) and [`unsloth/Qwen4-35B-A3B-GGUF@400b9113`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/400b9113)), re-packed in Wave32 G4 + H256 + LDLQ with fresh MTP Hessians (`99.8%` of BF16 depth-3 mean accepted length).

Measured live on the same 128 GB Strix Halo system (`vision-mtp-1m-c8`, `draft_depth = 3`, `temperature = 0`, thinking disabled, `4/4` bit-exact `spec-on == spec-off` greedy parity):

| Workload | Previous `c06f` MTP (`d=3`) | Updated `1207` MTP (`d=3`) | Delta |
|---|---:|---:|---:|
| Matched code prompt (128 tok, live median) | 135.59 tok/s | **163.23 tok/s** | **+20.4%** |
| Code (256 tok, streaming decode) | 130.90 tok/s | **159.97 tok/s** | **+22.2%** |
| Technical prose (256 tok) | 115.03 tok/s | **121.13 tok/s** | **+5.3%** |
| JSON specification (256 tok) | 138.11 tok/s | **162.21 tok/s** | **+17.5%** |
| Math derivation (256 tok) | 139.54 tok/s | **169.93 tok/s** | **+21.8%** |
| 4-prompt mean decode (`d=3`) | 130.90 tok/s | **153.31 tok/s** | **+17.1%** |

[Machine-readable 1207 MTP sweep and parity receipt](benchmarks/mtp-1207-sozo.json)

## Uncached prefill and decode sweep

One pass per input length with `vision-mtp-1m-c8` and MTP-3, measured with 16K prefill chunks. The harness reported zero cached tokens and returned 256 completion tokens for each request. Prefill divides actual input tokens by latency to first token (TTFT). Decode times the remaining 255 completion tokens.

| Exact input tokens | Cached tokens | TTFT (s) | Prefill (tok/s) | Decode time (s) | Decode (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 2,046 | 0 | 0.55 | 3,751.1 | 2.10 | 121.18 |
| 4,096 | 0 | 1.05 | 3,889.9 | 2.27 | 112.41 |
| 8,191 | 0 | 2.08 | 3,929.6 | 2.20 | 116.16 |
| 16,385 | 0 | 4.11 | 3,989.5 | 2.28 | 111.61 |
| 32,768 | 0 | 8.32 | 3,937.6 | 2.29 | 111.30 |
| 65,534 | 0 | 16.93 | 3,871.1 | 2.36 | 108.24 |
| 131,071 | 0 | 34.46 | 3,803.5 | 2.38 | 107.06 |
| 262,145 | 0 | 70.71 | 3,707.2 | 2.51 | 101.61 |

[Machine-readable Fast102 and context-sweep results](benchmarks/fast102-and-context.json) · [Full context curves](https://llm.ciru.ai/research/ciru-masterclass/#context)

## Credits & Acknowledgments

Ciru MASTERCLASS builds on the work of the **Qwen Team** (`Qwen4-35B-A3B` and `1207` MTP), **RadixArk** (`Qwen4-35B-A3B-Dflash2`), **AMD HRX / Loom** and **AMD Rama** (`c69b59dc` decode/base kernel stack), **Cinderblade** (Strix Halo Toolbox Discord — chunked GDN prefill `@gdn_chunk_card` and `prefill_capacity=16384` tuning still powering MASTERCLASS’s ~3,900+ tok/s prefill), **Lord-Bogdanoff** (`lysios-rtx4090-cookbook` burst-gated `B=8 -> B=16` and Logistic Dinkelbach framing), **Inco AI** (rank-256 bilinear selector lineage), **Francesco Bozzo & Gufo contributors**, **Unsloth**, and **llama.cpp (`ggml-org`)**. See [NOTICE.md](NOTICE.md) for full details and licenses.

[Ciru MASTERCLASS v6.0 Research Report](https://rcs.ciru.ai/research/ciru-masterclass) · [Qwen base checkpoint (core c06f0c19 / MTP e45bb952)](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [HRX / Loom 0.3.0](https://pypi.org/project/hrx-loom/0.3.0/) · [Credits and licenses](NOTICE.md)
