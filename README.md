# Qwen4-35B-A3B Ciru Super-Engine (`gfx1151`)

High-throughput fork of the `.loom` inference program from [`ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS`](https://huggingface.co/ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS) v6.1 (`454ca0b3`) for AMD Strix Halo (`gfx1151`), paired with the companion HRX/Loom engine fork [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main).

> Ciru AI's original upstream model card is preserved untouched in [`UPSTREAM_README.md`](UPSTREAM_README.md). This `.loom` program is also **100% compatible with Stock HRX `0.3.0`** (zero new compiler ops or runtime ABI requirements).

## Benchmarks (`lumi-strixhalo`, AMD Strix Halo `gfx1151` 128 GB, 120 W)

Stock Ciru MASTERCLASS v6.1 (`454ca0b3`, `vision-dflash-1m-c8`) vs This Fork (`vision-dflash-1m-c16` default, plus opt-in `vision-dflash-1m-c32`, using `incoai` Hybrid Q4_K DFlash2):

| Workload | Stock Ciru v6.1 | **This Fork** | Delta |
|---|---:|---:|---:|
| **`c=1` decode** | `145.8 tok/s` | **`162.0 tok/s`** (`1.64 s` wall, `66 ms` TTFT) | **`+11.1%`** |
| **`c=2` decode** | `169.9 tok/s` | **`204.9 tok/s`** (`107.2/lane`, `80 ms` TTFT) | **`+20.6%`** |
| **`c=4` decode** | `219.2 tok/s` | **`277.2 tok/s`** (`71.3/lane`, `105 ms` TTFT) | **`+26.5%`** |
| **`c=8` decode** | `250.6 tok/s` | **`354.9 tok/s`** (`47.4/lane`, `154 ms` TTFT) | **`+41.6%`** |
| **`c=16` decode** | `360.6 tok/s` | **`449.6 tok/s`** (`30.5/lane`, `239 ms` TTFT) | **`+24.7%`** |
| **`c=24` decode** (`vision-dflash-1m-c32`) | — | **`524.8 tok/s`** (`23.6/lane`, `345 ms` TTFT) | **`+45.5%` over Stock peak** |
| **`c=32` decode** (`vision-dflash-1m-c32`) | — | **`593.6 tok/s`** (`20.2/lane`, `464 ms` TTFT) | **`+64.6%` (`1.65×`) over Stock peak** |
| **1080p fresh (`auto`) TTFT** | `615.4 ms` | **`549.0 ms`** (`857.6 ms` wall) | **`-10.8%` (`-66.4 ms`)** |
| **1080p repeat (LRU) TTFT** | `618.6 ms` | **`312.4 ms`** | **`1.98×` faster** |
| **1080p low (`detail: "low"`) TTFT** | `615.0 ms` | **`196.2 ms`** | **`3.13×` faster** |
| **25K cached decode (`c=16` / `c=24` / `c=32`)** | — | **`402.4 / 456.2 / 525.4 tok/s`** (`592.3` pure dec @ `c=32`) | **`+9.9% / +7.1% / +12.6%`** over prior `c32` |
| **37.3K cached decode (`c=1`)** | `128.1 tok/s` | **`253.8 tok/s`** (`192 ms` TTFT) | **`1.98×` faster** |
| **Quality Gate (38 tasks, `c=1`)** | `35/38 (92.1%)` | **`38/38 (100.0%)`** (`3/3` NIAH 4K/12K/32K) | **`+3 tasks`** |

*GPU memory footprint after `c=32` under `--pool_backing=elastic --memory_bytes=75161927680` (70 GiB cap): **30.51 GiB GTT + 150.8 MiB VRAM**.*

### Real-World Agentic Throughput (100 Unseen Multi-Step + Vision Cases, 120 W)

Paired with [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main) (in-flight prefix-leader coalescing + `LOOM_SERVE_PREFIX_CACHE_CAPACITY=48`, `--device="amdgpu://?completion_spin_ns=200000"`):

- **Wall time:** `47m 09s` (`127.3 cases/hr`) on Stock Ciru v6.1 (`c=8`) → **`24m 06s` (`249.0 cases/hr`, `1.96×` faster)** at `c=16` (`95/100`), and **`20m 20s` (`295.1 cases/hr`, `2.32×` faster)** at `c=32` (**`96/100`** accuracy, `100/100` hygiene, `28/29` noisy-JPEG receipt OCR, `95.3%–95.7%` prompt cache hit, zero server errors).

## What's Changed

- **High-Concurrency Decode (`verify_m32`, `verify_m64`, `verify_m96`, `verify_m128`):**
  - Added 1-pass `M=17..32` (`dp=6`), `M=33..64` (`dp=7`), `M=65..96` (`dp=8`), and `M=97..128` (`dp=9`) verify stages with 2-tile L2-coherent grids (`workgroups(ceil(M/64), N_groups, 1)`), unlocking `w=4` speculative verification all the way to **`c=24` (`verify_m96`) and `c=32` (`verify_m128`)**.
  - Added `@q4_fast_routes_le32`, `@q4_fast_routes_le64`, and 2-pass 32 KiB LDS `@q4_fast_routes_le128` driving 0-ULP `@g4_moe_{gate_up,down}_s4` with hot-expert `live>4` i8-WMMA, plus fused `@q4_hc_combine_normalize_moe_wide` across `dp >= 7` (`verify_m64/m96/m128`, eliminating 40 `@experts_combine` launches + barriers).
  - Added 9-wave BF16-WMMA hyperconnection down (`@hc_down_wmma_m64_sk16` + `red16`, `1.92×` live at `24K c=32`), 4-wave FP16-WMMA DFlash attention (`@dflash_attn_wmma_split`, `2.71×–4.34×` live at `24K c=16..32`), and exact-union sparse pair QSA decode (`@qsa_mp_512_128` + unified WMMA loop in `@qsa_attention_partial_pair_p4`, `1.22×–1.27×` live at `24K c=16..32`).
  - Added 2-phase 8 KiB LDS epilogues on `@g4_dense_m32` & `@g4_head_m32*`, L2-coherent flipped grid on `@g4_head_m64*`, fused `@g4_dec_qkvz_m64` + `@g4_dense_prefill_wmma` (`ssm_out`/`attn_q`/`attn_o`) for `dp >= 8`, 4-part QSA split-K, and compile-time erasure of dead 0-WG wide launches on narrow buckets.
- **Single-Stream Decode & DFlash2:**
  - Fused `M<=16` route-table emission (`@q4_route_fused_top10_tasks`) + Stage-1 `@g4_h256_q8_pack` / `fast_routes` overlap behind shared expert gate/up.
  - Cohort-matched compact DFlash2 proposal buckets (`proposal_m1`, `dfl_prop_c2/c4/c8/c16/c24/c32`) and weight-shared X-major M-tile grids in `@dflash_matrix_q4k` & `@dflash_swiglu_wmma_q4k` (saturating all 40 CUs with L2/MALL weight reuse).
  - Zero-readback `@dflash_warm_fc_wmma_m16` / `@dflash_warm_fc_wmma_m64` (eliminating `%tail_count` GPU→Host sync stalls across `c=1..32`), 10× fused `@dflash_conv_rmsnorm_f32`, piecewise sparse QSA 8K EVICT curve, and zero-atomic fused LM-head extrema/block-max top-16.
  - Single-pass chunk-8 GDN decode (`@gdn_decode_cap`), split-scale `output_hc_down` + `@hc_up_s4_16f_cap`, and 4× PLE cache capacity.
- **Vision & Long-Context Prefill:**
  - Online-softmax FlashAttention-2 with fused QKV projection for the BF16 vision encoder (`shared/motif/vision/qwen3_8/{attention,key_value,normalization}.loom`), plus `detail: "low"` vision handling and projected-feature LRU reuse in the companion engine.
  - Exact-masked QSA prefill softmax (`@qsa_wp_softmax_blk4_f16`, ported from Ciru-CROWN) with wave-group zero-mask skip (`hit4 == 0`), plus 1-pass `@qsa_index_dot_coal_dyn`.
- **Verification & Safety:**
  - Hardware differential numerics (`loom-test --device=amdgpu --target=amdgpu:gfx1151`), GPU address/race sanitizer (`--sanitizer="access|race"`), 38-task functional/vision/NIAH/concurrency quality gate (`scripts/eval_quality_gate.py --max-conc 32`), multi-turn/cancellation/prefix-reuse stress tests at `c=32`, and multi-family static code reviews.

## Presets & Additional Files

- [`presets/model-c16.json`](presets/model-c16.json) — Model card defining:
  - `vision-dflash-1m-c16` — Default 16-row serving (`rows=16`, `context_capacity=1048576`, `prefill_capacity=4096`).
  - `vision-dflash-1m-c16-prefill8k` — Opt-in 8K-chunk prefill (`rows=16`, `prefill_capacity=8192`).
  - `vision-dflash-1m-c32` — Opt-in 32-row serving (`rows=32`, `prefill_capacity=4096`, `w=4` via `verify_m96`/`verify_m128`).
  - Existing Ciru presets (`vision-dflash-1m-c8`, `vision-dflash-1m-c8-prefill8k`, `vision-dflash-64gb`, `he-fast-c32`, `vision-ar`, `vision-mtp`, etc.) preserved.
- [`scripts/eval_quality_gate.py`](scripts/eval_quality_gate.py) — Stdlib-only 38-task functional, vision, 4K/12K/32K NIAH, concurrency (`--max-conc 8|16|32`), and greedy `--save-ref`/`--compare-ref` verification script.
- [`scripts/convert_hybrid_q4k.py`](scripts/convert_hybrid_q4k.py) — Converts `incoai/Qwen4-35B-A3B-DFlash2` `model.safetensors` to Hybrid `Q4_K`/`Q8_0`/`F32` GGUF v3.

## Apply & Run

1. Download Ciru MASTERCLASS v6.1 weights (`454ca0b3`) and clone this repository:

```bash
hf download ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS --revision 454ca0b3 --local-dir ./ciru-masterclass
git clone https://github.com/DuragonYama/qwen4-ciru-super.git ./qwen4-ciru-super
```

2. Overlay the `.loom` program files and `presets/model-c16.json`:

```bash
cp -a ./ciru-masterclass/program ./ciru-masterclass/program.stock
rsync -av --include='*/' --include='*.loom' --exclude='*' ./qwen4-ciru-super/ ./ciru-masterclass/program/
cp ./qwen4-ciru-super/presets/model-c16.json ./ciru-masterclass/model.json
```

3. Build and install HRX / Loom from [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main) (or use Stock HRX `0.3.0`).

4. Start `loom-serve`:

```bash
LOOM_SERVE_PREFIX_CACHE_CAPACITY=48 LOOM_SERVE_PREFIX_COALESCE_MIN=1024 \
loom-serve --model=./ciru-masterclass/model.json \
  --preset=vision-dflash-1m-c16 \
  '--device=amdgpu://?completion_spin_ns=200000' \
  --pool_backing=elastic --memory_bytes=75161927680 \
  --listen=127.0.0.1:8080 --heartbeat_ms=1000
```

Use `--preset=vision-dflash-1m-c32` for 32-row serving (`~594 tok/s`), `--preset=vision-dflash-1m-c16-prefill8k` for 8K prefill chunks, or `--device=amdgpu` (default active spin) when `loom-serve` has exclusive GPU use.

Optional quality gate and drafter conversion:

```bash
python3 ./qwen4-ciru-super/scripts/eval_quality_gate.py --url http://127.0.0.1:8080 --max-conc 32
python3 ./qwen4-ciru-super/scripts/convert_hybrid_q4k.py \
  --input /path/to/model.safetensors \
  --output ./ciru-masterclass/parameter/dflash2-qwen4-q4_k.gguf
```

## Sources & Credits

- Base program & weights: Ciru AI — [`ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS`](https://huggingface.co/ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS) (`454ca0b3`, original model card in [`UPSTREAM_README.md`](UPSTREAM_README.md))
- Ported QSA prefill softmax (`f365409`): Ciru AI — [`ciruai/Ciru-CROWN`](https://huggingface.co/ciruai/Ciru-CROWN)
- DFlash2 drafter weights: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
- Base compiler & runtime: [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system)
- Companion HRX/Loom fork: [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main)
- Upstream & community engine contributors: `bong-water-water-bong`, `pi-npusweep`, `@jammm`, `@sremes`, `@Geramy`
