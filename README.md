# Qwen4-35B-A3B Ciru Super-Engine (`gfx1151`)

High-throughput fork of the `.loom` inference program from [`ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS`](https://huggingface.co/ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS) v6.1 (`454ca0b3`) for AMD Strix Halo (`gfx1151`), paired with the companion HRX/Loom engine fork [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main).

> Ciru AI's original upstream model card is preserved untouched in [`UPSTREAM_README.md`](UPSTREAM_README.md). This `.loom` program is also **100% compatible with Stock HRX `0.3.0`** (zero new compiler ops or runtime ABI requirements).

## Benchmarks (Bosgame M5, AMD Ryzen AI Max+ 395 / `gfx1151`, 128 GB, 120 W)

Back-to-back runs (`2026-12-13`, exact preset-to-preset, unique per-lane prompts, zero GPU contention) comparing Stock `ROCm/hrx-system` `0.3.0+ciru.1` + Stock `ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS` v6.1 vs This Fork (`DuragonYama/qwen4-ciru-super` + `DuragonYama/hrx-system` `ciru-v61-main`, `incoai` Hybrid Q4_K DFlash2):

| Workload | Stock Loom + Ciru-MASTERCLASS v6.1 | **This Fork** | Delta |
|---|---:|---:|---:|
| **`c=1` short decode** (`1M DFlash2`, 256 out) | `139.4 tok/s` (`145.3/l`) | **`152.5 tok/s`** (`161.0/l`) | **`+9.4%`** |
| **`c=2` short decode** (`1M DFlash2`, 256 out) | `198.1 tok/s` (`103.3/l`) | **`220.3 tok/s`** (`132.6/l`) | **`+11.2%`** |
| **`c=4` short decode** (`1M DFlash2`, 256 out) | `253.3 tok/s` (`65.8/l`) | **`303.8 tok/s`** (`79.9/l`) | **`+19.9%`** |
| **`c=8` short decode** (`1M DFlash2`, 256 out) | `286.9 tok/s` (`37.2/l`) | **`384.9 tok/s`** (`52.2/l`) | **`+34.2%`** |
| **`c=16*` short decode** (`1M DFlash2`, 256 out) | `316.2 tok/s` (`20.4/l`) | **`406.2 tok/s`** (`26.1/l`) | **`+28.5%`** |
| **`c=24*` short decode** (`1M DFlash2`, 256 out) | `363.6 tok/s` (`16.0/l`) | **`481.9 tok/s`** (`21.4/l`) | **`+32.5%`** |
| **`c=32*` short decode** (`1M DFlash2`, 256 out) | `405.6 tok/s` (`13.3/l`) | **`549.4 tok/s`** (`18.2/l`) | **`+35.5%`** |
| **25K cached `c=1`** (`1M DFlash2`, 128 out) | `73.6 tok/s` (`81 ms` TTFT) | **`110.6 tok/s`** (`45 ms` TTFT) | **`+50.3%` (`1.50×`)** |
| **25K cached `c=8`** (`1M DFlash2`, 128 out) | `222.5 tok/s` (`198 ms` TTFT) | **`259.7 tok/s`** (`121 ms` TTFT) | **`+16.7%`** |
| **25K cached `c=16`** (`he-fast-c32`, 128 out) | `358.2 tok/s` (`403 ms` TTFT) | **`443.0 tok/s`** (`174 ms` TTFT) | **`+23.7%`** |
| **25K cached `c=24`** (`he-fast-c32`, 128 out) | `418.9 tok/s` (`537 ms` TTFT) | **`476.7 tok/s`** (`244 ms` TTFT) | **`+13.8%`** |
| **25K cached `c=32`** (`he-fast-c32`, 128 out) | `466.1 tok/s` (`748 ms` TTFT) | **`524.8 tok/s`** (`309 ms` TTFT) | **`+12.6%`** |
| **1080p fresh (`auto`) TTFT** | `610.8 ms` | **`545.1 ms`** | **`-10.8%`** |
| **1080p repeat (LRU) TTFT** | `609.7 ms` | **`314.8 ms`** | **`1.94×`** |
| **1080p `detail: "low"` TTFT** | `611.3 ms` | **`331.0 ms`** (`196 ms` on JPEG) | **`1.85×–3.13×`** |
| **16× Cold-Wave Burst (`~18.5K` prefix)** | `83.41 s` (`0%` cache hit) | **`5.53 s`** (`93.7%` cache hit) | **`15.1×`** |
| **Quality Gate (38 tasks, `c=1`)** | `35/38 (92.1%)` | **`38/38 (100.0%)`** (`3/3` NIAH 4K–32K) | **`+3`** |
| **100-task multi-step + vision suite** (`c=8` vs `c=32`) | `47m 09s` (`127.3/hr`, `79.6%` cache, `95/100`) | **`20m 04s`** (`299.0/hr`, `95.5%` cache, `93/100`) | **`2.35×`** |

*\*1M-context DFlash2 comparison: Stock `vision-dflash-1m-c8` caps at 8 active rows and queues excess requests, while this fork runs 16/32 active rows (`vision-dflash-1m-c16`/`c32`, `w=4` via `verify_m96`/`verify_m128`). On shared-prefix prompts at `c=32`, Fork 1M DFlash2 peaks at `692.5 tok/s` vs Stock 64K MTP (`he-fast-c32`) `651.6 tok/s`. GPU memory footprint after `c=32` under `--pool_backing=elastic --memory_bytes=75161927680` (70 GiB cap): **30.51 GiB GTT + 150.8 MiB VRAM**.*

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

4. Start `loom-serve` (pass a small `serve.json` to override `prefix_cache_capacity` / `session_cache_capacity` without editing `model.json`):

```json
{
  "name": "qwen4-ciru",
  "model": {
    "path": "./ciru-masterclass/model.json",
    "preset": "vision-dflash-1m-c16"
  },
  "definition": {
    "kind": "text",
    "prefix_cache_capacity": 48,
    "session_cache_capacity": 0
  }
}
```

```bash
LOOM_SERVE_PREFIX_COALESCE_MIN=1024 \
loom-serve --model=./serve.json \
  --device=amdgpu \
  --pool_backing=elastic --memory_bytes=75161927680 \
  --listen=127.0.0.1:8080 --heartbeat_ms=1000
```

Use `"preset": "vision-dflash-1m-c32"` for 32-row serving (`~549 tok/s` divergent, up to `692.5 tok/s` shared-prefix), `"vision-dflash-1m-c16-prefill8k"` for 8K prefill chunks, or `'--device=amdgpu://?completion_spin_ns=200000'` when sharing the GPU with another process.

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
