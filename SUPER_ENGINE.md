# Qwen4-35B-A3B Ciru Super-Engine

Fork of the `.loom` program from [`ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS`](https://huggingface.co/ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS) v6.1 (`454ca0b3`) for AMD Strix Halo (`gfx1151`), paired with the companion HRX/Loom engine fork [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main).

Ciru's original model card is kept unchanged in [`README.md`](README.md).

## Benchmarks (`lumi-strixhalo`, AMD Strix Halo `gfx1151` 128 GB, 120 W)

Stock Ciru MASTERCLASS v6.1 (`454ca0b3`, `vision-dflash-1m-c8`) vs This Fork (`vision-dflash-1m-c16` default, plus opt-in `vision-dflash-1m-c32`):

| Workload | Stock Ciru v6.1 | This Fork | Delta |
|---|---:|---:|---:|
| `c=1` decode | 145.8 tok/s | 159.3 tok/s | +9.3% (`1.69 s` wall, `87 ms` TTFT) |
| `c=2` decode | 169.9 tok/s | 194.4 tok/s | +14.4% |
| `c=4` decode | 219.2 tok/s | 271.4 tok/s | +23.8% |
| `c=8` decode | 250.6 tok/s | 345.8 tok/s | +38.0% |
| `c=16` decode | 360.6 tok/s | 423.7 tok/s | +17.5% |
| `c=32` decode (`vision-dflash-1m-c32`) | — | 486.5 tok/s | +34.9% over Stock peak |
| 1080p fresh (`auto`) TTFT | 615.4 ms | 543.7 ms | -11.7% (`-71.7 ms`) |
| 1080p repeat (LRU) TTFT | 618.6 ms | 309.8 ms | 2.00× faster |
| 1080p low (`detail: "low"`) TTFT | 615.0 ms | 195.7 ms | 3.14× faster |
| 32K cached decode | 128.1 tok/s | 245.5 tok/s | 1.92× (`194 ms` TTFT) |
| Quality Gate (38 tasks) | 35/38 (92.1%) | 37/38 (97.4%) | +2 tasks |

## What's Changed

- **High-Concurrency Decode (`verify_m32` & `verify_m64`):**
  - Added 1-pass `M=17..32` (`dot_packet=6`) and `M=33..64` (`dot_packet=7`) verify stages covering G4 dense/QKVZ/LM head, Q8 no-dup projections, BF16 shared expert, split-scale hyperconnection down/up, WMMA router, `u16` MoE route packing (`le32`/`le64`), 4-part QSA split-K, and hot-expert `live>4` i8-WMMA.
  - Added a 5-level cohort width catalog (`c=2 w=8`, `c=4 w=4`, `c=8 w=4`, `c=16 w=4`, and opt-in `c=32 w=2`), multi-span EVICT, and compact `warm_m32` / `warm_m64` buckets.
  - Compile-time erased dead 0-WG wide/prefill launches on narrow decode buckets (`dp=4`/`6`/`7`).
- **Single-Stream Decode & DFlash2:**
  - Zero-atomic fused LM-head extrema (`@g4_head_*_extrema`) and draft block-max top-16 (`@g4_head_*_bmax` + `@dflash_topk16_bmax`) across `dec`/`m16`/`m32`/`m64` (8 KiB LDS 4-phase on `m64`).
  - Dedicated single-span `proposal_m1` DFlash2 bucket, 10× fused `@dflash_conv_rmsnorm_f32`, 1-pass `M<=16` raw-Q8_0 WMMA (`@dflash_q8_wmma_m16`, `@dflash_warm_fc_wmma_m16`), and WMMA Q4_K DFlash2 layers.
  - Single-pass chunk-8 GDN decode (`@gdn_decode_cap`), split-scale `output_hc_down` + `@hc_up_s4_16f_cap` in `@flash_next_head_mix`, and 4× PLE cache capacity.
- **Vision & Long-Context Prefill:**
  - Online-softmax FlashAttention-2 with fused QKV projection for the BF16 vision encoder (`shared/motif/vision/qwen3_8/{attention,key_value,normalization}.loom`), plus `detail: "low"` vision handling and vision encoder LRU reuse.
  - Exact-masked QSA prefill softmax (`@qsa_wp_softmax_blk4_f16`) ported from Ciru-CROWN and 1-pass `@qsa_index_dot_coal_dyn` at `M<=64`.
- **Verification & Safety:**
  - Fixed intra-wave LDS synchronization in `kernel/hyperconnection_s4.loom` (`scope(subgroup) ordering(acq_rel)`).
  - Verified with hardware differential numerics and `--sanitizer="access|race"` across core decode, `m64` verify, and vision kernels, plus the 38-task functional/vision/NIAH/concurrency quality gate (`scripts/eval_quality_gate.py`).

## Presets & Additional Files

- [`presets/model-c16.json`](presets/model-c16.json) — Model card defining:
  - `vision-dflash-1m-c16` — Default 16-row serving (`rows=16`, `context_capacity=1048576`, `prefill_capacity=4096`).
  - `vision-dflash-1m-c16-prefill8k` — Opt-in 8K-chunk prefill (`rows=16`, `prefill_capacity=8192`).
  - `vision-dflash-1m-c32` — Opt-in 32-row serving (`rows=32`, `prefill_capacity=4096`, ~55 GB RAM on 128 GB Strix Halo).
  - Existing Ciru presets (`vision-dflash-1m-c8`, `vision-dflash-1m-c8-prefill8k`, `vision-dflash-64gb`, etc.) preserved.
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

3. Build and install HRX / Loom from [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main).

4. Start `loom-serve`:

```bash
loom-serve --model=./ciru-masterclass/model.json \
  --preset=vision-dflash-1m-c16 \
  '--device=amdgpu://?completion_spin_ns=4294967295' \
  --pool_backing=elastic --memory_bytes=110000000000 \
  --listen=127.0.0.1:8080 --heartbeat_ms=1000
```

Use `--preset=vision-dflash-1m-c32` for 32-row serving or `--preset=vision-dflash-1m-c16-prefill8k` for 8K prefill chunks.

Optional quality gate and drafter conversion:

```bash
python3 ./qwen4-ciru-super/scripts/eval_quality_gate.py --url http://127.0.0.1:8080 --max-conc 16
python3 ./qwen4-ciru-super/scripts/convert_hybrid_q4k.py \
  --input /path/to/model.safetensors \
  --output ./ciru-masterclass/parameter/dflash2-qwen4-q4_k.gguf
```

## Sources & Credits

- Base program & weights: Ciru AI — [`ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS`](https://huggingface.co/ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS) (`454ca0b3`)
- Ported QSA prefill softmax (`f365409`): Ciru AI — [`ciruai/Ciru-CROWN`](https://huggingface.co/ciruai/Ciru-CROWN)
- DFlash2 drafter weights: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
- Base compiler & runtime: [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system)
- Companion HRX/Loom fork: [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main)
- Upstream & community engine contributors: `bong-water-water-bong`, `pi-npusweep`, `@jammm`, `@sremes`, `@Geramy`
