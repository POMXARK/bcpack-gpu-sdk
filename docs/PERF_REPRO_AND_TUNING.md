# Synthetic Performance Reproduction & Parameter Tuning (`perf_repro`)

This document specifies the clean-room synthetic benchmark suite in [`crates/victory-gpu/src/perf_repro.rs`](../crates/victory-gpu/src/perf_repro.rs), calibrated directly against sustained 20-minute 3D workload telemetry on Windows 11 (8C/16T Zen 3 CPU, 32 GB RAM, discrete RTX-class 16 GB D3D12 GPU, 1440p + DLSS Quality + 4x Frame Generation).

Its purpose is to reproduce the exact CPU-bound bottlenecks observed in long 3D runs in **< 4 seconds**, sweep algorithmic and parameter candidates safely, and enforce **100% bit-exact equivalence assertions** ("zero degradation") before promoting any change to a 20-minute real-workload A/B test.

---

## 1. Calibrated Heavy-3D Bottleneck Profile

Measured on the submitting thread during sustained heavy 3D (`0.0 ms` GPU wait; 100% CPU-bound):

| Phase / Metric | Median | p90 | p99 | Primary Mechanism |
|---|---:|---:|---:|---|
| Total submission prep (`sub_total`) | `80.0 ms` | `131.9 ms` | `170.6 ms` | Single-threaded submission pipeline |
| `lists' steps` → `refreshes` | `31.2 ms` | `49.0 ms` | `60.4 ms` | `8,674` spans/f med (`12,535` p90), `85.6%` (`7,428`) no-ops |
| `wait_sub_lock` | `1.3 ms` | `25.7 ms` | `60.8 ms` | `settle_now` holding submission mutex during relay landing |
| `card_copies` | `10.6 ms` | `13.8 ms` | `15.2 ms` | `42` batched `hash` + `317` unbatched per-buffer `compare` dispatches/f |
| `GetWriteWatch` (`asking the write watch`) | `6.6 ms` | `8.3 ms` | `14.7 ms` | ~7,000 dirty 4 KiB pages/f; primary `174 MiB` buffer refreshed `8.3x/f` |
| `heaps' records and what is swept` | `2.7 ms` | `5.2 ms` | `9.2 ms` | Descriptor-heap sync + `0.7 / 2.6 ms` end wait |
| `TextureQueue` lock hold (background) | `1,602 ms / 5s` | — | — | Linear `HashMap` iteration over ~30,000 queued entries per pass |

---

## 2. Verified Console API Call Profile (Clean-Room GDKX Contract Mapping)

### 2.1 Memory Allocation Classes (`XMemVirtualAlloc`)
Audit of console virtual memory allocation call sites and runtime protection/flag logs:

| Console Allocation Class | `XMemFlags` | Protection Bits | GDKX Hardware Contract | Host Optimization Opportunity |
|---|---|---|---|---|
| **CPU-only committed heap** | `0x181` (`XMEM_CPU \| STD_BW_PREF`) | `0x4` (`PAGE_READWRITE`, no GPU bits) | GPU MMU has no mapping; CPU-only | **Do NOT set `MEM_WRITE_WATCH`** (avoids **76x** CPU write-fault overhead on Windows 11) |
| **CPU-only mappable placeholder** | `0x21` (`XMEM_CPU \| MAPPABLE`) | `0x4` | CPU-only placeholder reservation | Exclude from GPU write-watch tracking |
| **Coherent CPU+GPU shared** | `0x183` (`XMEM_GRAPHICS \| STD_BW_PREF`) | `0x22004` (`PAGE_GRAPHICS_COHERENT \| RW`) | Full CPU↔GPU coherency | Retain full shadow & readback tracking |
| **Write-combined GPU-optimal** | `0x283` / `0x27` / `0x23` | `0x2404` / `0x42404` (`PAGE_WRITECOMBINE`) | CPU writes only; CPU never reads | Already eligible for `VICTORY_WC_NO_BACK` (`~34.8 GB/f` skipped) |
| **32-bit GPU Read-Only / Exec-Read** | `0x27` (`GRAPHICS_32BIT \| MAPPABLE`) | `0x1004` / `0x1404` / `0x8404` (`PAGE_GRAPHICS_READONLY` / `EXECUTE_READ`) | GPU never writes; shader/read-only buffers | Eligible to skip GPU→CPU readback/compare when preserved in `xmem.rs` |

### 2.2 Hardware Pipeline Sync Calls (`SyncTopOfPipeX` / `SyncBottomOfPipeX`)
Observed sync flag signatures:
- `0x100000` (`CS_PARTIAL_FLUSH`) and `0x700000` (`CS | VS | PS_PARTIAL_FLUSH`): GPU-internal shader stage ordering only; no GL2 writeback and no CPU visibility requirement.
- `0xc3c0` / `0xc380` / `0xc280`: `GL2_WRITEBACK | GL2_INVALIDATE | GL1 | GL0 | KCACHE` (+ optional `PFP_SYNC_ME` / `IDLE` / `SYNC_CPDMA`).
- `crates/victory-gpu/src/list.rs` currently ignores `(flags, control, address, size)` and emits a global NULL-UAV barrier on every call (~733 barrier groups/f).

---

## 3. Running the Benchmark Suite

On a Windows host with a D3D12 GPU:

```powershell
cargo test -p victory-gpu --release --lib perf_repro -- --ignored --nocapture --test-threads=1
```

All four benchmarks run in ~3.7 seconds and assert bit-exact output equivalence before reporting timings.

---

## 4. Measured Results & Verified Parameter Tuning

### 4.1 Demo 1 — `GetWriteWatch`, CPU Re-Fault Penalty & `refresh_front`
Workload: `174 MiB` primary watched heap + `32 × 4 MiB` medium buffers (`302 MiB` total), `~7,016` dirty 4 KiB pages/f, `5,836` refresh spans (`86%` no-op, `14%` dirty = `50.2 MB`).

1. **`MEM_WRITE_WATCH` CPU write penalty on `XMEM_CPU` (`0x181`, 128 MiB, 8,000 scattered 4 KiB pages):**
   - `MEM_WRITE_WATCH = true`: **`4.478 ms/f`**
   - `MEM_WRITE_WATCH = false`: **`0.059 ms/f`** (**76x faster CPU writes**)
   - *Cause:* After `GetWriteWatch(WRITE_WATCH_FLAG_RESET)`, every first CPU write to a clean 4 KiB page traps into the Windows kernel (~560 ns/page).

2. **`AHEAD_GAP` sweep (`watch.rs:460`, including next-frame CPU write re-fault cost):**

| `AHEAD_GAP` | Syscalls/f | `GetWriteWatch` | CPU Write Re-Fault | **Total ms/f** | Pages Reset/f |
|---:|---:|---:|---:|---:|---:|
| `0 KiB` | 160 | `0.18 ms` | `1.83 ms` | `2.01 ms` | `987` |
| `256 KiB` | 160 | `0.17 ms` | `1.82 ms` | `1.99 ms` | `987` |
| **`512 KiB` (Optimal)** | **160** | **`0.16 ms`** | **`1.77 ms`** | **`1.94 ms (-32%)`** | **`987`** |
| `1,024 KiB` | 1 | `0.38 ms` | `2.85 ms` | `3.23 ms` | `4,200` |
| `8,192 KiB` *(current)* | 1 | `0.27 ms` | `2.58 ms` | `2.85 ms` | `4,200` |

   - *Finding:* Coalescing across `8 MiB` gaps resets thousands of untouched gap pages (`4,200` vs `987`), increasing both `GetWriteWatch` kernel time and next-frame CPU write traps across recording threads. Shrinking `AHEAD_GAP` to **`256–512 KiB`** cuts combined overhead by **`-32%`**.

3. **Parallel `GetWriteWatch` across 33 disjoint reservations (`7,016` dirty 4 KiB pages/f):**
   - `1T = 0.64 ms`, `2T = 0.62 ms`, `4T = 0.61 ms`, `8T = 0.66 ms` (exact page-count match).
   - *Finding:* Windows 11 serializes `GetWriteWatch` internally on the kernel `Mm` lock. Parallelizing `GetWriteWatch` provides no meaningful scaling.

4. **`refresh_front` scheduling (`5,836` spans, `50.2 MB` dirty, via `shadow::wide_each_scoped`):**
   - `prefilter=false, chunk=8` (current): `5.15 ms/f`; `prefilter=true, chunk=1`: `4.90 ms/f` (all configurations bit-exact PASS).
   - *Finding:* Pure 50 MB parallel copy accounts for only `~5 ms` of the `31.2 ms` real-workload `refreshes` cost; the remainder comes from `copy_stale` / `word_runs`, `journal` lock contention, and texture refreshes.

### 4.2 Demo 2 — `323` Per-Buffer `compare` Dispatches on Hardware D3D12 (RTX 5080)
Workload: 17 submissions × 19 distinct shadow buffers × 2 pieces = `646` pieces/f (reproducing why `CARD_COMPARE_BATCH` leaves `~317 compare passes/f` unbatched when each buffer has `indices.len() == 1`).

| Implementation | CPU Record | GPU + Sync | Total | CPU Speedup | Bit-Exact Verification |
|---|---:|---:|---:|---:|---|
| Baseline (`CARD_COMPARE` per-span fallback) | `0.094 ms/f` | `0.099 ms/f` | `0.192 ms/f` | `1.00x` | Reference |
| **SM 5.1 Bindless `CARD_COMPARE_MULTI_BATCH` (17/f)** | **`0.014 ms/f`** | `0.099 ms/f` | **`0.113 ms/f`** | **`6.54x`** | **646/646 PASS** |
| **SM 5.1 Bindless Mega-Batch (1/f)** | **`0.010 ms/f`** | `0.111 ms/f` | `0.121 ms/f` | **`9.03x`** | **646/646 PASS** |

*Implementation note:* Bounded SM 5.1 descriptor tables (`ByteAddressBuffer bufs[1024] : register(t0, space1)` and `RWByteAddressBuffer hashes[1024] : register(u0, space2)`) compile cleanly with `D3DCompile("cs_5_1")` with zero special compiler flags and remain compatible with PIX/RenderDoc frame captures.

### 4.3 Demo 3 — `TextureQueue` 30,000-Entry Due Scan (300 Passes = 5 s Window)

| Data Structure | Time per 5 s | Speedup vs Current | Exact Due Set & Census `[c2,c3,c5]` |
|---|---:|---:|---|
| Current (`HashMap` linear scan) | `14.09 ms` | `1.0x` | Reference |
| Dense `Vec` linear scan | `4.67 ms` | `3.0x` | PASS |
| `BTreeMap<u64, Vec<Entry>>` (PR #1497) | `2.89 ms` | `4.9x` | PASS |
| **O(1) 256-Slot Timing Wheel + Dense Slot Index** | **`0.68 ms`** | **`20.7x`** (`4.25x` vs BTreeMap) | **PASS** |

### 4.4 Demo 4 — `wait_sub_lock` Contention & `VICTORY_HEAP_SYNC_FIRST` Overlap

| Configuration | Avg Frame | Max Lock Wait | FIFO Invariant (`landed >= mark`) |
|---|---:|---:|---|
| Baseline (locked `settle_now` + serial `heap_sync`) | `18.00 ms` | `0.55 ms` | PASS |
| `+ VICTORY_SETTLE_UNLOCKED=1` (PR #1802) | `17.48 ms` | **`0.00 ms`** | **PASS** |
| `+ VICTORY_SETTLE_UNLOCKED=1 + VICTORY_HEAP_SYNC_FIRST=1` | **`9.35 ms (-48%)`** | **`0.00 ms`** | **PASS** |

---

## 5. Promotion Queue (Single-Variable 20-Minute A/B Validation)

1. **`VICTORY_SETTLE_UNLOCKED=1` (PR #1802)** — targets `wait_sub_lock` (`p90 25.7 ms`, `p99 60.8 ms`).
2. **`VICTORY_HEAP_SYNC_FIRST=1`** — overlaps descriptor-heap sync (`2.7–5.2 ms`) with `card_steps` planning (zero binary rebuild needed).
3. **O(1) 256-Slot Timing Wheel for `TextureQueue`** — replaces `HashMap` linear scan (`20.7x` faster in Demo 3).
4. **`AHEAD_GAP = 512 KiB` (`watch.rs`) + Unwatched `XMEM_CPU` (`xmem.rs`)** — cuts write-watch + CPU write-trap overhead (`-32%` gap overhead, `76x` on CPU-only heaps).
5. **SM 5.1 Bindless `CARD_COMPARE_MULTI_BATCH` (`host.rs`)** — collapses `~317` per-buffer `compare` dispatches/f to `~17/f` (`6.54x` faster CPU recording, bit-exact on hardware D3D12).
