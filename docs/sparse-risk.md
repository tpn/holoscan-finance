# Sparse rolling risk

The default `--risk-mode dense` keeps the original [statistics](METHODOLOGY.md#statistics).
Use a sparse mode to compute annualized volatility for every eligible instrument
while bounding the number of covariance pairs. Both modes work with the existing
feed. They do not change its wire format or raise its instrument limit.

| Mode | Covariance set |
| --- | --- |
| `sparse-topk` | Up to `--topk-cov` eligible books, default 256, range 24–2,048 |
| `per-root-topk` | Up to `--per-root-k` eligible books per underlying, default 8, range 1–32, then the same global cap |

Both stages rank by decreasing observed sample variance, breaking exact ties by
increasing BookId. A root can contribute fewer than its cap. It has no reserved
slot. For example, 1,500 roots with 1,020 eligible contracts each produce 12,000
candidates for 256 slots at the defaults. With just one root the same settings
produce eight names and 28 distinct pairs.

## Use in an application

Add `--risk-mode sparse-topk` or `--risk-mode per-root-topk --per-root-k 8` to
`equity_analytics` or `market_data_bench`. Choosing a sparse mode enables GPU
risk by default. The equity application also accepts `--analytics-backend cpu`
on host ingest. Live `compare` requires dense mode. Use `risk_bench --check`
for CPU/GPU comparisons of sparse results.

A BookId is the instrument's ordinal in the directory. On the first observation
of a book in a generation, the bars engine appends a column for it. Earlier
history is missing. Closed windows retain their original mapping when the active
set grows. The applications group 21-character OCC option symbols by the first
six characters with trailing spaces removed. Other symbols use their full name.
A newly appended strike can belong to an earlier root.

For direct use, construct `CovarianceEngine("gpu", risk_mode="per-root-topk",
root_ids=labels)` with an integer label per directory entry. Pass `book_ids`
(one unique uint32 ID per active column) and `universe` (directory size) to
`update` for compact input. Without these arguments the columns are in BookId
order. Without root labels the engine assumes consecutive groups of 1,020 books.
Use a new engine when the directory's root mapping changes.

- `eligible_indices` and `annual_vol` are aligned NumPy arrays in BookId order.
  They cover all eligible names. The engine synchronizes its GPU work before
  returning. Sparse process workers also preserve the arrays. When supplying
  immutable NumPy `parts` to a GPU engine, reuse the retained row objects to
  upload only new bars. A replacement matrix must be transferred and checked.
- `covariance_indices` gives the BookId order of the selected matrix. Pair
  counts, mean correlation and up to 32 × 32 evenly spaced probes use this
  set. The heatmap uses up to 24 selected names in variance order.
- The sparse dashboard's `universe` is a BookId-to-symbol object. Snapshot and
  capture JSON restrict ID and volatility vectors to the covariance set. The
  `eligible` count and dashboard history median still cover all eligible names.
  The dashboard omits the matrix and probes.
- Moments require linear space in the active width. Selected pairs replay
  signed row updates since the last rebuild so new pairs include earlier bars.
  The engine rebuilds after a discontinuity, on cancellation, every 256 calls,
  or before retired rows would exceed 512 MiB. Current bars, directory state
  and selection scratch are separate from that limit.

## GPU selection

`--topk-backend auto` uses a compatible optional CUB selector when present and
otherwise uses CuPy. A short launch checks kernel image compatibility once
per GPU and selector. The CPU uses NumPy. The default installation needs no C++
build. Force a GPU backend to check its availability and inspect `topk_backend`
in the result for the path used.

- `cupy` caches the BookId permutation until the active mapping changes. Each
  global selection uses one stable sort. Per-root selection sorts rows of
  BookId-ordered scores. Similar-length roots share a batch to bound padding.
- `cccl` uses `cub::DeviceTopK::MaxPairs` on a lazy key of eligible variance
  (negative infinity for exclusions) and complemented uint32 BookId.
  `cub::DeviceBatchedTopK::MaxPairs` receives BookId-ordered rows, requests
  GPU-to-GPU determinism, smaller-index tie breaking and sorted output. The
  final ranking resolves equal-key output order explicitly.
- `coop` opts into a Python CuTe DSL kernel for per-root selection. It needs
  compatible `cuda-coop-cutlass` and `nvidia-cutlass-dsl` packages exposing
  `cuda.coop.cutlass.topk_max_pairs`. The first call compiles the kernel.
  One block per root finds the threshold and fills boundary ties in BookId
  order. No local CMake build is needed.

Both accelerated batched paths accept up to 1,024 active contracts per root.
Larger roots use CuPy in auto mode. CUB global selection needs CCCL 3.5 or
later in this build. The deterministic sorted batched API needs SM 90 or later
and CCCL 3.6 or later. CCCL 3.5 rejects those requirements and builds only the
global selector.

### Optional CUB build

Use a complete CCCL source or installation tree. CMake also searches the
`cuda-coop-cutlass` wheel's `cuda/coop/cutlass/_headers` bundle and a development
checkout under `$HOME/src/cccl`. The CUDA 13.2 toolkit headers in the Holoscan
5.0 image alone are too old. To build inside the image with a read-only CCCL
mount at `/cccl`, run the following from the repository root, choosing the
architecture for your device.

```bash
cmake -S . -B build-topk -DFINANCE_BUILD_CCCL_TOPK=ON \
    -DCCCL_ROOT=/cccl -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build-topk -j8
export PYTHONPATH="$PWD/build-topk/python/lib:$PYTHONPATH"
```

Omit `-DCCCL_ROOT` to search for the wheel bundle with the selected Python
interpreter. Keep the build directory on `PYTHONPATH` to use the library.

## Verify and measure

The benchmark generates consecutive synthetic BookIds. `--strikes-per-root`
sets their grouping even when using shuffled columns from `--returns`.
`--boundary-ties` injects 320 equal high-variance books globally or per full
root. At the million-book scale use short runs since `--check` retains results.

```bash
python3 -m holoscan_finance.tools.risk_bench --risk-mode sparse-topk \
    --sizes 50,500,2886,10000,1530000 --windows 2 --large-windows 1 --check
python3 -m holoscan_finance.tools.risk_bench --risk-mode per-root-topk \
    --sizes 1530000 --strikes-per-root 1020 --large-windows 1 --check --boundary-ties
python3 -m holoscan_finance.tools.risk_bench --risk-mode sparse-topk \
    --backends gpu --topk-backend cccl --sizes 1530000 --large-windows 11
```

The independent float64 oracle checks IDs exactly, walks global variance order
to enforce root quotas, and computes covariance only on the selected columns.
Numerical comparisons use the benchmark's existing tolerances. `engine_ms`
includes synchronized result transfers. `wall_ms` wraps the rolling-risk call,
including publication of the in-memory result. Both exclude feed processing,
bar generation, the independent oracle and HTTP serialization. The first
sparse window includes plan construction and any remaining JIT compilation.
The benchmark reports it separately from one-bar slides. Automatic garbage
collection is suspended during engine timing, as in dense mode.
