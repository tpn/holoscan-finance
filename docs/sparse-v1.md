# Sparse SBE replay and active-book risk

The default sender uses SBE v0 and the default risk mode is `dense`. Neither
requires PerfectHash. The two choices are independent. For a large options
directory, select **both** `--wire-version 1` when generating the capture and
`--risk-mode sparse-topk` when running analytics. A dense FP64 matrix alone
would take 18 TB for 1.5 million books. Replay with dense risk rejects v1
directories larger than 65,535 books.

## Build the optional GPU decoder

Work from the repository root inside the [development container](../Dockerfile)
with a visible GPU. Build both native libraries there so their CUDA toolkits
match. Set `PH_SOURCE` to a mounted [PerfectHash source tree](https://github.com/tpn/perfecthash/tree/f95541255b2a8092ad4a0967a4bc3c6b39d2a881).
If you already have an installation exporting `PerfectHash::PerfectHashCuda`,
set `prefix` to that installation and skip the first build.

```bash
prefix="$PWD/build/sparse-prefix"
cmake -S "$PH_SOURCE" -B build/ph -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_CUDA_ARCHITECTURES=native \
  -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DPERFECTHASH_USE_CUDA=ON \
  -DPERFECTHASH_BUILD_EXES=OFF -DPERFECTHASH_ENABLE_TESTS=OFF \
  -DPERFECTHASH_ENABLE_INSTALL=ON -DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF
cmake --build build/ph --target install --parallel 4

cmake -S . -B build/router -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_CUDA_ARCHITECTURES=native -DFINANCE_BUILD_TESTING=OFF \
  -DFINANCE_BUILD_ROUTER=ON
cmake --build build/router --target install --parallel 4
export HF_ROUTER_LIBRARY="$prefix/lib/libhf_router.so"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
```

Rebuild the C++20 bridge after editing the XML or CuPy decoder. CMake embeds
the same schema offsets and warp-per-packet kernel in the shared library.

## Generate and replay

Each option root contributes 1,000 contracts across ten weekly expiries,
50 strikes and two sides. The example appends 30,000 contracts at strike 100
halfway through the data packets. Three of every four observations sweep the
directory and one revisits a frequently updated book. The end marker closes
the last bar.

```bash
day=data/sparse-options
python3 -m holoscan_finance.tools.synth --out "$day" --wire-version 1 \
  --options-roots 1500 --reload-strikes 30000 --packets 100000 --seconds 600

python3 examples/market_data_bench/market_data_bench.py \
  --pcap "$day/day.pcap" --tape "$day/tape" --pps 200000 --require-lossless \
  --risk gpu --risk-mode sparse-topk --interval 0.005 --report market.json

python3 examples/equity_analytics/equity_analytics.py --ingest replay \
  --pcap "$day/day.pcap" --tape "$day/tape" --replay-pps 200000 --port 0 \
  --analytics-backend gpu --risk-mode sparse-topk --interval 0.005 \
  --exit-when-drained --expect-windows 10 --timeout-s 120 --report headless.json
```

Use `--pps 0` for unpaced market replay. The default replay buffer can hold
back traffic. Add `--require-realtime` to a paced run to fail on retries or
ring waits. Both examples replay from GPU memory without using a NIC.
Inspect `routing`, `unknown` and `added_book_hits` in the market report or
under `ingest` in the headless report. The last counter counts observations,
including repeat visits to a new book. Risk analyzes the newest available
window and may supersede older ones. `--expect-windows 10` sets a minimum.

For equities, replace the two option flags with `--symbols 10000` and choose
a fresh output directory. Compare `--risk-mode dense` with
`--risk-mode sparse-topk --topk-cov 512` on that same capture. Specifying both
`--symbols` and `--options-roots` generates a mixed directory.

## Wire and directory contract

The default `sbe_codec.SCHEMA_PATH` points to the frozen [v0 schema](../python/holoscan_finance/marketdata/sbe_schema_v0.xml).
The [v1 schema](../python/holoscan_finance/marketdata/sbe_schema.xml) retains the
24-byte prefix and the v0 fields. V0 uses 48-byte entries with a dense
`SecurityID` from 0 through 65,534. The manifest opts into v1 with
`wire_version: 1`. V1 requires `SecurityID = 0xffff` and a little-endian
uint64 `InstrumentKey` at offset 48. The schema makes the key optional for
compatibility. The sparse profile rejects the all-ones null value.
Readers accept later versions with 8-byte aligned strides of at least 56 bytes.
At a 1,500-byte IPv4 MTU the generator fits 25 v1 entries or 30 v0 entries.
Synthetic options pack an OSI symbol into a replay key with a base-27 root
starting at bit 44, days since 2000-01-01 at bit 28, a put flag at bit 27
and strike in thousandths in the low 27 bits. Equity keys are space-padded
eight-byte ASCII tickers read as little-endian integers.

The index in the manifest's unique `instrument_keys` array is the uint32
`BookId`. Replay builds the initial prefix and the full directory before the
drain starts. At `reload_sequence`, each GPU lane selects the new table by
its own wire sequence, even within a packet. Existing IDs, marks and return
history survive. Replaying an unchanged mapping and cutover schedule reuses
the tables across passes. The lower-level `CompactPilot(keys, initial_size=n)` API
also allows a single synchronous `reload(sequence)` during a session. Finish
it before submitting the first batch that can reach the boundary. Publication
is atomic and each launch holds its snapshot. Both paths require the final
key list up front and support one append-only change per generation.

`--router-layout auto` uses Packed16 when L2 exceeds 32 MiB and 16 bytes per
reserved book fit within 75% of L2. Otherwise it uses Split12. Tag16 is an
explicit override with a 16-bit prefilter. All three compare the entire key.
Budget 16, 12 or 14 bytes per slot respectively, plus the hash index for
each resident table. `--unknown-policy RejectPacket` is the default.
`DropUnknownObservation` leaves a `UINT32_MAX` ID that consumes wire sequence
but cannot update a bar. The lossless gate also checks unknowns.

## Risk scope and limits

Sparse bars maintain a compact index of books observed since the generation
began. The index can grow to the full directory. State arrays scale with
directory size. Bar history scales with active books times window length
(60 five-second bars by default, with 20 required to start). The risk
engine updates per-book moments and ranks eligible books by descending
sample variance, breaking ties by BookId. Eligibility requires finite returns
throughout the window, sample variance above `1e-20` and positive variance
from the rolling moments. Annualized volatility covers all eligible books.

`--topk-cov` defaults to 256 and accepts 24 through 2,048. Full covariance,
correlation, pair count, mean correlation and covariance probes cover only
the selected books. The heatmap uses the highest-ranked 24, or fewer if
necessary. Pair storage is quadratic in K. The engine replays signed bar
updates for selected pairs and rebuilds when retaining more expired
returns would exceed 512 MiB. Allow additional memory for sorting, window
copies, the replay ring and the capture. Replaying the history takes work
proportional to K² times the number of signed rows since the last rebuild.

The result follows the dense Python list API. Publishing IDs and volatility
takes linear host work for eligible books, outside the reported engine time.
Compare wall time as well as engine time in `risk_bench`. The replay graph uses
inline GPU analytics. A process worker copies the entire compact window on
each submission, which can be expensive when most books are active.

The v1 generator uses NumPy. Use the matching pcap and tape for GPU replay.
The external UDP replay sender, GPU encoder and Numba decoder remain v0-only.
The Python host oracle rejects unknown packets. Sparse risk supports CPU and
GPU engines, but GPU replay uses GPU analytics and the `compare` backend
requires dense risk. V1 `decode_bench` times GPU decode and decode plus bars
only, excluding directory construction and covariance.
