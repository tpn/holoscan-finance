# Native SBE v1 wire benchmark

`holoscan_finance.tools.wire_bench` runs finite, single-peer synthetic sessions.
Select `--ingest verbs-ud` for RoCE v2 UD or `--ingest udp-native` for Linux
`recvmmsg`. Neither path loads DPDK or DAQIRI. Use a trusted test link with
specific IPv4 addresses. The TCP rendezvous checks session parameters and
exchanges addresses and timing. It provides no authentication or retransmission
of market data.

## Build on both peers

Use a little-endian Linux host with CMake 3.24+, Python 3.12+ and its headers,
pybind11, a C++17 compiler and a CUDA toolkit matching the installed PerfectHash
CUDA SDK. The verbs build needs recent rdma-core headers and libraries
(`libibverbs`, `libmlx5`, DMA-BUF registration) and the CUDA driver. For UDP
only, add `-DWIRE_VERBS=OFF`. Use the [PerfectHash tree](https://github.com/tpn/perfecthash/tree/f95541255b2a8092ad4a0967a4bc3c6b39d2a881)
at the same revision as the SDK. The build consumes its
`examples/cuda-holoscan-finance-sbe` kernels, replay format and serial reference
directly. The receive path needs a CUDA GPU and about 1 GiB of free memory
for the default run. Allow additional space for CUDA initialization and
directory construction.

Set `PH_SOURCE` to that tree, `PH_PREFIX` to the SDK installation, `BUILD` to
an empty build directory and `SM` to the target CUDA architecture.

```bash
cmake -S python/holoscan_finance/ingest/native/wire -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$SM" \
  -DPERFECTHASH_SOURCE="$PH_SOURCE" -DCMAKE_PREFIX_PATH="$PH_PREFIX" \
  -DPython_EXECUTABLE="$(command -v python3)" \
  -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"
cmake --build "$BUILD" -j4
export PYTHONPATH="$PWD/python:$BUILD${PYTHONPATH:+:$PYTHONPATH}"
python3 -m pytest -q tests/python/gpu/test_wire.py
```

The GPU tests use the repository's pytest and CuPy tier. They exercise kernel
UDP loopback, replay, corrupted state and route detection, loss at both ends,
a duplicate, dense v0 and a retired key. They need about 1 GiB of test storage.

## Run

In both shells set `LOCAL` and `PEER` from that machine's perspective. Use
the same mode, packet count, entry count, cut and TCP port on both ends.

```bash
bench=(python3 -m holoscan_finance.tools.wire_bench)
feed=(--ingest verbs-ud --packets 240000 --switch-packet 120000)
link=(--local "$LOCAL" --peer "$PEER" --port 26400)
```

Generate on the sender first. The capture is the concatenation of exactly
the submitted SBE payloads without network headers or slot padding.

```bash
"${bench[@]}" generate "${feed[@]}" --capture quotes.bin
```

Start the receiver with Holoscan SDK 5 and NumPy available. Omit `--graph`
to exercise the same native drain without the SDK. Use a fresh trace path.

```bash
"${bench[@]}" receive "${feed[@]}" "${link[@]}" --graph \
  --compete-us 20000 --state live.bin
```

Within five seconds of `READY`, run on the sender.

```bash
"${bench[@]}" send "${feed[@]}" "${link[@]}" --capture quotes.bin --pps 1000000
```

After a successful run, bring the sender's capture and the receiver's trace
together on a host with the same build and compare them.

```bash
"$BUILD/wire_verify" quotes.bin live.bin 16 120000
```

Repeat with `--ingest udp-native` and verifier entry count 25. UD uses
16 entries (920 bytes plus a 40-byte GRH reservation) even on jumbo links.
UDP uses 25 (1,424 bytes). The feed is a 24-byte header and 56-byte v1 entries.
A different `--entries` must fit these limits and be passed to the verifier.
For a fixed directory use cut 0 everywhere, including generation.
Try `--pps` 200000, 500000, 1000000, 2000000 and 0 (unpaced), each with
`--compete-us` 0, 5000 and 20000. Each invocation handles one trial.

## What the counters mean

* The sender stages the capture before rendezvous and submits up to 64 packets
  per burst. Offered pps uses actual submission time including the final
  pacing interval. Achieved pps divides strictly ordered packets by the longer
  of that interval and the first receive through last GPU completion and
  repost. The latter includes closing the last bar. Setup, saving the trace
  and offline verification are outside the measurement. Compare actual
  offered rates before interpreting a lossless result.
* A Python thread repeatedly calls a native sleep that retains the GIL, with
  a one-millisecond break. `hold_min_ns` and `completed_under_gil` measure the
  shortest hold and packet completions observed inside holds. Check both to
  establish overlap. The C++ drain needs no interpreter calls. Use
  `--drain-core` to pin it to an available logical CPU.
* The drain claims contiguous runs in a 16,384-slot ring, up to 4,096 packets
  or 1.5 ms per batch. It waits for CUDA before reusing any 2,048-byte slot.
  UD checks PCI topology, CUDA support and write ordering, enables synchronous
  memory operations and tries device MR registration then DMA-BUF. Where
  required it flushes device writes after polling. Integrated or unsupported
  systems use a registered pinned mapped ring. UDP always uses mapped host
  memory. Read `mode` and `detail` to identify the path taken.
* Gaps count missing packets across the entire negotiated range, including
  leading and trailing loss. Duplicates, reordering, malformed packets and
  unknown keys abort. With loss the receiver exits nonzero, reports partial
  throughput and withholds analytics and traces. The 250 ms idle cutoff after
  traffic starts can count very late packets as missing.

## Operator and reference contract

In this opt-in mode `GpuSbeSourceOp` owns a `WireSession` supplied by reference.
GPU decode, bars and rolling volatility run on the native worker. The events
port emits one final report with requested book samples to `CallbackSinkOp`.
The default DAQIRI mode still emits device batches for `QuoteBarsOp`. The
finite options graph is separate from the dense equity risk application.

This benchmark accepts the generated v1 quote schedule, with one event bar per
packet and 23 five-second closes. Event time advances independently of the
sender pace. The first 20 closes cover 2,048 hot books, the next includes the
30,000 expiring series, and the last two cover the full directory. The 1.5M
keys use CompactPilot with full-key verification and explicit book ordinals.
Both immutable directories are prepared before reception. The worker splits
a burst at the first new sequence, closes the old bar, resets only replaced
books and publishes the new epoch before processing the suffix. `switch_ns`
includes the close, reset and synchronization. This measures activation of
a prepared update and excludes construction time.

The binary trace is local to this build. It holds the final states in book
order, closed timestamps, marks, returns and volatilities for the above
prefixes, and every routed BookId in wire order. The verifier independently
replays the sender's bytes through PerfectHash's host `sbe::Reference`. Its
union of old and new keys gives each new series a fresh identity. It compares
each routed ordinal, every close record and all final state bits, including
NaNs. For full coverage check `before` and `after` are both 1500000,
`replacements` is 30000 and `finite_vol` is nonzero on the reload run.
Short test tapes exercise a subset of the books.
