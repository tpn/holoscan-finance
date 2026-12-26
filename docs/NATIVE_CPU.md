# Native CPU replay prototype

This optional Linux backend runs the packet loop, routing and quote bars in C++17.
The Python and GPU paths remain available without the extension. Build with Python
3.12 or later, NumPy, pybind11, CMake 3.24+, a C++ compiler with OpenMP and the
[PerfectHash](https://github.com/tpn/perfecthash/tree/f95541255b2a8092ad4a0967a4bc3c6b39d2a881)
online SDK. Set `PH_SRC` to that checkout. For x86-64 use a CPU with AVX2 and install
NASM and LLVM objcopy. The ARM64 JIT uses NEON.

```bash
prefix="$PWD/build-sdk/install"
flags=()
if [ "$(uname -m)" = x86_64 ]; then
    flags=(-DCMAKE_C_FLAGS=-march=x86-64-v3 -DCMAKE_CXX_FLAGS=-march=x86-64-v3)
fi
cmake -S "$PH_SRC" -B build-sdk -DCMAKE_BUILD_TYPE=Release \
    -DPERFECTHASH_BUILD_PROFILE=online-rawdog-jit -DPERFECTHASH_ENABLE_NATIVE_ARCH=OFF \
    -DPERFECTHASH_ENABLE_INSTALL=ON -DBUILD_TESTING=OFF \
    -DCMAKE_INSTALL_PREFIX="$prefix" "${flags[@]}"
cmake --build build-sdk -j --target install
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DFINANCE_PERFECTHASH_CPU=ON \
    -DCMAKE_PREFIX_PATH="$prefix" -DPython3_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build-native -j
export PYTHONPATH="$PWD/build-native/python/lib${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -o pythonpath=tests/python tests/python/test_native*.py
```

Keep the build directory and SDK library available at runtime. This is a build-tree
extension. Use a separate build directory for Python-only runs.

## Offline

```bash
data=(--pcap data/synth/day.pcap --tape data/synth/tape)
bench=(--packets 0 --group-msgs 131072 --threads 1,4,8,16,32)
python -m holoscan_finance.tools.decode_bench "${data[@]}" "${bench[@]}" --cpu-ph
python -m holoscan_finance.tools.decode_bench "${data[@]}" "${bench[@]}" --sparse-books 1500000
python -m holoscan_finance.tools.gpu_validate "${data[@]}" --decoder cpu-ph --native-threads 4
python -m holoscan_finance.tools.gpu_validate "${data[@]}" --decoder cpu-ph --native-threads 4 --bars --drop-every 1009
python -m holoscan_finance.tools.gpu_validate "${data[@]}" --decoder cpu-ph --native-threads 4 --bars --sparse-books 1500000
```

Use `--only-cpu-ph` to omit Python, Numba and CUDA timings or `--skip-gpu` to
omit CUDA alone. The decoder receives staged host slots. Benchmark times exclude
pcap reads, staging, fixture generation, directory construction, JIT and the
sparse routing precheck. Each fused call includes sequence handling, stripe
partitioning and closed rows. The v1 fixture keeps the source observation
values, assigns shuffled option books, and redistributes event times over 150 s
to bound the cost of full-width rows. It produces 30 closes on a large capture.
A 60-bar window of marks and returns at 1.5 million books occupies 1.44 GB
before snapshots and validation copies. Use groups that close at most one
window when checking every bar with the validator.

## Feed contracts

`holoscan_finance.marketdata.native_cpu.NativeDecoder(n, threads=t)` accepts
the same dense SBE as the host reader, including aligned extensions and empty
heartbeats. Dense IDs use a RawDog CHM01 batch lookup and an exact ID check.
Pass `keys=` with an ordered directory of unique uint64 keys to select sparse
mode. Each v1 entry has a null dense ID (65535), an InstrumentKey at byte 48
and a minimum stride of 56 bytes. Larger aligned strides and later versions
can carry ignored trailing fields. All-ones keys are reserved. An unknown key
rejects its whole packet. CompactPilot probes prefetch eight keys at a time
and compare the full key in a packed slot. Book IDs are the original ordinals.
Huge-page advice is best effort. At a 1500-byte IPv4 MTU, use at most 25 v1
entries per UDP datagram.

Use `decoder.decode_packets` for decoded columns, or
`NativeQuoteBars.decode_observe` for fused decode and bars in one GIL release.
Do not mutate input arrays during a call. Keep one writer per stream and
replace the engine on a generation change. Each worker owns a contiguous range
of book IDs. Stable partitioning preserves wire order for repeated quotes,
halts and volume additions. Gaps invalidate both return endpoints. Every stripe
applies closes at the same event position. The adapter also accepts ReplayBatch
and exposes the usual window, snapshot and counter methods.

A time-order error in a group raises before the native engine commits updates,
including any gap resets and late-event counts in that group. Python can commit
partial state on this error path. Discard the rejected group and reinitialize
the stream before comparing subsequent state.

## Holoscan SDK 5

```bash
python examples/market_data_bench/market_data_bench.py "${data[@]}" \
    --check --pps 0 --cpu-native --native-threads 4 --report check.json
python examples/equity_analytics/equity_analytics.py --ingest udp \
    --analytics-backend cpu --cpu-native --native-threads 1
```

Live graphs retain the equity manifest and dense wire protocol. Normal
`/manifest` registration and sender-port checks still apply. The host paths
use `SbeDecodeOp(cpu_native=True)` and `QuoteBarsOp(backend="cpu-native")`.
UDP uses recvmmsg with a wall-clock stamp per burst. The DAQIRI host path
keeps its existing transport. Python still handles socket accounting,
graph messages and risk scheduling. Choose a worker count that fits the
lane CPU mask. Small live groups often benefit from a single worker.

With `--check`, both bars operators consume the same GPU-decoded batches.
The native CPU twin includes device-to-host copies. After draining,
HostReference independently decodes the capture using the native path.
Run gpu_validate separately to check both engines against the Python oracle.
The graph rate uses the upstream first-to-last GPU bars arrival interval.
It excludes startup, drain tail and post-run checks. Record wall time too,
use the same kernel-cache conditions, and compare equal captures.
