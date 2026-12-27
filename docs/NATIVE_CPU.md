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
cmake --build build-sdk -j8 --target install
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DHOLOSCAN_FINANCE_NATIVE_CPU=ON \
    -DCMAKE_PREFIX_PATH="$prefix" -DPython3_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build-native -j8
export PYTHONPATH="$PWD/build-native/python/lib${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -o pythonpath=tests/python tests/python/test_native*.py
```

Keep the build directory and SDK library available at runtime. The build also
accepts `-DFINANCE_PERFECTHASH_CPU=ON`. Use separate build directories for
Python-only runs and each Python ABI. To include the [native wire receiver](WIRE_INGEST.md)
in the same build, also enable `HOLOSCAN_FINANCE_NATIVE_WIRE` and supply its
CUDA and PerfectHash dependencies.

## Free-threaded Python

For CPython 3.14t or 3.15t, run the build above with the free-threaded
interpreter as `python` and pybind11 2.13 or newer. Use versions of NumPy,
CMake and pybind11 that support the chosen ABI (for example NumPy 2.5.5,
CMake 4.5.1 and pybind11 3.1.0). Check the default import before explicitly
disabling the GIL for the parallel decode test.

```bash
python -W error::RuntimeWarning -c \
    'import sys, holoscan_finance._perfecthash_cpu; assert not sys._is_gil_enabled()'
python -X gil=0 -W error::RuntimeWarning -m pytest -o pythonpath=tests/python \
    tests/python/test_native_cpu.py::test_parallel_decode_and_bars
```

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
Do not mutate input arrays during a call. Threads can share a decoder and
run separate bars engines in parallel. Calls that update the same
`NativeQuoteBars` instance serialize, including publication of counters and
closed windows. Lock acquisition order does not guarantee feed order. Keep one
ordered writer per stream and replace the engine on a generation change.
Each OpenMP worker owns a contiguous range
of book IDs. Stable partitioning preserves wire order for repeated quotes,
halts and volume additions. Gaps invalidate both return endpoints. Every stripe
applies closes at the same event position. The adapter also accepts ReplayBatch
and exposes the usual window, snapshot and counter methods.

A time-order error raises before the native operation commits updates,
including any gap resets and late-event counts planned inside that operation.
If `observe_sequence` receives a single precombined `ReplayBatch` with a
sequence gap, Python's `SequenceTracker` resets marks **before** calling the
native operation. Invalid event ordering then raises with those marks already
cleared. Discard the rejected group and reinitialize the bars engine and
sequence tracker before resuming that stream.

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
