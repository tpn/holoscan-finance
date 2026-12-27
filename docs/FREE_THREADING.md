# Free threading in Holoscan Finance

For host ingest, leave `--worker-mode auto` enabled. It selects one persistent
thread when the interpreter is running without the GIL and one spawned process
otherwise. Check `gil_enabled` in the report. A `t` ABI alone cannot tell you
which path ran.

On this machine the clearest wins were cheap transfers of immutable arrays and
parallel decode across independent books. With the GIL off, a CPU risk thread
left most foreground throughput intact. A single Python UDP drain still lost
more than 70% of the offered packets at 500 kpps under load. Keep native ingest
and GPU decode for high-rate feeds.

## Choosing a worker

| Option | Behavior |
| --- | --- |
| `auto` | Check `sys._is_gil_enabled()` at worker creation. Assume the GIL is enabled on Python 3.12. |
| `process` | Use spawn, with a private interpreter, BLAS configuration and CUDA context. Transfer host arrays through the process pool. |
| `thread` | Use a single-worker `ThreadPoolExecutor` in the application process. Share snapshots and avoid IPC. |

`RiskWorker`, `RollingRisk` and `CpuCrossCheck` take `worker_mode`. The CLI
option is available on `equity_analytics`, `market_data_bench` and `risk_bench`.
The legacy `executor="process"` parameter on rolling risk enables background
execution. The worker mode chooses the implementation. Explicit
`executor="inline"` and unconfigured `RollingRisk()` preserve inline execution.
GPU front ends keep inline GPU risk by default. An explicit CLI worker mode
can move it to a worker. The device-only microbenchmark in `risk_bench` stays
inline. The low-level `start_worker_pool` helper always spawns.

The requested mode stays in the configuration. Application risk reports record
the actual mode in `worker_mode` and, when applicable, `crosscheck_worker_mode`.
`risk_bench` records the selected mode for each backend, using the CPU worker
for `compare`. If a later extension import enables the GIL, existing workers
keep their original mode.

- Each worker owns its engine, tuning and incremental window cache. On a host
  slide, rolling risk detaches only new rows. A validated window can also need a
  full host snapshot. `RiskWorker.submit` copies writable inputs to `cpu_window`
  and `gpu_window` before returning. Read-only arrays and published port payloads
  must remain immutable, including their backing storage. Zero-copy describes
  the thread handoff after snapshot preparation.
- Device bars are complete before publication. A GPU worker thread selects the
  device, holds the vectors through completion and uses the engine's private
  nonblocking stream. A spawned worker stages device returns on the host.
- BLAS limits affect the process. In-process CPU worker calls serialize changes
  and restore the previous limits. Other BLAS clients can observe the temporary
  settings. Thread affinity applies to the worker itself. Existing BLAS threads
  retain their own affinity. Use process workers for independent limits or placement.
- Keep each ordered feed on one drain and each partition on its own `QuoteBars`.
  Batch updates and snapshots serialize on the same bars instance. Host packet
  accounting and ring admission share one lock acquisition per datagram.
  Shutdown signals the drain, waits for it and then closes its resources.
- A free-threaded process installs one stable GC dispatcher. Start and stop
  replace the tuple of active timers without removing callbacks during
  collection. Callbacks only time and enqueue samples. The ticker and readers
  aggregate under a lock. A reset excludes in-flight collections.
- Build the DAQIRI drain against the target ABI with pybind11 2.13 or newer
  for the free-threaded module declaration. Check native imports with warnings
  promoted to errors and inspect the live GIL state after imports.

## Reproduction

Run from the repository root in separate environments with NumPy, SciPy and
threadpoolctl (the `analytics` extra). The Linux UDP test needs loopback and
`UDP_SEGMENT`. Use a network namespace with loopback enabled. Allow several
GiB of RAM for the 10,000-book covariance engine. The SDK check runs when
the matching Holoscan package is installed and reports `unavailable` otherwise.

```bash
export PYTHONPATH="$PWD/python" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3.12 -W error::RuntimeWarning tools/freethreaded_bench.py --out py312.json
for py in python3.14t python3.15t; do
    for gil in 1 0; do
        "$py" -X gil="$gil" -W error::RuntimeWarning tools/freethreaded_bench.py \
            --out "$py-gil$gil.json"
    done
done
```

Use `--only udp`, `--only scaling`, `--only risk` or `--only sdk` to isolate
a test. Risk compares both modes unless `--worker-mode` is set. The JSON
includes individual trials, active GIL state, ABI flags and interpreter version.

These CPU measurements used the same 12 logical CPUs on a shared AMD
Threadripper PRO 7975WX in a Linux container with isolated loopback, NumPy
2.5.5, SciPy 1.18.1 and one BLAS thread. Each row names the interpreter and
live GIL state. The GIL-on controls use the same free-threaded binaries.
The detailed tables use the last of three complete sequential passes, each
with three trials per condition unless specified. Across the last pass, mean
non-idle time on the 12 CPUs ranged from 17% to 95% in five-second samples
(`mpstat`, including the benchmark). Load and library initialization varied
substantially. The [repeat measurements](#repeat-measurements) show how much
the results moved between passes.

## Live UDP reception

An independent spawned sender paced batches of 16 one-entry SBE datagrams
for one second per trial. The consumer drained the actual `UdpReceiver` ring
without decoding. Linux reported a 2 MiB socket buffer. The ring held 65,536
packets. All 90 trials were within 1% of the requested send rate and had zero
ring drops. Loss counts all sent datagrams absent from the consumer, including
leading and trailing losses invisible to sequence gaps.

Idle and loaded trials alternated order. Under load one thread serialized a
2,886-symbol volatility vector, 24 × 24 heatmap and bar counters to JSON,
waiting 3 ms between exports. Another allocated 2,000 cycles, called
`gc.collect()` and waited 25 ms per iteration. Rates vary with runtime speed.
Loss is the median percentage. The last three columns give medians of
per-trial maxima under load, all in ms. Gap measures receiver timestamps,
heartbeat measures lateness beyond 5 ms and GC measures the interval between
collection callbacks. That interval can exceed the time all threads were paused.

| Python / GIL | kpps | Idle loss % | Loaded loss % | Gap ms | Heartbeat ms | GC ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.12.14 on | 100 | 0.00 | 0.38 | 8.69 | 8.00 | 8.34 |
| 3.12.14 on | 250 | 32.77 | 58.86 | 9.23 | 8.71 | 8.77 |
| 3.12.14 on | 500 | 67.46 | 77.84 | 9.32 | 9.33 | 9.59 |
| 3.14.7t on | 100 | 0.14 | 54.22 | 13.86 | 19.31 | 13.80 |
| 3.14.7t on | 250 | 55.20 | 82.97 | 15.57 | 14.98 | 14.70 |
| 3.14.7t on | 500 | 76.47 | 91.26 | 17.89 | 20.96 | 15.36 |
| 3.14.7t off | 100 | 0.00 | 0.00 | 8.65 | 7.18 | 8.72 |
| 3.14.7t off | 250 | 26.78 | 40.40 | 8.01 | 7.95 | 8.87 |
| 3.14.7t off | 500 | 61.47 | 72.34 | 7.97 | 7.88 | 10.44 |
| 3.15.0rc2t on | 100 | 0.00 | 15.95 | 9.52 | 8.92 | 9.68 |
| 3.15.0rc2t on | 250 | 37.20 | 68.49 | 9.85 | 12.56 | 9.76 |
| 3.15.0rc2t on | 500 | 66.69 | 86.19 | 12.38 | 10.34 | 13.10 |
| 3.15.0rc2t off | 100 | 0.00 | 0.00 | 8.84 | 8.75 | 8.89 |
| 3.15.0rc2t off | 250 | 33.75 | 45.96 | 11.11 | 10.02 | 11.12 |
| 3.15.0rc2t off | 500 | 68.22 | 74.07 | 10.23 | 10.29 | 12.98 |

At 100 kpps with the GIL off, each build delivered all packets in two
loaded trials. The remaining trial lost 0.24% on 3.14t and 1.59% on 3.15t.
At 250 kpps loaded loss fell from 82.97% to 40.40% on 3.14t and from
68.49% to 45.96% on 3.15t when the GIL was disabled. The size of that
difference varied with load. The forced full collections showed no consistent
GC improvement on 3.15t. At 250 kpps its GIL-off GC maximum was higher
than both 3.12's and 3.14t's in all three passes. Loopback reception under
contention cannot establish NIC line rate.

## CPU risk and foreground interference

Each worker received 60 five-second bars. A new generation forced each full
rebuild. The first result's annual volatility was checked against NumPy.
Cold measures one new pool through the first result, including startup,
tuning and workspace initialization. Threads can reuse imports. Rebuild
is the median of seven subsequent submission-to-result times.

Handoff is a separate test with a prebuilt read-only 1,530,000-element
float64 array (12,240,000 bytes) and a tiny reply. Each of seven submissions
checked size, endpoints, PID and object identity. The table gives the median
round trip. It excludes snapshot construction and covariance computation.

Solo and busy give median foreground SBE decode and bar rates in thousands
of events/s. Each paired trial alternated order, with full rebuilds resubmitted
as they finished during the busy pass. The final in-flight result was checked
outside the foreground timer. Slowdown is the median paired
`100 × (1 − busy / solo)`. The median of ratios can differ
from the ratio of medians. Negative values mean the busy trial ran faster.
The −26.5% process result illustrates scheduling variation on this host.

| Python / GIL | Books | Mode | Cold ms | Rebuild ms | Handoff ms | Solo k/s | Busy k/s | Slowdown % |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.12.14 on | 2,886 | process | 689 | 26.9 | 34.664 | 626 | 579 | 8.4 |
| 3.12.14 on | 2,886 | thread | 290 | 21.9 | 0.022 | 641 | 322 | 49.9 |
| 3.12.14 on | 10,000 | process | 1821 | 250.0 | 28.126 | 649 | 640 | 1.2 |
| 3.12.14 on | 10,000 | thread | 1296 | 238.8 | 0.037 | 647 | 182 | 71.9 |
| 3.14.7t on | 2,886 | process | 880 | 28.4 | 21.768 | 570 | 511 | 10.8 |
| 3.14.7t on | 2,886 | thread | 412 | 22.9 | 0.045 | 371 | 164 | 55.7 |
| 3.14.7t on | 10,000 | process | 8783 | 776.7 | 34.129 | 481 | 355 | 4.8 |
| 3.14.7t on | 10,000 | thread | 1380 | 265.0 | 0.064 | 379 | 108 | 71.0 |
| 3.14.7t off | 2,886 | process | 742 | 27.0 | 18.637 | 612 | 553 | 3.8 |
| 3.14.7t off | 2,886 | thread | 415 | 22.8 | 0.040 | 617 | 586 | 1.8 |
| 3.14.7t off | 10,000 | process | 6167 | 288.5 | 19.072 | 624 | 599 | 2.9 |
| 3.14.7t off | 10,000 | thread | 1510 | 237.5 | 0.035 | 582 | 606 | -0.1 |
| 3.15.0rc2t on | 2,886 | process | 1099 | 35.8 | 47.775 | 354 | 229 | 34.7 |
| 3.15.0rc2t on | 2,886 | thread | 583 | 29.7 | 0.074 | 398 | 197 | 50.5 |
| 3.15.0rc2t on | 10,000 | process | 12168 | 318.9 | 56.727 | 330 | 417 | -26.5 |
| 3.15.0rc2t on | 10,000 | thread | 2415 | 303.0 | 0.086 | 367 | 111 | 69.6 |
| 3.15.0rc2t off | 2,886 | process | 750 | 27.4 | 28.925 | 635 | 640 | 2.0 |
| 3.15.0rc2t off | 2,886 | thread | 389 | 23.5 | 0.010 | 658 | 647 | 1.6 |
| 3.15.0rc2t off | 10,000 | process | 2479 | 274.6 | 34.947 | 630 | 642 | -0.8 |
| 3.15.0rc2t off | 10,000 | thread | 1847 | 258.0 | 0.010 | 600 | 605 | 2.9 |

At 10,000 books, a 3.12 thread reduced foreground throughput by 71.9%.
With the GIL off the observed slowdowns were −0.1% on 3.14t and 2.9% on
3.15t. The thread received the original array in every handoff trial. A
3.15t thread handed off 12.24 MB in 0.010 ms versus 34.947 ms for a process,
yet full rebuilds still took 258.0 and 274.6 ms respectively. That rebuild
ordering reversed in the second pass (680.1 and 498.8 ms). The handoff result
is much more stable than cold starts or full-engine speedups.

## Partitioned SBE decode and quote bars

Each pass decoded 8,192 packets of 30 quotes, grouped into batches of 32
packets. Threads started at a barrier and processed disjoint symbol ranges,
each with its own bar state. The timer spans the earliest start to the last
finish. The table shows median million events/s for the same 245,760 total
events. It excludes packing and pool startup.

| Python / GIL | 1 thread | 2 threads | 4 threads | 8 threads | 8 / 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3.12.14 on | 0.329 | 0.304 | 0.256 | 0.267 | 0.81× |
| 3.14.7t on | 0.313 | 0.269 | 0.224 | 0.200 | 0.64× |
| 3.14.7t off | 0.555 | 0.905 | 1.495 | 1.840 | 3.31× |
| 3.15.0rc2t on | 0.367 | 0.306 | 0.267 | 0.249 | 0.68× |
| 3.15.0rc2t off | 0.609 | 1.042 | 1.691 | 2.737 | 4.50× |

Eight independent shards reached 3.31× and 4.50× single-thread throughput
with the GIL off. All GIL-enabled configurations lost throughput at eight
threads. This partitioning assumes independent books and preserves order
within a shard.

## Repeat measurements

Each cell lists the first, second and final pass in order. The first and
final passes ran 3.12, 3.14t off, 3.15t on, 3.14t on and 3.15t off. The
second ran in reverse order. In the first pass only, the GIL-on controls on
free-threaded builds used direct GC callback registration. Later passes used
the same stable dispatcher in both modes on those builds. All 270 UDP trials
met the send-rate and ring checks above.

| Python / GIL | Loaded loss at 250 kpps (%) | GC max at 250 kpps (ms) | 10,000-book thread slowdown (%) | Decode 8 / 1 |
| --- | ---: | ---: | ---: | ---: |
| 3.12.14 on | 61.96 / 79.33 / 58.86 | 9.17 / 14.17 / 8.77 | 71.5 / 74.1 / 71.9 | 0.71 / 0.83 / 0.81 |
| 3.14.7t on | 62.56 / 81.21 / 82.97 | 8.71 / 13.99 / 14.70 | 74.7 / 73.8 / 71.0 | 0.60 / 0.77 / 0.64 |
| 3.14.7t off | 51.06 / 55.44 / 40.40 | 10.20 / 11.48 / 8.87 | 3.2 / -2.4 / -0.1 | 3.60 / 3.47 / 3.31 |
| 3.15.0rc2t on | 71.50 / 76.77 / 68.49 | 10.70 / 11.35 / 9.76 | 73.4 / 60.8 / 69.6 | 0.70 / 0.71 / 0.68 |
| 3.15.0rc2t off | 39.86 / 60.59 / 45.96 | 10.92 / 12.78 / 11.12 | 3.7 / 0.5 / 2.9 | 4.29 / 3.73 / 4.50 |

The direction of the loaded UDP difference between GIL modes held in every
pass at 250 kpps. The faster of the two GIL-off versions changed between
passes. The most repeatable effects were reduced foreground interference
and scaling across independent shards.

## SDK integration

The performance environments excluded the SDK. Separate `--only sdk` runs
used the Holoscan 5 graph API. The test compiled two partitions, ran a feed
on one lane and a threaded CPU `RollingRiskOp` and sink on the other, and
checked distinct native thread IDs, four ordered windows, NumPy volatility
and the GIL state through shutdown. Both free-threaded runs also passed
without forcing `-X gil=0`, with `RuntimeWarning` promoted to an error.
SDK versions below identify the runtime libraries.

| Python | SDK | GIL | Result |
| --- | --- | --- | --- |
| 3.12.3 | 5.0.0 | on | 4 / 4 windows |
| 3.14.7t | 5.1.0 development build | off | 4 / 4 windows |
| 3.15.0rc2t | 5.1.0 development build | off | 4 / 4 windows |
