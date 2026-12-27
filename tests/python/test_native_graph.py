# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host adapters used by the native graph, without a dependency on Holoscan or CUDA."""

import socket
from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import pytest

from holoscan_finance.equity.host_decoder import HostSbeDecoder
from holoscan_finance.equity.manifest import validate_manifest
from holoscan_finance.equity.mapping import PROTOCOL, TIMEZONE
from holoscan_finance.equity.synthetic import synthetic_capture, synthetic_tape
from holoscan_finance.ingest.host_receivers import UdpReceiver
from holoscan_finance.marketdata.bar_builder import BarBuilder
from holoscan_finance.marketdata.framing import PcapFrames, udp_frame, write_pcap
from holoscan_finance.marketdata.sbe_codec import pack_packet, packet_count
from holoscan_finance.payloads import PacketBatch
from holoscan_finance.settings import BarSettings
from holoscan_finance.telemetry.capture import CaptureTap
from holoscan_finance.telemetry.stats import IngestStats
from holoscan_finance.validation.compare import HostReference

needs_native = pytest.mark.skipif(
    find_spec("holoscan_finance._perfecthash_cpu") is None, reason="needs FINANCE_PERFECTHASH_CPU"
)


@needs_native
def test_native_host_chain_and_capture(tmp_path):
    tape, path = tmp_path / "tape", tmp_path / "day.pcap"
    manifest = synthetic_tape(tape, symbols=40, packets=600, seconds=900)
    synthetic_capture(tape, path, drop_every=97)
    directory = validate_manifest(
        dict(
            manifest,
            generation=5,
            sender_port=40000,
            wire_protocol=PROTOCOL,
            market_timezone=TIMEZONE,
        )
    )
    payloads = PcapFrames.read(path).payloads()
    payloads[12] = payloads[12][:-1]  # framing failure
    payloads[24] += b"x"  # trailing octet, rejected after framing
    payloads.insert(50, payloads[49])  # duplicate
    write_pcap(path, (udp_frame(p, src_port=directory.sender_port) for p in payloads))
    frames = PcapFrames.read(path)
    settings = BarSettings()
    ref = HostReference(directory, settings)
    native = HostReference(directory, settings, native=True, threads=4)
    ref.feed(frames, workers=1)
    native.feed(frames)
    assert native.decode_counts() == ref.decode_counts()
    assert native.counters() == ref.counters()
    assert native.counters()["sequence_gaps"] > 0 and native.counters()["stale_packets"] == 1
    times, rows = ref.closed_bars()
    got_times, got_rows = native.closed_bars()
    assert len(times) > settings.window_bars and np.isfinite(rows).any()
    np.testing.assert_array_equal(got_times, times)
    np.testing.assert_array_equal(np.isnan(got_rows), np.isnan(rows))
    np.testing.assert_array_max_ulp(got_rows, rows, maxulp=1)

    tap = CaptureTap()
    start = tap.start(10, directory.generation, "cpu")["start_ns"]
    items = [(p, start + i, packet_count(p), ("127.0.0.1", 40000)) for i, p in enumerate(payloads)]
    items.append((payloads[0], start, 30, ("127.0.0.1", 40001)))
    batch = PacketBatch(tuple(items), sum(item[2] for item in items))
    decoder = HostSbeDecoder(native=True, threads=4)
    (group,), counts = decoder.decode_group(batch, directory)
    expected, want = HostSbeDecoder().decode(batch, directory)
    assert counts == want and (counts.stale, counts.malformed) == (1, 2)
    assert group.n_packets == len(expected)
    decoded, _ = decoder.decode(batch, directory)
    for a, b in zip(decoded, expected, strict=True):
        assert (a.recv_wall_ns, a.sequence, a.wire_count) == (
            b.recv_wall_ns,
            b.sequence,
            b.wire_count,
        )
        assert a.events.dtype == b.events.dtype and a.events.tobytes() == b.events.tobytes()
    tap.record_native_batch(group)
    assert tap.capture.packet_count == len(expected) and tap.capture.events == counts.messages

    builder = BarBuilder(settings, backend="cpu-native", native_threads=4)
    builder.reset(directory)
    window = builder.observe([group])
    assert window is not None and not window.device
    assert window.recv_ns == expected[-1].recv_wall_ns
    assert all(not part.flags.writeable for part in window.parts)
    np.testing.assert_array_equal(window.times, times[-settings.window_bars :])
    np.testing.assert_array_max_ulp(window.rows, rows[-settings.window_bars :], maxulp=1)
    assert builder.expected == ref.tracker.expected
    assert builder.sequence_gaps == ref.tracker.sequence_gaps
    builder.reset(replace(directory, generation=6))
    assert builder.observe([group]) is None and builder.counters().events == 0
    assert builder.stale_packets == group.n_packets + 1


@pytest.mark.parametrize("native", [False, pytest.param(True, marks=needs_native)])
def test_udp_framing_preserves_peer_and_datagrams(native):
    stats = IngestStats()
    rx = UdpReceiver(
        host="127.0.0.1",
        port=0,
        recv_buf=1 << 20,
        ring_size=16,
        keep_alive=False,
        recv_timeout_s=0.25,
        stats=stats,
        cpu_native=native,
    )
    heartbeat = pack_packet(b"", 1)
    long_packet = pack_packet(bytes(48), 1) + bytes(4096)  # preserve tail for decode rejection
    rx.start()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.connect(rx._sock.getsockname())
            for p in (heartbeat, b"bad", long_packet):
                sender.send(p)
            peer = sender.getsockname()
        rx._thread.join(timeout=3)
        assert not rx._thread.is_alive() and stats.error is None
        assert stats.packets == 2 and stats.malformed_packets == 1
        first, last = rx.poll(10).items
        assert first[0] == heartbeat and last[0] == long_packet
        assert first[3] == last[3] == peer
        assert 0 < first[1] <= last[1] and rx.eof
    finally:
        rx.stop()


@needs_native
def test_native_udp_reports_socket_error():
    from holoscan_finance._perfecthash_cpu import receive_udp

    with open("/dev/null", "rb") as file, pytest.raises(OSError):
        receive_udp(file.fileno(), 0)
