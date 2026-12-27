# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Run with the optional native module on PYTHONPATH. No RDMA device needed."""

import json
import socket
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from holoscan_finance.tools import wire_bench


@pytest.mark.parametrize(("kind", "entries"), [("verbs-ud", "17"), ("udp-native", "26")])
def test_wire_mtu(kind, entries):
    with pytest.raises(SystemExit) as exc:
        wire_bench.main(["receive", "--ingest", kind, "--entries", entries])
    assert exc.value.code == 2


@pytest.mark.parametrize("eof", [False, True])
def test_wire_phase_budgets_and_sender_eof(monkeypatch, eof):
    # Advance a simulated clock past the old shared ten-second deadline.
    args = SimpleNamespace(
        ingest="udp-native",
        packets=65,
        entries=16,
        switch_packet=32,
        compete_us=0,
        local="127.0.0.1",
        peer="127.0.0.1",
        port=26400,
        state="trace",
        setup_timeout_s=30,
        run_timeout_s=40,
        export_timeout_s=60,
        idle_timeout_ms=900,
    )
    clock = Mock(return_value=0)
    monkeypatch.setattr(wire_bench, "time", SimpleNamespace(monotonic=clock))
    session = wire_bench.WireSession(args)
    assert session.phase == ("setup", 30)
    rx = Mock()
    rx.address.return_value = bytes(32)
    rx.poll.return_value = dict(
        packets=64 if eof else 65, gaps=int(eof), observations=1024 if eof else 1040, receive_ns=500
    )
    monkeypatch.setattr(wire_bench, "_endpoint", lambda *params: rx)
    listener = MagicMock()
    monkeypatch.setattr(wire_bench.socket, "create_server", lambda *a, **kw: listener)
    sender, control = socket.socketpair()
    with sender, control:
        listener.__enter__.return_value.accept.return_value = (control, (args.peer, 1))
        sender.sendall(wire_bench._signature(args) + bytes(32))
        clock.return_value = 25
        session.start(0, -1)
        assert session.phase == ("run", 65)
        rx.start.assert_called_once_with([0] * 32, -1, 900, 40)
        if not eof:
            sender.sendall(struct.pack("!Q", 1000))
        sender.shutdown(socket.SHUT_WR)
        clock.return_value = 64
        report = session.poll()
        assert session.phase == ("export", 124)
        assert report["gaps"] == int(eof)
        if eof:
            assert report["send_ns"] is report["achieved_pps"] is None
            rx.save.assert_not_called()
        else:
            assert report["send_ns"] == 1000
            rx.save.assert_called_once_with("trace", 60)
        session.stop()


def _poll(rx):
    while (result := rx.poll()) is None:
        time.sleep(0.001)
    return result


@pytest.mark.gpu
def test_udp_epoch_and_replay(tmp_path):
    native = pytest.importorskip("_hf_wire")
    capture = str(tmp_path / "capture")
    state = tmp_path / "state"
    # Exercise a switch inside a partial burst, then a final single datagram.
    native.generate(capture, 65, 16, 32)
    ip = "127.0.0.1"
    args = "udp-native", ip, ip, native.Config(65, 16, 32)
    tx = native.Sender(*args, capture)
    rx = native.Receiver(*args, 0)
    # At 128 pps the second burst comes 500 ms later, beyond the old cutoff.
    rx.start(tx.address(), -1, idle_timeout_ms=2000)
    try:
        assert tx.run(rx.address(), 128) >= 507_812_500
        report = _poll(rx)
        assert report["gaps"] == 0 and report["switched_at"] == 32
        assert report["end_reason"] == "complete"
        assert report["analytics_valid"] and report["observations"] == 65 * 16
        rx.save(str(state))
    finally:
        rx.stop()

    verify = Path(native.__file__).with_name("wire_verify")
    cmd = [verify, capture, state, "16", "32"]
    result = json.loads(subprocess.check_output(cmd))
    assert result["finite_vol"] > 0 and result["bars"] == 23
    # Corrupt one routed book, one bar and one final state independently
    # of the oracle's implementation.
    with state.open("r+b") as f:
        for offset in (0, 1_500_000 * 528, state.stat().st_size - 4):
            f.seek(offset)
            byte = f.read(1)[0]
            f.seek(offset)
            f.write(bytes([byte ^ 1]))
    bad = subprocess.run(cmd, check=False, capture_output=True)
    errors = json.loads(bad.stdout)
    assert bad.returncode == 1
    assert errors["route_errors"] == errors["bar_errors"] == errors["state_errors"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("fault", ["drop", "timeout", "duplicate", "v0", "retired"])
def test_wire_rejects_bad_stream(tmp_path, fault):
    native = pytest.importorskip("_hf_wire")
    path = tmp_path / "capture"
    native.generate(str(path), 64, 16, 32)
    payload = path.read_bytes()
    frames = [bytearray(payload[i : i + 920]) for i in range(0, len(payload), 920)]
    if fault in {"drop", "timeout"}:
        frames = frames[1:-1]
    elif fault == "duplicate":
        frames[1] = frames[0]
    elif fault == "v0":
        frames[0][6] = 0
    else:
        # The same ordinal starts the sweeps on either side of the cut.
        frames[32][72:80] = frames[31][72:80]
    ip = "127.0.0.1"
    rx = native.Receiver("udp-native", ip, ip, native.Config(64, 16, 32), 0)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((ip, 0))
        port = struct.unpack("!H", bytes(rx.address()[:2]))[0]
        peer = list(struct.pack("!H", sock.getsockname()[1]) + bytes(30))
        if fault == "timeout":
            rx.start(peer, -1, idle_timeout_ms=0, run_timeout_s=0.5)
        else:
            rx.start(peer, -1)
        try:
            for frame in frames:
                sock.sendto(frame, (ip, port))
            if fault in {"drop", "timeout"}:
                report = _poll(rx)
                assert report["gaps"] == 2 and not report["analytics_valid"]
                assert report["end_reason"] == ("idle" if fault == "drop" else "run_timeout")
                with pytest.raises(RuntimeError, match="analytics invalid"):
                    rx.snapshot([0])
            else:
                with pytest.raises(RuntimeError, match="invalid"):
                    _poll(rx)
        finally:
            rx.stop()


@pytest.mark.gpu
def test_wire_cross_thread_teardown():
    native = pytest.importorskip("_hf_wire")
    import cupy as cp

    gpu = min(1, cp.cuda.runtime.getDeviceCount() - 1)
    with cp.cuda.Device(gpu):
        owners = [
            native.Receiver("udp-native", "127.0.0.1", "127.0.0.1", native.Config(64, 16, 32), gpu)
        ]

    def release():
        cp.cuda.Device(0).use()
        owners.pop()
        return cp.cuda.runtime.getDevice()

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(release).result() == 0
