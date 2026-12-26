# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Run with the optional native module on PYTHONPATH. No RDMA device needed."""

import json
import socket
import struct
import subprocess
import time
from pathlib import Path

import pytest

from holoscan_finance.tools import wire_bench


@pytest.mark.parametrize(("kind", "entries"), [("verbs-ud", "17"), ("udp-native", "26")])
def test_wire_mtu(kind, entries):
    with pytest.raises(SystemExit) as exc:
        wire_bench.main(["receive", "--ingest", kind, "--entries", entries])
    assert exc.value.code == 2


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
    rx.start(tx.address(), -1)
    try:
        assert tx.run(rx.address(), 10000) >= 6_500_000
        report = _poll(rx)
        assert report["gaps"] == 0 and report["switched_at"] == 32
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
@pytest.mark.parametrize("fault", ["drop", "duplicate", "v0", "retired"])
def test_wire_rejects_bad_stream(tmp_path, fault):
    native = pytest.importorskip("_hf_wire")
    path = tmp_path / "capture"
    native.generate(str(path), 64, 16, 32)
    payload = path.read_bytes()
    frames = [bytearray(payload[i : i + 920]) for i in range(0, len(payload), 920)]
    if fault == "drop":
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
        rx.start(list(struct.pack("!H", sock.getsockname()[1]) + bytes(30)), -1)
        try:
            for frame in frames:
                sock.sendto(frame, (ip, port))
            if fault == "drop":
                report = _poll(rx)
                assert report["gaps"] == 2 and not report["analytics_valid"]
                with pytest.raises(RuntimeError, match="analytics invalid"):
                    rx.snapshot([0])
            else:
                with pytest.raises(RuntimeError, match="invalid"):
                    _poll(rx)
        finally:
            rx.stop()
