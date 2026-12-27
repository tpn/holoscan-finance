# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Finite SBE v1 sessions. Use TCP for rendezvous and timing, never for quotes."""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import threading
import time


def _signature(args) -> bytes:
    return struct.pack(
        "!4s?III",
        b"HFV1",
        args.ingest == "verbs-ud",
        args.packets,
        args.entries,
        args.switch_packet,
    )


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("wire deadline expired")
    return left


def _read(sock, size, deadline):
    data = bytearray()
    while len(data) < size:
        sock.settimeout(_remaining(deadline))
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError("wire control connection closed")
        data.extend(chunk)
    return bytes(data)


def _endpoint(args, sender, device=0):
    import _hf_wire as native

    config = native.Config(args.packets, args.entries, args.switch_packet)
    params = args.ingest, args.local, args.peer, config
    if sender:
        return native.Sender(*params, args.capture)
    return native.Receiver(*params, device)


def send(args):
    tx = _endpoint(args, True)
    deadline = time.monotonic() + args.setup_timeout_s
    with socket.create_connection(
        (args.peer, args.port), _remaining(deadline), (args.local, 0)
    ) as sock:
        sock.settimeout(_remaining(deadline))
        sock.sendall(_signature(args) + bytes(tx.address()))
        peer = list(_read(sock, 32, deadline))
        deadline = time.monotonic() + args.run_timeout_s
        elapsed = tx.run(peer, args.pps, args.run_timeout_s)
        sock.settimeout(_remaining(deadline))
        sock.sendall(struct.pack("!Q", elapsed))
    return {"sent": args.packets, "send_ns": elapsed, "offered_pps": 1e9 * args.packets / elapsed}


class WireSession:
    """Owner shared by the SDK source and the standalone native benchmark."""

    def __init__(self, args):
        self.args = args
        self.ingest = args.ingest
        self.rx = self.control = self.thread = None
        self.phase = ("setup", time.monotonic() + args.setup_timeout_s)
        self.finished = threading.Event()
        self.holds = []

    def _compete(self):
        while not self.finished.is_set():
            self.holds.append(self.rx.hold_gil(self.args.compete_us))
            self.finished.wait(0.001)

    def start(self, gpu_device, drain_core):
        a = self.args
        _, deadline = self.phase
        self.rx = _endpoint(a, False, gpu_device)
        with socket.create_server((a.local, a.port), backlog=1) as listener:
            listener.settimeout(_remaining(deadline))
            print("READY", flush=True)
            self.control, (peer, _) = listener.accept()
        signature = _signature(a)
        if peer != a.peer or _read(self.control, len(signature), deadline) != signature:
            raise ValueError("wire peer or session mismatch")
        remote = list(_read(self.control, 32, deadline))
        deadline = time.monotonic() + a.run_timeout_s
        self.phase = ("run", deadline)
        self.rx.start(remote, drain_core, a.idle_timeout_ms, a.run_timeout_s)
        self.control.settimeout(_remaining(deadline))
        self.control.sendall(bytes(self.rx.address()))
        if a.compete_us:
            self.thread = threading.Thread(target=self._compete, name="gil-holder")
            self.thread.start()

    def _join(self):
        self.finished.set()
        if self.thread and self.thread.ident is not None:
            self.thread.join()

    def poll(self):
        report = self.rx.poll()
        if report is None:
            return None
        self._join()
        a = self.args
        # Sender failure must not hide measured sequence loss or fabricate
        # an offered rate from a partial receive interval.
        try:
            (elapsed,) = struct.unpack("!Q", _read(self.control, 8, self.phase[1]))
        except (EOFError, ConnectionError, TimeoutError):
            elapsed = None
        window = max(elapsed, report["receive_ns"]) if elapsed else None
        deadline = time.monotonic() + a.export_timeout_s
        self.phase = ("export", deadline)
        if a.state and not report["gaps"]:
            self.rx.save(a.state, _remaining(deadline))
        return dict(
            report,
            ingest=self.ingest,
            send_ns=elapsed,
            offered_pps=1e9 * a.packets / elapsed if elapsed else None,
            achieved_pps=1e9 * report["packets"] / window if window else None,
            quotes_s=1e9 * report["observations"] / window if window else None,
            compete_us=a.compete_us,
            holds=len(self.holds),
            hold_min_ns=min((ns for _, _, ns in self.holds), default=0),
            completed_under_gil=sum(end - start for start, end, _ in self.holds),
        )

    def snapshot(self, books):
        return self.rx.snapshot(books)

    def stop(self):
        self._join()
        if self.rx:
            self.rx.stop()
            self.rx = None
        if self.control:
            self.control.close()
            self.control = None


def receive(args):
    session = WireSession(args)
    try:
        if args.graph:
            from ..app.wire_graph import run_graph

            return run_graph(session, args.gpu_device, args.drain_core)
        session.start(args.gpu_device, args.drain_core)
        while (report := session.poll()) is None:
            time.sleep(0.001)
        return report
    finally:
        session.stop()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["generate", "send", "receive"])
    p.add_argument("--ingest", required=True, choices=["udp-native", "verbs-ud"])
    p.add_argument("--local", help="specific local IPv4 address")
    p.add_argument("--peer", help="peer IPv4 address")
    p.add_argument("--port", type=int, default=26400, help="receiver TCP rendezvous port")
    p.add_argument("--packets", type=int, default=240000)
    p.add_argument("--entries", type=int, help="default 16 (UD) or 25 (UDP)")
    p.add_argument("--switch-packet", type=int, default=0, help="first new packet, zero disables")
    p.add_argument("--pps", type=int, default=200000, help="sender pace, 0 unthrottled")
    p.add_argument("--setup-timeout-s", type=float, default=30, help="setup and TCP rendezvous")
    p.add_argument("--run-timeout-s", type=float, default=10, help="traffic and sender timing")
    p.add_argument("--export-timeout-s", type=float, default=60, help="trace and final report")
    p.add_argument(
        "--idle-timeout-ms", type=int, default=250, help="after traffic starts, 0 disables"
    )
    p.add_argument("--capture", help="output for generate, input for send")
    p.add_argument("--state", help="save receiver trace after a lossless session")
    p.add_argument("--compete-us", type=int, choices=[0, 5000, 20000], default=0)
    p.add_argument("--graph", action="store_true", help="receive via SDK 5 GpuSbeSourceOp")
    p.add_argument("--gpu-device", type=int, default=0)
    p.add_argument("--drain-core", type=int, default=-1)
    a = p.parse_args(argv)
    limit = 16 if a.ingest == "verbs-ud" else 25
    if a.entries is None:
        a.entries = limit
    if not 1 <= a.entries <= limit or not 46 <= a.packets <= 2000000:
        p.error(f"expected 1..{limit} entries and 46..2000000 packets")
    if a.switch_packet and not 22 <= a.switch_packet < a.packets - 1:
        p.error("invalid strike replacement boundary")
    if a.role != "receive" and not a.capture:
        p.error("--capture is required")
    if a.role == "generate":
        import _hf_wire as native

        native.generate(a.capture, a.packets, a.entries, a.switch_packet)
        return 0
    if not a.local or not a.peer or not 0 < a.port < 65536:
        p.error("specify --local and --peer IPv4 addresses and a valid port")
    if not all(0 < s <= 86400 for s in (a.setup_timeout_s, a.run_timeout_s, a.export_timeout_s)):
        p.error("timeouts must be positive and at most 86400 seconds")
    if not 0 <= a.idle_timeout_ms <= 86400000:
        p.error("idle timeout must be in 0..86400000 ms")
    if a.role == "send" and (a.pps < 0 or (a.pps and a.packets / a.pps >= a.run_timeout_s)):
        p.error("sender pacing must fit the run timeout")
    if a.compete_us and hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled():
        p.error("--compete-us requires an enabled GIL")
    result = send(a) if a.role == "send" else receive(a)
    print(json.dumps(result, allow_nan=False))
    return 1 if result.get("gaps") or not result["send_ns"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
