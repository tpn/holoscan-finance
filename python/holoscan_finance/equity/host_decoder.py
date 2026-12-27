# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python reference SBE decode of host packet batches: the processor of ``SbeDecodeOp``.

The rules: a packet is stale without a directory or from a sender port other than the
directory's; otherwise ``mapping.decode_packet`` runs under the directory's generation,
midnight and universe, and a ``ValueError`` or ``struct.error`` counts the packet as
malformed. The default is the Python reference. Native mode reuses a dense routing table
across generations with the same number of symbols.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from ..marketdata.gpu_decoder import DecodeCounts
from .mapping import decode_packet

if TYPE_CHECKING:
    from ..marketdata.native_cpu import NativeBatch, NativeDecoder
    from ..marketdata.records import ReplayBatch
    from ..payloads import PacketBatch
    from .manifest import FeedDirectory


class HostSbeDecoder:
    """Per-batch decoder. Counts are returned, never stored."""

    def __init__(self, *, native: bool = False, threads: int = 1) -> None:
        self.native = native
        self.threads = threads
        self._cache: tuple[int, NativeDecoder] | None = None

    def _for_directory(self, directory: FeedDirectory) -> NativeDecoder:
        cached = self._cache
        if cached is None or cached[0] != directory.universe:
            from ..marketdata.native_cpu import NativeDecoder

            decoder = NativeDecoder(directory.universe, threads=self.threads)
            self._cache = cached = directory.universe, decoder
        return cached[1]

    def decode_group(
        self, batch: PacketBatch, directory: FeedDirectory | None
    ) -> tuple[list[NativeBatch] | list[ReplayBatch], DecodeCounts]:
        """Keep native columns and per-packet metadata together for the graph."""
        if self.native and directory is not None:
            return self._for_directory(directory).decode_group(batch, directory)
        return self.decode(batch, directory)

    def decode(
        self, batch: PacketBatch, directory: FeedDirectory | None
    ) -> tuple[list[ReplayBatch], DecodeCounts]:
        """One ``ReplayBatch`` per accepted packet, in receive order, and the call's counts."""
        if directory is None:
            return [], DecodeCounts(0, len(batch.items), 0)
        if self.native:
            return self._for_directory(directory).decode_host(batch, directory)
        out: list[ReplayBatch] = []
        messages = stale = malformed = 0
        for data, recv_ns, _wire_count, peer in batch.items:
            if peer is None or peer[1] != directory.sender_port:
                stale += 1
                continue
            try:
                batches, count = decode_packet(
                    data,
                    recv_ns,
                    generation=directory.generation,
                    midnight_ns=directory.midnight_ns,
                    universe=directory.universe,
                )
            except (ValueError, struct.error):
                malformed += 1
                continue
            messages += count
            out.extend(batches)
        return out, DecodeCounts(messages, stale, malformed)
