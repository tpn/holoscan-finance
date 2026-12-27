# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic v1 option routing fixture for the offline CPU benchmark and validator."""

from __future__ import annotations

import struct
from datetime import date

import numpy as np

from ..marketdata import sbe_codec as sbe

_ENTRY = np.dtype([("base", sbe.ENTRY_DTYPE), ("InstrumentKey", "<u8")])
_LANES = (sbe.MAX_PAYLOAD - sbe.PACKET_HEADER) // _ENTRY.itemsize  # 25 at a 1500-byte MTU


def option_keys(books: int) -> np.ndarray:
    """First ``books`` contracts from PerfectHash examples/hft-ticker-routing/symbols.hpp."""
    if not 1 <= books <= 1_500_000:
        raise ValueError("the synthetic directory supports 1 to 1,500,000 contracts")
    # 1,500 three-letter roots in AAA, BAA, ... order, 10 weekly expiries,
    # 50 strikes in thousandths of a dollar, call then put. Root letters use base 27.
    root, contract = np.divmod(np.arange(books, dtype=np.uint64), 1000)
    name = ((root % 26 + 1) * 27 + (root // 26 % 26 + 1)) * 27 + (root // 676 + 1)
    days = (date(2027, 1, 15) - date(2000, 1, 1)).days + (contract // 100) * 7
    strike = (50 + contract % 100 // 2) * 1000
    return (name << 44) | (days << 28) | ((contract % 2) << 27) | strike


def option_packets(payloads: list[bytes], midnight_ns: int, books: int):
    """Return v1 payloads, directory and independent expected BookIds for each sequence.

    Keep v0 prices, sizes and event kinds. Regenerate sequence and event time over 150 s
    (30 full closes). Shuffle the book assignments, visiting every book at least once
    when the input is large enough. This measures routing and dense bar maintenance on
    a synthetic tape. The prices do not model option pricing.
    """
    keys = option_keys(books)
    count = sum(sbe.inspect_packet(p)[1] for p in payloads)
    if count < 2:
        raise ValueError("the sparse fixture requires at least two observations")
    entries = np.empty(count, _ENTRY)
    at = 0
    for p in payloads:
        _, src = sbe.parse_packet(p)
        entries["base"][at : at + len(src)] = src
        at += len(src)
    rng = np.random.default_rng(7)
    ids = rng.integers(books, size=count, dtype=np.uint32)
    if count >= books:
        ids[:books] = np.arange(books, dtype=np.uint32)
        rng.shuffle(ids)
    entries["base"]["TransactTime"] = midnight_ns + np.linspace(
        0, 150 * 10**9, count, dtype=np.uint64
    )
    entries["base"]["SecurityID"] = 0xFFFF
    entries["InstrumentKey"] = keys[ids]
    header = sbe.HEADER.pack(sbe.ROOT_BLOCK_LENGTH, sbe.TEMPLATE_ID, sbe.SCHEMA_ID, 1)
    packets = []
    for lo in range(0, count, _LANES):
        part = entries[lo : lo + _LANES]
        prefix = header + struct.pack("<Q4xHH", lo + 1, _ENTRY.itemsize, len(part))
        packets.append(prefix + part.tobytes())
    return packets, keys, ids
