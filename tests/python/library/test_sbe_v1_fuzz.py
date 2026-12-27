# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Differential fuzzing of v1 host decode against a scalar wire reader."""

from __future__ import annotations

import random
import struct
from math import nan

import numpy as np
from library.test_host_decoder import MIDNIGHT, directory, packets
from library.test_sbe_v1 import GOLDEN_V1, KEY

from holoscan_finance.equity.host_decoder import HostSbeDecoder
from holoscan_finance.equity.manifest import SPARSE_MANIFEST_FORMAT, validate_manifest
from holoscan_finance.marketdata.gpu_decoder import DecodeCounts
from holoscan_finance.marketdata.records import EVENT_DTYPE

NULL_KEY = (1 << 64) - 1


def _mutate(rng, index):
    # Two golden quotes, optionally extended. Keep a case number in the root padding.
    version, stride = rng.choice(((1, 56), (2, 64)))
    entry = GOLDEN_V1[24:] + rng.randbytes(stride - 56)
    data = bytearray(GOLDEN_V1[:24] + entry * 2)
    struct.pack_into("<HQIHH", data, 6, version, index + 1, index, stride, 2)
    at = 24 + rng.randrange(2) * stride
    match index % 10:
        case 0:
            del data[rng.randrange(20, len(data)) :]
        case 1:
            data.extend(rng.randbytes(rng.randint(1, 16)))
        case 2:
            data[rng.randrange(24)] ^= 1 << rng.randrange(8)
        case 3:
            struct.pack_into("<Q", data, 8, rng.choice((0, 2**63 - 3, 2**63 - 2, NULL_KEY)))
        case 4 | 5:  # dual tags, null fallback and unknown keys with a valid dense ID
            struct.pack_into("<H", data, at + 44, rng.randrange(2))
            struct.pack_into("<Q", data, at + 48, rng.choice((KEY, 0, NULL_KEY, KEY ^ 1)))
        case 6:
            struct.pack_into("<BB", data, at + 46, rng.randrange(5), rng.choice((2, 17, 42)))
            data[at + 24 : at + 32] = rng.randbytes(8)  # LastPx
            data[at + 40 : at + 44] = rng.randbytes(4)  # LastQty
        case 7:
            data[at + rng.randrange(8)] ^= 1 << rng.randrange(8)
        case _:
            data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
    return bytes(data)


def _price(value):
    return nan if value == -(2**63) else float(value) / 10000


def _qty(value):
    return nan if value == 0xFFFFFFFF else value


def _reference(data):
    """Read the fixed fields directly, independently of both XML and NumPy wire layouts."""
    if len(data) < 24:
        return None
    root, template, schema, version, seq = struct.unpack_from("<HHHHQ", data)
    start = 8 + root + 4
    if (
        (template, schema) != (1, 18502)
        or not version
        or root < 12
        or start % 8
        or start > len(data)
    ):
        return None
    stride, count = struct.unpack_from("<HH", data, start - 4)
    if stride < 56 or stride % 8 or start + stride * count != len(data):
        return None
    if count and (not seq or seq + count >= 2**63):
        return None
    rows = []
    previous = MIDNIGHT
    for at in range(start, len(data), stride):
        t, bid, ask, last, bs, ask_size, qty, dense, kind, status, key = struct.unpack_from(
            "<QqqqIIIHBBQ", data, at
        )
        book = dense if key == NULL_KEY else {KEY: 0, 0: 1}.get(key)
        if book not in (0, 1) or not previous <= t < MIDNIGHT + 86400 * 10**9:
            return None
        if kind not in (1, 2, 3) or status not in (2, 17, 255) or (kind == 3 and status == 255):
            return None
        previous = t
        quote = (_price(bid), _price(ask), _qty(bs), _qty(ask_size)) if kind == 1 else (nan,) * 4
        trade = (_price(last), _qty(qty)) if kind == 2 else (nan, nan)
        rows.append((t, book, 0, kind, status == 2, *quote, *trade))
    return seq, np.array(rows, dtype=EVENT_DTYPE)


def test_host_decode_240000_mutated_packets():
    manifest = dict(
        directory().manifest,
        format=SPARSE_MANIFEST_FORMAT,
        wire_version=1,
        symbols=["A", "B"],
        initial_keys=[KEY, 0],
        added_keys=[],
        reload_sequence=None,
    )
    feed = validate_manifest(manifest)
    decoder = HostSbeDecoder()
    rng = random.Random(7)
    for first in range(0, 240_000, 1000):
        data = [_mutate(rng, first + i) for i in range(1000)]
        accepted, counts = decoder.decode(packets(data), feed)
        expected = [(i, *ref) for i, p in enumerate(data) if (ref := _reference(p)) is not None]
        assert 0 < len(expected) < len(data)
        messages = sum(len(rows) for _, _, rows in expected)
        assert counts == DecodeCounts(messages, 0, len(data) - len(expected)), first
        for batch, (i, seq, rows) in zip(accepted, expected, strict=True):
            assert batch.recv_wall_ns == 1000 + i and batch.sequence == seq, first + i
            assert batch.sequence_count == len(rows), first + i
            assert batch.events.tobytes() == rows.tobytes(), first + i
