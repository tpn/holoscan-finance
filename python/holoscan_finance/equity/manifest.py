# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The feed directory of one replay generation: symbols, sender port, market day.

``validate_manifest`` applies every manifest check and resolves the market midnight, so an
invalid date is rejected before the active generation is replaced. The result is an immutable ``FeedDirectory`` that ``ReplayDirectory``
publishes through a ``Knob``; decode and bars read it once per activation without a lock.
Generation ordering and sender-port reuse are the directory's checks, not this module's.
"""

from __future__ import annotations

import copy
import math
import types
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..marketdata import sbe_codec as sbe
from .mapping import PROTOCOL, TIMEZONE, day_start_ns

MANIFEST_FORMAT = "equity-replay-v1"


@dataclass(frozen=True)
class FeedDirectory:
    generation: int
    sender_port: int
    symbols: tuple[str, ...]
    date: str
    midnight_ns: int
    start_ns: int
    end_ns: int
    events: int
    profile: tuple
    manifest: types.MappingProxyType  # the accepted manifest (for /snapshot.profile)
    wire_version: int = 0
    instrument_keys: np.ndarray | None = field(default=None, compare=False, repr=False)
    initial_size: int = 0
    reload_sequence: int | None = None

    @property
    def universe(self) -> int:
        return len(self.symbols)

    @cached_property
    def book_ids(self) -> types.MappingProxyType:
        """Exact inverse of the final v1 directory, allocated only by the host oracle."""
        if self.instrument_keys is None:
            raise ValueError("missing sparse SBE directory")
        return types.MappingProxyType({int(k): i for i, k in enumerate(self.instrument_keys)})


def _symbol(value: object) -> bool:
    """1-128 characters that encode as UTF-8 (``/snapshot`` serves them; a lone surrogate
    from a JSON escape cannot be encoded)."""
    if not isinstance(value, str) or not 0 < len(value) <= 128:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _number(value: object) -> bool:
    """A JSON number ``/snapshot`` can serve back: no bool, no inf or NaN."""
    return type(value) is int or (type(value) is float and math.isfinite(value))


def validate_manifest(payload: dict) -> FeedDirectory:
    """Every manifest check plus the market day; ValueError on any failure."""
    if not isinstance(payload, dict):
        raise ValueError("invalid replay directory or generation")
    symbols = payload.get("symbols")
    generation = payload.get("generation")
    version = payload.get("wire_version", 0)
    if (
        payload.get("format") != MANIFEST_FORMAT
        or payload.get("wire_protocol") != PROTOCOL
        or payload.get("market_timezone") != TIMEZONE
        or type(payload.get("sender_port")) is not int
        or not 1 <= payload["sender_port"] <= 65535
        or not isinstance(symbols, list)
        or type(version) is not int
        or version not in (0, 1)
        or not 1 <= len(symbols) <= (0xFFFFFFFF if version else 10000)
        or not all(_symbol(s) for s in symbols)
        or len(set(symbols)) != len(symbols)
        or type(generation) is not int
        or generation <= 0
        or not isinstance(payload.get("date"), str)
        or type(payload.get("start_ns")) is not int
        or type(payload.get("end_ns")) is not int
        or payload["start_ns"] >= payload["end_ns"]
        or type(payload.get("events")) is not int
        or payload["events"] < 1
        or not isinstance(payload.get("profile"), list)
        or not all(  # [minute start (s), events] pairs
            isinstance(p, list) and len(p) == 2 and all(_number(x) for x in p)
            for p in payload["profile"]
        )
    ):
        raise ValueError("invalid replay directory or generation")
    midnight_ns = day_start_ns(payload["date"])  # ValueError for an invalid date
    keys = None
    initial = payload.get("initial_size", len(symbols))
    boundary = payload.get("reload_sequence")
    if version:
        raw = payload.get("instrument_keys")
        if (
            not isinstance(raw, list)
            or len(raw) != len(symbols)
            or not all(type(k) is int and 0 <= k < sbe.INSTRUMENT_KEY_NULL for k in raw)
        ):
            raise ValueError("invalid InstrumentKey directory")
        keys = np.asarray(raw, dtype=np.uint64)
        if len(np.unique(keys)) != len(keys):
            raise ValueError("duplicate InstrumentKey")
        keys.flags.writeable = False
    elif "instrument_keys" in payload:
        raise ValueError("InstrumentKey requires sparse SBE")
    # An intraday addition extends a prefix, keeping every existing BookId.
    if type(initial) is not int or not 1 <= initial <= len(symbols):
        raise ValueError("invalid initial directory size")
    if (initial == len(symbols)) != (boundary is None):
        raise ValueError("directory suffix and reload sequence must be specified together")
    if boundary is not None and (
        not version
        or type(boundary) is not int
        or not 2 <= boundary <= min(payload["events"], sbe.MAX_SEQUENCE - 1)
    ):
        raise ValueError("invalid sparse directory reload")
    # A private deep copy: the caller (an HTTP body, a replay loop's base manifest) may reuse
    # or mutate its dict after publication.
    manifest = copy.deepcopy(payload)
    return FeedDirectory(
        generation=generation,
        sender_port=manifest["sender_port"],
        symbols=tuple(manifest["symbols"]),
        date=manifest["date"],
        midnight_ns=midnight_ns,
        start_ns=manifest["start_ns"],
        end_ns=manifest["end_ns"],
        events=manifest["events"],
        profile=tuple(manifest["profile"]),
        manifest=types.MappingProxyType(manifest),
        wire_version=version,
        instrument_keys=keys,
        initial_size=initial,
        reload_sequence=boundary,
    )
