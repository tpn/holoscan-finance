# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read synthetic observation tapes produced by ``tools.synth``.

``open_tape`` validates the manifest and maps ``events.bin`` without loading it into RAM.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..marketdata.records import EVENT_DTYPE
from .manifest import manifest_format


def open_tape(path: str | Path, *, allow_v1: bool = False) -> tuple[dict, np.memmap]:
    """The manifest and a read-only map of the records; ValueError for another format or an
    incomplete tape. Only the host reference path supports opt-in v1 directories."""
    p = Path(path)
    m = json.loads((p / "manifest.json").read_text())
    version = m.get("wire_version", 0)
    if m.get("format") != manifest_format(version) or m.get("record_bytes") != EVENT_DTYPE.itemsize:
        raise ValueError("unsupported prepared tape format")
    # A v0 decoder given a large v1 universe could accept the null ID as book 65535.
    if version and not allow_v1:
        raise ValueError("this tool requires a v0 tape")
    if (p / "events.bin").stat().st_size != m["events"] * EVENT_DTYPE.itemsize:
        raise ValueError("incomplete prepared tape")
    return m, np.memmap(p / "events.bin", dtype=EVENT_DTYPE, mode="r", shape=(m["events"],))
