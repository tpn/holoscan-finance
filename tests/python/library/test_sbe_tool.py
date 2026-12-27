# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schema and the codec's reading of it, checked against the FIX SBE reference tool.

``sbe-tool`` (uk.co.real-logic:sbe-all) validates the v0 and v1 XML files against the SBE 1.0
schema rules with warnings fatal and generates a C++ codec; a probe compiled against that
codec prints the layout it encodes (identifiers, block lengths, every field's offset, length,
id and null value, the enum values, the price exponent), which must equal what
``sbe_codec`` derived from the XML on its own. Runs when ``java``, ``g++`` and the jar are
present (``scripts/fetch_sbe_tool.sh``, or ``SBE_TOOL_JAR``); skipped otherwise.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from holoscan_finance.marketdata import sbe_codec as sbe

REPO = Path(__file__).resolve().parents[3]
PROBE = r"""
#include <cstdio>
#include "holoscan_finance_sbe/MarketDataIncrementalRefresh.h"
using namespace holoscan_finance::sbe;
typedef MarketDataIncrementalRefresh M;
typedef M::NoMDEntries E;
int main() {
    std::printf("{\"schemaId\": %u, \"version\": %u, \"templateId\": %u, \"rootBlockLength\": %u,\n",
                (unsigned)M::sbeSchemaId(), (unsigned)M::sbeSchemaVersion(),
                (unsigned)M::sbeTemplateId(), (unsigned)M::sbeBlockLength());
    std::printf("\"headerLength\": %u, \"groupSizeLength\": %u, \"entryBlockLength\": %u, \"groupId\": %u,\n",
                (unsigned)MessageHeader::encodedLength(), (unsigned)GroupSizeEncoding::encodedLength(),
                (unsigned)E::sbeBlockLength(), (unsigned)M::NoMDEntriesId());
    std::printf("\"seqNum\": [%u, %u, %u], \"priceExponent\": %d, \"priceNull\": %lld, \"priceLength\": %u,\n",
                (unsigned)M::seqNumId(), (unsigned)M::seqNumEncodingOffset(), (unsigned)M::seqNumEncodingLength(),
                (int)PriceNULL4::exponent(), (long long)PriceNULL4::mantissaNullValue(),
                (unsigned)PriceNULL4::encodedLength());
    std::printf("\"entries\": {");
    std::printf("\"TransactTime\": [%u, %u, %u], ", (unsigned)E::transactTimeId(), (unsigned)E::transactTimeEncodingOffset(), (unsigned)E::transactTimeEncodingLength());
    std::printf("\"BidPx\": [%u, %u, %u], ", (unsigned)E::bidPxId(), (unsigned)E::bidPxEncodingOffset(), (unsigned)PriceNULL4::encodedLength());
    std::printf("\"OfferPx\": [%u, %u, %u], ", (unsigned)E::offerPxId(), (unsigned)E::offerPxEncodingOffset(), (unsigned)PriceNULL4::encodedLength());
    std::printf("\"LastPx\": [%u, %u, %u], ", (unsigned)E::lastPxId(), (unsigned)E::lastPxEncodingOffset(), (unsigned)PriceNULL4::encodedLength());
    std::printf("\"BidSize\": [%u, %u, %u, %u], ", (unsigned)E::bidSizeId(), (unsigned)E::bidSizeEncodingOffset(), (unsigned)E::bidSizeEncodingLength(), (unsigned)E::bidSizeNullValue());
    std::printf("\"OfferSize\": [%u, %u, %u, %u], ", (unsigned)E::offerSizeId(), (unsigned)E::offerSizeEncodingOffset(), (unsigned)E::offerSizeEncodingLength(), (unsigned)E::offerSizeNullValue());
    std::printf("\"LastQty\": [%u, %u, %u, %u], ", (unsigned)E::lastQtyId(), (unsigned)E::lastQtyEncodingOffset(), (unsigned)E::lastQtyEncodingLength(), (unsigned)E::lastQtyNullValue());
#if WIRE_VERSION
    std::printf("\"InstrumentKey\": [%u, %u, %u, %llu], ", (unsigned)E::instrumentKeyId(), (unsigned)E::instrumentKeyEncodingOffset(), (unsigned)E::instrumentKeyEncodingLength(), (unsigned long long)E::instrumentKeyNullValue());
    std::printf("\"SecurityID\": [%u, %u, %u, %u], ", (unsigned)E::securityIDId(), (unsigned)E::securityIDEncodingOffset(), (unsigned)E::securityIDEncodingLength(), (unsigned)E::securityIDNullValue());
#else
    std::printf("\"SecurityID\": [%u, %u, %u], ", (unsigned)E::securityIDId(), (unsigned)E::securityIDEncodingOffset(), (unsigned)E::securityIDEncodingLength());
#endif
    std::printf("\"EntryType\": [%u, %u, %u], ", (unsigned)E::entryTypeId(), (unsigned)E::entryTypeEncodingOffset(), (unsigned)E::entryTypeEncodingLength());
    std::printf("\"SecurityTradingStatus\": [%u, %u, %u]}, ", (unsigned)E::securityTradingStatusId(), (unsigned)E::securityTradingStatusEncodingOffset(), (unsigned)E::securityTradingStatusEncodingLength());
#if WIRE_VERSION
    std::printf("\"keySinceVersion\": %u, ", (unsigned)E::instrumentKeySinceVersion());
#endif
    std::printf("\"EntryType\": {\"Quote\": %u, \"Trade\": %u, \"TradingStatus\": %u}, ",
                (unsigned)EntryType::Quote, (unsigned)EntryType::Trade, (unsigned)EntryType::TradingStatus);
    std::printf("\"SecurityTradingStatus\": {\"TradingHalt\": %u, \"ReadyToTrade\": %u, \"NULL_VALUE\": %u}}\n",
                (unsigned)SecurityTradingStatus::TradingHalt, (unsigned)SecurityTradingStatus::ReadyToTrade,
                (unsigned)SecurityTradingStatus::NULL_VALUE);
    return 0;
}
"""


def _jar() -> str | None:
    env = os.environ.get("SBE_TOOL_JAR")
    if env:
        return env
    found = sorted(glob.glob(str(REPO / ".cache" / "sbe" / "sbe-all-*.jar")))
    return found[-1] if found else None


def _run(args: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=300, check=False, **kw)


@pytest.fixture(scope="module", params=(0, 1))
def generated(request, tmp_path_factory) -> tuple[int, Path]:
    jar = _jar()
    if jar is None or not Path(jar).is_file():
        pytest.skip("sbe-tool jar not found (scripts/fetch_sbe_tool.sh or SBE_TOOL_JAR)")
    if shutil.which("java") is None or shutil.which("g++") is None:
        pytest.skip("java and g++ are needed for the sbe-tool check")
    out = tmp_path_factory.mktemp("sbe") / "cpp"
    run = _run(
        [
            "java",
            "-Dsbe.target.language=cpp",
            f"-Dsbe.output.dir={out}",
            "-Dsbe.validation.stop.on.error=true",
            "-Dsbe.validation.warnings.fatal=true",
            "-jar",
            jar,
            str(sbe.SCHEMA_V1_PATH if request.param else sbe.SCHEMA_PATH),
        ]
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert (out / "holoscan_finance_sbe" / "MarketDataIncrementalRefresh.h").is_file()
    return request.param, out


def _compile(generated, name: str, source: str) -> Path:
    version, out = generated
    src, exe = out / (name + ".cpp"), out / name
    src.write_text(source)
    build = _run(
        ["g++", "-std=c++17", f"-DWIRE_VERSION={version}", f"-I{out}", str(src), "-o", str(exe)]
    )
    assert build.returncode == 0, build.stderr
    return exe


def test_sbe_tool_validates_the_schema_and_agrees_on_the_layout(generated):
    version, _ = generated
    probe = _compile(generated, "probe", PROBE)
    tool = json.loads(_run([str(probe)]).stdout)
    s = sbe.SCHEMA_V1 if version else sbe.SCHEMA
    assert s.version == version
    assert (tool["schemaId"], tool["version"], tool["templateId"]) == (
        s.schema_id,
        s.version,
        s.template_id,
    )
    assert tool["rootBlockLength"] == s.root.size == sbe.ROOT_BLOCK_LENGTH
    assert tool["headerLength"] == s.header.size == sbe.HEADER.size
    assert tool["groupSizeLength"] == s.group_size.size == sbe.GROUP_SIZE.size
    assert tool["entryBlockLength"] == s.entries.size == sbe.entry_block_length(version)
    if version:
        assert tool["keySinceVersion"] == 1
        assert tool["entries"]["SecurityID"] == [48, 44, 2, 0xFFFF]
        assert tool["entries"]["InstrumentKey"] == [5003, 48, 8, 2**64 - 1]
    assert tool["groupId"] == s.group_id
    seq = s.root["SeqNum"]
    assert tool["seqNum"] == [seq.id, seq.offset, seq.size]
    assert tool["priceExponent"] == s.price_exponent and tool["priceNull"] == sbe.PRICE_NULL
    assert tool["priceLength"] == 8  # the constant exponent takes no space
    for field in s.entries.fields:
        got = tool["entries"][field.name]
        assert got[:3] == [field.id, field.offset, field.size], field.name
        if len(got) == 4:
            assert got[3] == field.null, field.name
    assert tool["EntryType"] == {
        k.split(".")[1]: v for k, v in s.constants.items() if k.startswith("EntryType.")
    }
    assert tool["SecurityTradingStatus"] == {
        "TradingHalt": sbe.TRADING_HALT,
        "ReadyToTrade": sbe.READY_TO_TRADE,
        "NULL_VALUE": sbe.STATUS_NULL,
    }


@pytest.fixture(scope="module")
def decoder(generated):
    program = r"""
#include <array>
#include <cstdio>
#include <numeric>
#include <vector>
#include "holoscan_finance_sbe/MarketDataIncrementalRefresh.h"
using namespace holoscan_finance::sbe;
int main(int argc, char**) {
    static char buf[65536];
    const size_t size = std::fread(buf, 1, sizeof buf, stdin);
    MessageHeader hdr(buf, 0, size, 0);
    MarketDataIncrementalRefresh m(buf, hdr.encodedLength(), size, hdr.blockLength(), hdr.version());
    if (hdr.templateId() != MarketDataIncrementalRefresh::sbeTemplateId() ||
        hdr.schemaId() != MarketDataIncrementalRefresh::sbeSchemaId()) return 2;
    auto &e = m.noMDEntries();
    if (argc > 1) {
        // The application owns the universe check. Validate the whole packet before writing.
        std::array<unsigned, 1000> books{};
        std::vector<unsigned> ids;
        unsigned invalid = 0;
        while (e.hasNext()) {
            const auto id = e.next().securityID();
            invalid += id >= books.size();
            ids.push_back(id);
        }
        if (invalid == 0) {
            for (auto id : ids) ++books[id];
        }
        std::printf("%u %u %u", invalid, std::accumulate(books.begin(), books.end(), 0u), books.back());
        return 0;
    }
    std::printf("%llu", (unsigned long long)m.seqNum());
    while (e.hasNext()) {
        e.next();
        std::printf(" %llu %lld %lld %lld %u %u %u %u %u %u", (unsigned long long)e.transactTime(),
                    (long long)e.bidPx().mantissa(), (long long)e.offerPx().mantissa(),
                    (long long)e.lastPx().mantissa(), e.bidSize(), e.offerSize(), e.lastQty(),
                    (unsigned)e.securityID(), (unsigned)e.entryType(), (unsigned)e.securityTradingStatus());
#if WIRE_VERSION
        std::printf(" %llu", (unsigned long long)e.instrumentKey());
#endif
    }
    std::printf(" %zu\n", (size_t)m.encodedLength());
    return 0;
}
"""
    return _compile(generated, "decode", program)


def _decode(decoder, packet, *args):
    run = subprocess.run(
        [decoder, *args], input=packet, capture_output=True, timeout=30, check=True
    )
    return [int(v) for v in run.stdout.split()]


def test_generated_codec_decodes_the_golden_bytes(generated, decoder):
    """Both codecs consume the common fields and advance by the full acting block length."""
    from library.test_sbe_codec import GOLDEN
    from library.test_sbe_v1 import EXTENDED, GOLDEN_V1

    version, _ = generated
    assert sbe.GROUP_SIZE.unpack_from(EXTENDED, 20) == (64, 2)
    for acting_version, packet in enumerate((GOLDEN, GOLDEN_V1, EXTENDED)):
        assert sbe.HEADER.unpack_from(packet)[3] == acting_version
        seq, entries = sbe.parse_packet(packet, wire_version=min(version, acting_version))
        expected = [seq]
        for e in entries:
            expected.extend(int(e[f.name]) for f in sbe.SCHEMA.entries.fields)
            if version:
                expected.append(int(e["InstrumentKey"]) if acting_version else 2**64 - 1)
        expected.append(len(packet) - sbe.HEADER.size)
        assert _decode(decoder, packet) == expected
    assert sys.byteorder == "little"  # the probe prints the buffer's native reading


@pytest.mark.parametrize("generated", [0], indirect=True, scope="module")
def test_generated_v0_universe_guard(decoder, tmp_path):
    """Generated accessors return 65535. The v0 consumer must reject it before book writes."""
    from library.test_sbe_v1 import sparse_payloads

    payloads = sparse_payloads(tmp_path)
    assert payloads
    for packet in payloads:
        _, entries = sbe.parse_packet(packet)
        assert len(entries) and (entries["SecurityID"] == 0xFFFF).all()
        assert _decode(decoder, packet, "guard") == [len(entries), 0, 0]
    # The last valid book accepts dual tags. A single bad final ID prevents all writes.
    dual = bytearray(payloads[0])
    _, entries = sbe.parse_packet(dual)
    assert len(entries) > 1
    entries["SecurityID"] = 999
    assert _decode(decoder, dual, "guard") == [0, len(entries), len(entries)]
    entries["SecurityID"][-1] = 0xFFFF
    assert _decode(decoder, dual, "guard") == [1, 0, 0]
