# SBE v1 instrument keys

The default [v0 schema](../python/holoscan_finance/marketdata/sbe_schema.xml)
uses a dense 16-bit directory index. The optional
[v1 schema](../python/holoscan_finance/marketdata/sbe_schema_v1.xml) adds a
64-bit key so the Python host decoder can route a large, sparse set of
instruments to stable 32-bit book indices. Generation and host decoding
require only NumPy. The GPU and Numba codecs, the replay sender and the
example applications remain v0 consumers.

## Generate a capture

Run from the repository root with the package installed or on `PYTHONPATH`.

```bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD/python"
python3 -m holoscan_finance.tools.synth --out data/options \
    --wire-version 1 --options-roots 1 --reload-strikes 20 --packets 100
```

Each of 1 to 1,500 roots starts with 1,000 contracts. The generator uses ten
weekly expiries starting January 15, 2027, strikes 50 through 99, calls and
puts. `--reload-strikes N` appends N contracts at strike 100, up to 20 per
root, after half the data packets (rounded down). Three observations out
of four sweep the directory and one revisits a frequently updated book.
Allow enough packets to cover the additions. For 1,500 roots and 30,000
additions, use `--packets 100000` to visit all 1,530,000 books.

With options, `--symbols N` prepends N equities (default zero). Without
options the default is 500 equities. V1 equity keys are the little-endian
values of four ASCII letters padded with spaces to eight bytes.
`--wire-version 0` and the default keep the original generator and files.

## Wire layout and routing

One little-endian message contains the 8-byte header (template 1, schema
18502), a 12-byte root holding the first sequence number, and 4 bytes of
group dimensions followed by the entries. Both profiles keep `TransactTime`
at entry offset 0 and `SecurityID` at offset 44 (FIX tag 48). The v1 entry
marks `SecurityID` optional with null `0xFFFF` and appends optional
`InstrumentKey` (tag 5003, `sinceVersion=1`) at offset 48. Its null value is
`UINT64_MAX`. Zero is a valid key.

| Profile | Entry bytes | Payload budget | Entries | UDP payload bytes |
| --- | ---: | ---: | ---: | ---: |
| v0 | 48 | 1,472 | 30 | 1,464 |
| v1 | 56 | 1,472 | 25 | 1,424 |
| v1 with `--max-payload 2048` | 56 | 2,048 | 30 | 1,704 |

`sbe_codec.entry_block_length(wire_version)` gives the writer stride.
`max_entries_per_datagram(wire_version, max_payload=1472)` includes the
24-byte prefix and caps replay at 30 observations. Use the larger budget
only with negotiated jumbo frames or equivalent RDMA slots. A large receive
buffer alone leaves the path MTU unchanged.

The directory selects the reader. Both readers advance by the root and
group `blockLength` values on the wire. For example, a future 64-byte
entry leaves eight bytes after the v1 key for the v1 reader to skip.
Decoders require aligned entries and exact packet length. A v1 directory
requires acting version at least 1 and entry stride at least 56.

- V0 reads only `SecurityID`. The generated sparse capture sets it to
  `0xFFFF` throughout, including the closing marker. The v0 replay universe
  has at most 10,000 books, so the ID fails the range check.
- V1 looks up a non-null key even if the entry also carries a dense ID.
  An unknown key rejects the packet. Only a null key permits fallback to a
  valid dense ID. Two nulls reject the packet. For dual-tagged traffic,
  senders should ensure both tags identify the same instrument.
- Never pass a sparse universe size to a raw v0 decoder. With more than
  65,535 books the null ID would pass its range check. The new tape format
  prevents older tools from opening that directory.

## Keys and directory epochs

The fixture packs the following fields losslessly. The three letters use
only 15 active bits of the root field.

| Bits | Value |
| --- | --- |
| 63–44 | Three-letter root, radix 27, A = 1 through Z = 26 |
| 43–28 | Expiry in days since January 1, 2000 |
| 27 | Call = 0, put = 1 |
| 26–0 | Strike in millidollars |

A six-character OSI root with the other fields would need about 74 bits.
Use an exchange-assigned numeric uint64 ID or a versioned injective session
symbol table in production. Truncation can give different contracts the
same key. Preserve all 64 bits when parsing JSON integers.

The tape format and SBE version are separate. V0 retains `equity-replay-v1`.
V1 uses `equity-replay-v2` with `wire_version: 1`. In `tape/manifest.json`,
`initial_keys` followed by `added_keys` corresponds one-to-one with
`symbols`. Each array position in the combined list is a book index.
The first sequence that can use an added index is `reload_sequence`.
Without additions it is null. Sequence advances per entry, including
entries lost to a dropped packet. The decoder checks the boundary even
when a packet spans it. Existing indices stay fixed.

The following example decodes the first packet of the capture above.

```python
from holoscan_finance.equity import mapping
from holoscan_finance.equity.host_decoder import HostSbeDecoder
from holoscan_finance.equity.manifest import validate_manifest
from holoscan_finance.equity.tape import open_tape
from holoscan_finance.marketdata.framing import PcapFrames, strip_udp_datagram
from holoscan_finance.marketdata.sbe_codec import packet_count
from holoscan_finance.payloads import PacketBatch

manifest, tape = open_tape("data/options/tape", allow_v1=True)
feed = validate_manifest(dict(
    manifest, generation=1, sender_port=40000,
    wire_protocol=mapping.PROTOCOL, market_timezone=mapping.TIMEZONE,
))
frames = PcapFrames.read("data/options/day.pcap", limit=1)
data, peer = strip_udp_datagram(frames.frame(0))
n = packet_count(data)
batch = PacketBatch(((data, int(frames.ts_ns[0]), n, peer),), n)
(decoded,), counts = HostSbeDecoder().decode(batch, feed)
assert counts.messages == n == 25
assert (decoded.events["symbol_id"] == tape["symbol_id"][:n]).all()
```

## Verify the profile

```bash
bash scripts/fetch_sbe_tool.sh
python3 -m pytest -q tests/python/library/test_sbe_tool.py \
    tests/python/library/test_sbe_v1*.py tests/python/gpu/test_sbe_v1_reject.py
```

The optional reference check needs Java, g++ and the pinned `sbe-all`
1.41.0 jar. It generates both C++ codecs and checks golden bytes and
multi-entry stride. The generated v0 accessor returns the numeric ID.
The probe applies the consumer's universe check before writing any book.
Python tests cover truncation, alignment and 240,000 deterministic mutations
against an independent scalar reader. Install the benchmark dependencies
for Numba and run with CuPy and a CUDA device for the GPU rejection check.
Check the pytest summary for skipped dependencies.
