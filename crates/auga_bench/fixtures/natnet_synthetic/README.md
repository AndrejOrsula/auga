# Synthetic NatNet fixtures

The NatNet 4.1 generator sets the SERVERINFO name to `SYNTHETIC`.
No live captures are included.
[`committed_fixtures_match_their_generators_exactly`](../../tests/capture.rs)
checks each container against `auga_bench::capture::synthetic`.

- `multicast_synthetic.aucap`: 12 FrameOfData packets at 120 Hz (`P = 8,333,333 ns`); after frame 7: runt at `8P + 1,000 ns`, size mismatch at `8P + 2,000 ns`, frame 8 at `9P`.
- `unicast_synthetic.aucap`: SERVERINFO, NAT_RESPONSE, MODELDEF and FrameOfData packets.
- `multicast_synthetic.subset.aucap` and `multicast_synthetic.manifest.txt`: first 3 frames; `natnet_capture verify` checks against the full container by SHA-256.
- `*.sha256`: `sha256sum -c` sidecars.

Little-endian `AUGACAP\0` v1 stores monotonic receive timestamps, source
addresses, lengths and raw packet bytes. Packets use `u16 id + u16 size`
framing; sections use `int32 count + int32 section_byte_size`.
