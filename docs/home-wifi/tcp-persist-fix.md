# TCP persist crash

The 10 dBm AP configuration with RNG run 30002 reproducibly crashed in
`TcpSocketBase::PersistTimeout()`, through `TcpTxItem::GetPacketCopy()`.
`TcpTxBuffer::CopyFromSequence()` explicitly returns null when
`SizeFromSequence(SND.NXT)` is zero. The persist timer dereferenced that pointer
unconditionally. This state is possible when a finite source has no unsent byte
at SND.NXT while the peer's last advertised receive window is zero.

The repository's ns-3.48 patch now handles both cases:

- Data available: retain the existing one-byte persist probe and buffer handling.
- No byte available: send an empty ACK at SND.NXT−1, eliciting the peer's current
  ACK/window without inventing payload or changing transmit-buffer accounting.
  Keep the timer's existing bounded backoff, so a lost update cannot stall it.

The exact former crash configuration is tracked as
`scratch/home-wifi/config/tcp-persist-regression.json`.
After building, run:

```bash
python3 scripts/home-wifi/check_tcp_persist.py
```

The runner uses seed 30002, a fresh output directory, binary/library/patch hashes,
and the home dataset trace checker. It never appends the fixed observation to
the old sweep; that sweep's physical binary differs. Use a fresh output directory
for a complete sweep with the patched simulator.

## Validation

The patched `home-wifi` target builds. The exact former crash run (10 dBm,
RNG 30002, 30 simulated seconds) now exits 0 and passes `check_run`: 249 bins
for six clients, mean downlink delivery 18.90 Mbit/s and AP busy fraction 0.15.
This confirms normal data delivery as well as completion beyond the prior
crash. See `results/home-wifi/tcp-persist-fixed/passed.json` and
`provenance.json`. The three knob-sweep design/aggregation tests also pass.
The upstream zero-window suite was not run: this checkout has ns-3 tests
disabled. No claim is made that the complete 88-run sweep was rerun.
