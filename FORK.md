# Fork Notes

- **Upstream Base**: [`Babelea/Babelea-Minidora`](https://github.com/Babelea/Babelea-Minidora) (`v0.8.1`, commit `21e51b3`, MIT License; see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
- **Upstream Remote**: `git remote add upstream https://github.com/Babelea/Babelea-Minidora.git`
- **Related Upstream Specifications Followed**:
  - [`Babelea/Babelea`](https://github.com/Babelea/Babelea) (`SPEC §8` closed-class deterministic `REPACK` identifier extraction in `src/repack.rs`).
  - [`deshihito/neveremem`](https://github.com/deshihito/neveremem) (100-token structural memory engine in `src/neveremem.rs`).

## Purpose of This Fork

Keep the frozen `Minidora` model running locally on the client while allowing shared static knowledge to be hosted on a standalone L2 server (`serve` / `--remote`), and add native pure-Rust support for updated `summerAIO/minidora` (`b2ff79a`) and `summerAIO/Minidora-Audio` (`9b5b140`, 24 kHz Japanese TTS) while preserving upstream core modules untouched wherever possible.

## Upstream Verbatim Modules (Unmodified)

- `Cargo.toml`, `docs/SPEC.md`
- `src/reasoning.rs`, `src/code_ast.rs`, `src/stigmergy.rs`, `src/vocab_layer.rs`, `src/neveremem.rs`
- `examples/hard_qa_bench.jsonl`, `examples/hard_qa_bench_v2.jsonl`, `examples/code_qa_bench.jsonl`, `examples/tuned_profile.json`

## Fork Additions and Integration Hooks

- **New Modules (Zero External Crates, Zero `unsafe`)**:
  - `src/net_proto.rs`: `BBL2` binary TCP framing, CRC32C, FNV-1a64, SHA-256 shared-secret auth (`AuthReq`/`AuthResp`), live ingest (`IngestReq`/`IngestResp`), RGB-3 LZSS codec, RPC messages.
  - `src/dataset_server.rs`: Immutable `.bshard` compiler/loader, BM25 + vocabulary trigger search, multi-worker TCP server with optional `--auth-token` / `--writable` / `--live-dir` live overlay, zero-downtime manifest hot-swap.
  - `src/l1_cache.rs`: Wait-free `L1CacheSnapshot`, 2048-bit Bloom filter + open-addressing trigger table, CLOCK eviction, 4-layer 100-token budget merge.
  - `src/receiver.rs`: Single-TCP `RepresentativeReceiver` with auth handshake, `ingest_remote`, `stats`, circuit breaker, stale-epoch invalidation.
  - `src/repack.rs`: Deterministic `OnError` / `StageBoundary` detector aligned with `Babelea/Babelea` `SPEC §8`.
  - `src/audio.rs`: Pure-Rust `MinidoraForJapaneseSpeech` 24 kHz Japanese TTS (`kana_labels`, frozen PNRLM4 phone scoring + rank-53 update, CSR threshold gates, banded Cholesky MLPG, warped minimum-phase mel-cepstrum vocoder, 16-bit PCM WAV writer with CC BY 3.0 `LIST/INFO/ICMT` credit chunk).
- **Minimal Integration Hooks in Upstream Files**:
  - `src/safetensors.rs`: Integer dtype support (`I8`/`I16`/`I32`/`I64`/`U8`–`U64`) for `Minidora-Audio` speech buffers.
  - `src/pnrlm4.rs`: Top-P, repetition penalty, and `<|end|>` stop-marker sampling (`summerAIO/minidora` `b2ff79a`).
  - `src/engram.rs`, `src/swarm.rs`, `src/exoskeleton.rs`, `src/babelea.rs`: L1 receiver hooks, tiled `AGENT_TILE = 256` Swarm scaling, `--external-error` single-shot `REPACK` recovery, and UTF-8 cutoff safety.
  - `src/lib.rs`, `src/main.rs`: Module exports, `build-shard` / `serve` / `remote-ingest` / `repl` / `speak` subcommands, `--remote` / `--auth-token` / `--writable` / `--live-dir` / `--top-p` / `--rep-penalty` flags (including `vocab-ask --remote` and `swarm-ask --remote`), and integration tests.
