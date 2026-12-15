# babelea-minidora-remote

Run frozen `summerAIO/minidora` locally while hosting shared static knowledge on a standalone L2 server (`serve` / `--remote`). Official fork of [`Babelea/Babelea-Minidora`](https://github.com/Babelea/Babelea-Minidora) (`v0.8.1`, MIT, zero external crate dependencies; see [FORK.md](FORK.md) and [NOTICE](NOTICE)) adding a zero-dependency L2 Knowledge Server / L1 Representative Receiver (`BBL2` binary TCP + `.bshard`), shared-secret auth, live remote ingestion, persistent local-model `repl`, and pure-Rust support for updated [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora) (`b2ff79a`, 3.42M & 8.17M FP16/F32) and [`summerAIO/Minidora-Audio`](https://huggingface.co/summerAIO/Minidora-Audio) (`9b5b140`, 24 kHz Japanese TTS).

## Upstream Lineage

- **Base Engine (`v0.8.1`, verbatim upstream core)**: [`Babelea/Babelea-Minidora`](https://github.com/Babelea/Babelea-Minidora) — Native FP16 (`F16C + AVX2 + FMA`) dual-architecture runtime (`PNRLM4ForByteRGB` 3.42M with `8x32x32` Virtual GLA KV bank + L3-resident `7.55 MiB` F16C weights & `MiniDoraGLACommModel` 8.17M), `.bvocab` Cholesky Ridge vocabulary layer (`src/vocab_layer.rs`), codebase AST call-graph distiller (`src/code_ast.rs`), persistent `.bswarm` stigmergy (`src/stigmergy.rs`), and zero-training reasoning layer (`src/reasoning.rs`).
- **Deterministic Repack & Neveremem Specs**: Aligned with [`Babelea/Babelea`](https://github.com/Babelea/Babelea) (`SPEC §8` closed-class identifier extraction in `src/repack.rs`) and [`deshihito/neveremem`](https://github.com/deshihito/neveremem) (100-token structural memory engine in `src/neveremem.rs`).
- **Fork Extensions (Zero External Crates, Zero `unsafe`)**:
  - **Standalone L2 Knowledge Server (`serve`, `build-shard`, `remote-ingest`)**: Runs without model weights. Serves immutable `.bshard` shards + opt-in live overlay (`--writable --live-dir`), zero-downtime manifest hot-swap, LZSS-compressed `BBL2` TCP framing, and optional SHA-256 shared-secret authentication (`--auth-token` / `BABELEA_AUTH_TOKEN`; pair with TLS/Tailscale/SSH tunnel on untrusted networks).
  - **Local L1 Representative Receiver & Persistent REPL (`--remote`, `repl`)**: Single TCP connection per client process with wait-free `L1CacheSnapshot` (2048-bit Bloom + open-addressing triggers + CLOCK eviction), 4-layer 100-token merge, tiled `AGENT_TILE = 256` Swarm scaling (65,536+ agents), deterministic single-shot `REPACK`, on-the-fly `engram` trigger injection, persistent `repl` (`/stats`, `/domains`, `/teach`, `/speak`, `/quit`), `--remote` integration for `vocab-ask` and `swarm-ask`, and fail-closed `U4` abstention.
  - **Updated `minidora` & `Minidora-Audio` (`speak`, `inspect`, `--top-p`, `--rep-penalty`)**: Integer SafeTensors dtypes (`I8`/`I16`/`I32`/`I64`/`U8`–`U64`), Top-P + repetition penalty + `<|end|>` stop sampling, and full pure-Rust `MinidoraForJapaneseSpeech` offline 24 kHz Japanese TTS (`src/audio.rs`, 16-bit PCM WAV with CC BY 3.0 `LIST/INFO/ICMT` Mei credit chunk).

See [docs/SPEC.md](docs/SPEC.md) for the upstream mathematical specification.

## Quick Start

### 1. Build and Test

```bash
cargo test --release --all-targets
cargo build --release
```

### 2. Download Models (MIT / CC BY 3.0)

```bash
mkdir -p model model/audio
curl -L -o model/model.safetensors https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors
curl -L -o model/audio/model.safetensors https://huggingface.co/summerAIO/Minidora-Audio/resolve/main/model.safetensors
curl -L -o model/audio/config.json https://huggingface.co/summerAIO/Minidora-Audio/resolve/main/config.json

./target/release/babelea-minidora inspect --weights model/model.safetensors
./target/release/babelea-minidora inspect --weights model/audio/model.safetensors
```

### 3. Run Standalone L2 Knowledge Server (No Model Weights Required)

```bash
./target/release/babelea-minidora build-shard \
  --corpus examples/sample_qa_bench.jsonl --domain-id 1 --epoch 1 --out qa_v1.bshard

cat > manifest.json << 'EOF'
{"manifest_epoch":1,"shards":[{"domain_id":1,"name":"qa","file":"qa_v1.bshard","fnv1a64":""}]}
EOF

export BABELEA_AUTH_TOKEN="change-me"
./target/release/babelea-minidora serve \
  --bind 127.0.0.1:9470 --manifest manifest.json \
  --writable --live-dir ./live_store --reload-poll-ms 1000 --workers 4
```

### 4. Query, Teach, and Chat from Local Minidora

```bash
# Single query or batch JSONL pipe
./target/release/babelea-minidora ask \
  --weights model/model.safetensors --remote 127.0.0.1:9470 --domains 1 \
  --memory examples/sample_memory --query "傘はどこにありますか？" --agents 17

# Push new knowledge live into the running --writable L2 server
./target/release/babelea-minidora remote-ingest \
  --remote 127.0.0.1:9470 --domain-id 1 --text "新APIサーバーは福岡リージョンで稼働している。"

# Persistent local-model REPL with warm shared L1 cache (/stats, /domains, /teach, /speak, /quit)
./target/release/babelea-minidora repl \
  --weights model/audio/model.safetensors --remote 127.0.0.1:9470 --domains 1 --agents 17

# Combine local .bvocab / .bswarm pods with remote L2 knowledge
./target/release/babelea-minidora vocab-ask --vocab domain.bvocab \
  --weights model/model.safetensors --remote 127.0.0.1:9470 --domains 1 --query "新APIサーバーはどこで動いていますか？"
./target/release/babelea-minidora swarm-ask --swarm code.bswarm \
  --weights model/model.safetensors --remote 127.0.0.1:9470 --domains 1 --query "緊急連絡先はどこですか？"
```

### 5. Offline Japanese Speech Synthesis (`Minidora-Audio`)

```bash
./target/release/babelea-minidora speak \
  --weights model/audio/model.safetensors \
  --text "こんにちは、みにどらです。" --out minidora.wav --speed 1.0 --pitch 0.0
```

## CLI Subcommands

| Subcommand | Role |
| :--- | :--- |
| `build-shard` / `serve` / `remote-ingest` | Compile `.bshard`, run L2 server (`--writable`, `--live-dir`, `--auth-token`), push live facts |
| `repl` (`chat`) | Persistent local Minidora session with warm shared L1 cache (`/stats`, `/domains`, `/teach`, `/speak`) |
| `ask` / `answer` / `pipe` | Grounded QA (`hybrid`, `exoskeleton`, `engram`, `raw`) over local memory and/or `--remote` L2 |
| `speak` | Offline 24 kHz Japanese TTS WAV synthesis with `summerAIO/Minidora-Audio` |
| `vocab-init` / `vocab-ask` | Zero-gradient FP16 `.bvocab` Cholesky Ridge vocabulary layer (supports `--remote`) |
| `ingest` / `swarm-init` / `swarm-ask` | Write-time memory/codebase AST ingest & persistent `.bswarm` stigmergy (supports `--remote`) |
| `inject` / `index` / `decay` | Manage local Neveremem 100-token structural memory repositories |
| `tune` / `bench` / `generate` / `inspect` | Optimize tuning profiles, benchmark Swarm, sample (`--top-p`, `--rep-penalty`), inspect weights |

Pass `--dummy-weights` to `ask` / `answer` / `pipe` / `repl` / `generate` for offline smoke checks without model files.

## Measured Results (Windows 11, `--release`, Frozen Checkpoints)

- **Tests**: `cargo test --release --all-targets` — 105 passed (99 lib + 6 main), 0 failed, 0 compiler warnings, 0 clippy warnings across all fork-owned modules.
- **Updated `summerAIO/minidora` (`b2ff79a`, 3.42M `7.55 MiB` F16C runtime)**: `sample_qa_bench` F1 `1.0000`, `hard_qa_bench` (40 cases) F1 `0.9983`, `hard_qa_bench_v2` (32 cases) F1 `1.0000`.
- **Remote Server & Persistent REPL (`--auth-token`, `--writable --live-dir`)**: Unauthorized/wrong-token clients fail closed to `U4`; `remote-ingest` and REPL `/teach` preserve static shards, survive server restart, and answer immediately (`87.9 ms–168.8 ms`); `vocab-ask --remote` (`res=0.803`) and `swarm-ask --remote` (`res=0.911`, `102.5 ms`) grounded live.
- **`summerAIO/Minidora-Audio` (`9b5b140`, `MinidoraForJapaneseSpeech`)**: `inspect` detects 62 tensors (`3,420,160` text + `237,058` speech, `7.55 MiB` F16C); `speak` and REPL `/speak` synthesize `2.01 s` (`48,240` samples, 24 kHz 16-bit mono WAV, `LIST/INFO/ICMT` Mei CC BY 3.0 credit) in `82.4 ms–93.3 ms`.

## License

MIT License — see [LICENSE](LICENSE). Official fork of [`Babelea/Babelea-Minidora`](https://github.com/Babelea/Babelea-Minidora) (Copyright (c) 2026 deshihito). When synthesizing audio with [`summerAIO/Minidora-Audio`](https://huggingface.co/summerAIO/Minidora-Audio), preserve the embedded HTS Voice "Mei" (CC BY 3.0) attribution chunk written into output WAV files.
