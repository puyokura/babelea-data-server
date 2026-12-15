# babelea-minidora-remote

Run frozen `summerAIO/minidora` locally while hosting shared static knowledge on a standalone L2 server (`serve` / `--remote`). Official fork of [`Babelea/Babelea-Minidora`](https://github.com/Babelea/Babelea-Minidora) (`v0.8.1`, MIT, zero external crate dependencies; see [FORK.md](FORK.md) and [NOTICE](NOTICE)) adding a zero-dependency L2 Knowledge Server / L1 Representative Receiver (`BDAT` binary TCP + `.bshard`) and pure-Rust support for updated [`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora) (`b2ff79a`, 3.42M & 8.17M FP16/F32) and [`summerAIO/Minidora-Audio`](https://huggingface.co/summerAIO/Minidora-Audio) (`9b5b140`, 24 kHz Japanese TTS).

## Upstream Lineage

- **Base Engine (`v0.8.1`, verbatim upstream core)**: [`Babelea/Babelea-Minidora`](https://github.com/Babelea/Babelea-Minidora) — Native FP16 (`F16C + AVX2 + FMA`) dual-architecture runtime (`PNRLM4ForByteRGB` 3.42M with `8x32x32` Virtual GLA KV bank + L3-resident `7.55 MiB` F16C weights & `MiniDoraGLACommModel` 8.17M), `.bvocab` Cholesky Ridge vocabulary layer (`src/vocab_layer.rs`), codebase AST call-graph distiller (`src/code_ast.rs`), persistent `.bswarm` stigmergy (`src/stigmergy.rs`), and zero-training reasoning layer (`src/reasoning.rs`).
- **Deterministic Repack & Neveremem Specs**: Aligned with [`Babelea/Babelea`](https://github.com/Babelea/Babelea) (`SPEC §8` closed-class identifier extraction in `src/repack.rs`) and [`deshihito/neveremem`](https://github.com/deshihito/neveremem) (100-token structural memory engine in `src/neveremem.rs`).
- **Fork Extensions (Zero External Crates, Zero `unsafe`)**:
  - **L2 Knowledge Server (`serve`, `build-shard`)**: Immutable `.bshard` shards (CRC32C header, FNV-1a64 BM25 + trigger index, RGB-3 arena), `BDAT` TCP framing with LZSS compression, and zero-downtime manifest hot-swap (`src/net_proto.rs`, `src/dataset_server.rs`).
  - **L1 Representative Receiver (`--remote`)**: Single-TCP connection per process, wait-free `L1CacheSnapshot` (2048-bit Bloom + open-addressing triggers + CLOCK eviction), 4-layer 100-token merge, tiled `AGENT_TILE = 256` Swarm scaling (65,536+ agents), deterministic single-shot `REPACK` on `--external-error`, on-the-fly `engram` trigger injection, and fail-closed `U4` abstention (`src/l1_cache.rs`, `src/receiver.rs`, `src/repack.rs`).
  - **Updated `minidora` & `Minidora-Audio` (`speak`, `inspect`, `--top-p`, `--rep-penalty`)**: Integer SafeTensors dtypes (`I8`/`I16`/`I32`/`I64`/`U8`..`U64`), Top-P + repetition penalty + `<|end|>` stop sampling, and full pure-Rust `MinidoraForJapaneseSpeech` offline 24 kHz Japanese TTS (`kana_labels` frontend, frozen PNRLM4 phone scoring + rank-53 `delta_b @ delta_a`, CSR sparse threshold gates, banded Cholesky MLPG, warped minimum-phase mel-cepstrum vocoder, 16-bit PCM WAV writer with CC BY 3.0 `LIST/INFO/ICMT` credit chunk in `src/audio.rs`).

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

# Latest summerAIO/minidora (text backbone)
curl -L -o model/model.safetensors \
  https://huggingface.co/summerAIO/minidora/resolve/main/model.safetensors

# Optional: summerAIO/Minidora-Audio (text + 24 kHz Japanese TTS)
curl -L -o model/audio/model.safetensors \
  https://huggingface.co/summerAIO/Minidora-Audio/resolve/main/model.safetensors
curl -L -o model/audio/config.json \
  https://huggingface.co/summerAIO/Minidora-Audio/resolve/main/config.json

./target/release/babelea-minidora inspect --weights model/model.safetensors
./target/release/babelea-minidora inspect --weights model/audio/model.safetensors
```

### 3. L2 Knowledge Server & L1 Receiver

```bash
./target/release/babelea-minidora build-shard \
  --corpus examples/sample_qa_bench.jsonl --domain-id 1 --epoch 1 --out qa_v1.bshard

cat > manifest.json << 'EOF'
{"manifest_epoch":1,"shards":[{"domain_id":1,"name":"qa","file":"qa_v1.bshard","fnv1a64":""}]}
EOF

./target/release/babelea-minidora serve \
  --bind 127.0.0.1:9470 --manifest manifest.json --reload-poll-ms 1000 --workers 4

./target/release/babelea-minidora ask \
  --weights model/model.safetensors --remote 127.0.0.1:9470 --domains 1 \
  --memory examples/sample_memory --query "傘はどこにありますか？" --agents 17

./target/release/babelea-minidora pipe \
  --weights model/model.safetensors --remote 127.0.0.1:9470 --domains 1 \
  --agents 17 < examples/sample_qa_bench.jsonl
```

### 4. Offline Japanese Speech Synthesis (`Minidora-Audio`)

```bash
./target/release/babelea-minidora speak \
  --weights model/audio/model.safetensors \
  --text "こんにちは、みにどらです。" \
  --out minidora.wav --speed 1.0 --pitch 0.0
```

### 5. Upstream `v0.8.0` Vocabulary & Persistent Specialist Swarm

```bash
./target/release/babelea-minidora vocab-init --memory examples/sample_memory \
  --weights model/model.safetensors --vocab-add "AegisDB=対象の|決済プライマリストレージ" --out domain.bvocab
./target/release/babelea-minidora vocab-ask --vocab domain.bvocab \
  --memory examples/sample_memory --weights model/model.safetensors --query "傘はどこにありますか？"

./target/release/babelea-minidora ingest --memory code_mem --code src
./target/release/babelea-minidora swarm-init --memory code_mem --weights model/model.safetensors --out code.bswarm --agents 10
./target/release/babelea-minidora swarm-ask --swarm code.bswarm --weights model/model.safetensors --query "kana_labels" --waves 5
```

## CLI Subcommands

| Subcommand | Role |
| :--- | :--- |
| `build-shard` / `serve` | Compile `.bshard` shards and run the L2 `BDAT` TCP server with hot-swap |
| `ask` / `answer` / `pipe` | Grounded QA (`hybrid`, `exoskeleton`, `engram`, `raw`) over local memory and/or `--remote` L2 |
| `speak` | Offline 24 kHz Japanese TTS WAV synthesis with `summerAIO/Minidora-Audio` |
| `vocab-init` / `vocab-ask` | Zero-gradient FP16 `.bvocab` Cholesky Ridge vocabulary layer (`v0.8.0`) |
| `ingest` / `swarm-init` / `swarm-ask` | Write-time memory/codebase AST ingest & persistent `.bswarm` stigmergy (`v0.8.0`) |
| `inject` / `index` / `decay` | Manage local Neveremem 100-token structural memory repositories |
| `tune` / `bench` / `generate` / `inspect` | Optimize tuning profiles, measure Swarm throughput, sample (`--top-p`, `--rep-penalty`), inspect weights |

Pass `--dummy-weights` to `ask` / `answer` / `pipe` / `generate` for offline smoke checks without model files.

## Measured Results (Windows 11, `--release`, Frozen Checkpoints)

- **Tests**: `cargo test --release --all-targets` — 95 passed (93 lib + 2 main), 0 failed, 0 compiler warnings.
- **Updated `summerAIO/minidora` (`b2ff79a`, 3.42M F32)**:
  - `examples/sample_qa_bench.jsonl` (6 cases): F1 `1.0000`
  - `examples/hard_qa_bench.jsonl` (40 cases): F1 `0.9983`
  - `examples/hard_qa_bench_v2.jsonl` (32 cases): F1 `1.0000`
  - L2 `serve` + `--external-error` deterministic `REPACK` recovery (`SQLSTATE 40001`): grounded answer in `218.5 ms`; manifest hot-swap `epoch 1 -> 2` in `170.8 ms`; `engram --max-pixels 24` zero replacement characters (`U+FFFD`).
- **Updated `summerAIO/Minidora-Audio` (`9b5b140`, `MinidoraForJapaneseSpeech`)**:
  - `inspect`: detected 62 tensors (`3,420,160` text + `237,058` speech, `F32`/`I8`/`I16`/`I32`, `24000 Hz`).
  - `speak` (`"こんにちは、みにどらです。"`): synthesized `2.01 s` (`48,240` samples, 24 kHz 16-bit mono WAV, `peak=30146`, `rms=0.1713`, `LIST/INFO/ICMT` Mei CC BY 3.0 credit) in `82.4 ms`.

## License

MIT License — see [LICENSE](LICENSE). Forked from [`Babelea/Babelea-Minidora`](https://github.com/Babelea/Babelea-Minidora) (Copyright (c) 2026 deshihito). When synthesizing audio with [`summerAIO/Minidora-Audio`](https://huggingface.co/summerAIO/Minidora-Audio), preserve the embedded HTS Voice "Mei" (CC BY 3.0) attribution chunk written into output WAV files.
