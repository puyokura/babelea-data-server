//! `babelea-minidora` CLI (`v0.8.1`) — Hybrid `Exoskeleton × Engram` Grounded Reader,
//! Write-Time Deterministic `ingest` Memory/Codebase Distiller, Persistent `.bswarm` Stigmergy,
//! & Arbitrary-$N$ Swarm Engine (`N = 1 .. ∞`) for 100% frozen `summerAIO/minidora`.

use babelea_minidora::audio::{MinidoraSpeechEngine, WspJaConfig};
use babelea_minidora::babelea::{
    answer_babelea_pack_with_boost, answer_babelea_pack_with_profile, json_escape,
    load_queries_sidecar, parse_babelea_jsonl_line,
};
use babelea_minidora::code_ast::ingest_codebase_to_repo;
use babelea_minidora::dataset_server::{
    build_shard_from_corpus, DatasetServer, LoadedShard, ServerConfig, ShardRegistryHandle,
};
use babelea_minidora::engram::{build_aligned_assistant_prompt_for_model, DEFAULT_COPY_BOOST};
use babelea_minidora::exoskeleton::{
    load_qa_bench_jsonl, tune_exoskeleton_profile, ExoskeletonOutput, MinidoraExoskeleton,
    MinidoraTuningProfile, SlotRole,
};
use babelea_minidora::l1_cache::{
    merge_four_layers_within_budget, CachedChunkMeta, L1CacheSnapshot,
};
use babelea_minidora::neveremem::{
    apply_deterministic_decay, build_repository_index, estimate_o200k_tokens,
    ingest_raw_text_to_repo, inject_within_budget, load_memory_repo, IngestOptions, MemoryEntry,
    DEFAULT_NEVEREMEM_BUDGET,
};
use babelea_minidora::pnrlm4::{Pnrlm4Block, Pnrlm4Model, WeightBuf, E, HD, MF, NH, NL, RK, V};
use babelea_minidora::receiver::{
    KnowledgeSource, ReceiverConfig, RemoteFallbackReason, RepresentativeReceiver,
};
use babelea_minidora::repack::{RepackConfig, RepackController};
use babelea_minidora::safetensors::SafeTensors;
use babelea_minidora::stigmergy::{PersistentSwarmPod, StigmergicOutput};
use babelea_minidora::swarm::{
    RlConsensusMixer, SwarmConfig, SwarmEngine, SwarmTopology, DEFAULT_TREE_FANOUT,
};
use babelea_minidora::vocab_layer::BabeleaVocabLayer;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecoderBackend {
    Hybrid,
    Exoskeleton,
    Engram,
    Raw,
}

fn print_usage() {
    eprintln!(
        "Usage:
  babelea-minidora ingest     --memory <repo_dir> (--code <src_dir> | --text <text> | --file <path> | --stdin) [--today YYYY-MM-DD] [--subject auto|self|counterpart|world] [--core] [--pin]
  babelea-minidora vocab-init --weights <model.safetensors> --out <vocab.bvocab> [--memory <repo_dir>] [--vocab-add <TERM=CTX|HINT>] [--ridge-lambda 0.05]
  babelea-minidora vocab-ask  --vocab <vocab.bvocab> --weights <model.safetensors> --query <text> [--memory <repo_dir>] [--decoder hybrid|engram] [--remote <addr>] [--domains 1,2] [--auth-token <TOKEN>]
  babelea-minidora swarm-init --memory <repo_dir> --weights <model.safetensors> --out <pod.bswarm> [--agents N]
  babelea-minidora swarm-ask  --swarm <pod.bswarm> --weights <model.safetensors> --query <text> [--waves 5] [--vocab <vocab.bvocab>] [--memory <repo_dir> --remember <text>] [--remote <addr>] [--domains 1,2] [--auth-token <TOKEN>]
  babelea-minidora repl       --weights <model.safetensors> [--remote <addr>] [--domains 1] [--memory <repo_dir>] [--vocab <pod.bvocab>] [--swarm <pod.bswarm>] [--auth-token <TOKEN>] [--agents 17] [--budget 100] [--decoder hybrid|exoskeleton|engram|raw] [--dummy-weights]
  babelea-minidora ask      --memory <repo_dir> --weights <model.safetensors> --query <text> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--decoder hybrid|exoskeleton|engram|raw] [--copy-boost F] [--profile tuning.json] [--mixer <rl.safetensors>] [--today YYYY-MM-DD] [--show-injected] [--remote <addr>] [--domains 1,2] [--l1-cache-mb 8] [--max-classification 1] [--no-compress] [--external-error <text>] [--dummy-weights]
  babelea-minidora inject   --memory <repo_dir> --query <text> [--budget 100] [--today YYYY-MM-DD]
  babelea-minidora index    --memory <repo_dir>
  babelea-minidora decay    --memory <repo_dir> --today <YYYY-MM-DD>
  babelea-minidora answer   --weights <model.safetensors> --query <text> --pack <text> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--decoder hybrid|exoskeleton|engram|raw] [--copy-boost F] [--profile tuning.json] [--mixer <rl.safetensors>] [--remote <addr>] [--dummy-weights]
  babelea-minidora pipe     --weights <model.safetensors> [--queries <queries.jsonl>] [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--decoder hybrid|exoskeleton|engram|raw] [--copy-boost F] [--profile tuning.json] [--mixer <rl.safetensors>] [--remote <addr>] [--dummy-weights]
  babelea-minidora tune     --weights <model.safetensors> --qa <bench.jsonl> [--out tuning.json] [--mixer <rl.safetensors>] [--agents N] [--rounds R] [--budget 100]
  babelea-minidora bench    [--agents 16,64,256] [--steps 32] [--weights <model.safetensors>] [--fanout F] [--rounds R] [--seed S]
  babelea-minidora generate --weights <model.safetensors> --prompt <text> [--agents N] [--fanout F] [--mode SPEC] [--max-pixels N] [--temp F] [--top-p F] [--rep-penalty F] [--noise F] [--mixer <rl.safetensors>] [--dummy-weights]
  babelea-minidora inspect  --weights <model.safetensors>
  babelea-minidora build-shard --corpus <path> --out <shard.bin> [--domain-id 1] [--epoch 1]
  babelea-minidora serve    (--manifest <manifest.json> | --shard <shard.bin> ...) [--bind 127.0.0.1:9470] [--workers 4] [--reload-poll-ms 1000] [--no-compress] [--writable] [--live-dir <DIR>] [--auth-token <TOKEN>]
  babelea-minidora remote-ingest --remote <addr> [--domain-id 1] (--text <text> | --file <path> | --stdin) [--classification 0] [--auth-token <TOKEN>] [--no-compress]
  babelea-minidora speak    --weights <Minidora-Audio/model.safetensors> --text <kana_text> --out <out.wav> [--audio-config <config.json>] [--speed 1.0] [--pitch 0.0] [--seed 0]

Decoder & Swarm Options:
  --decoder <MODE>          Grounded decoder: hybrid (default: Exoskeleton + Engram fusion), exoskeleton, engram, or raw
  --agents, -n <N>          Any positive integer agent count (or comma list for bench, e.g. 16,64,256)
  --fanout <F>              Max tree reduction fanout when using --agents (default 8; 0 = flat single-tier)
  --mode, -m <SPEC>         Topology shorthand: <N>, flat:<N>, auto:<N>:<F>, <A>x<B>x<C>, single, 3/8, 3/8/8
  --queries <FILE>          Sidecar queries.jsonl / line file paired by ID or index during `pipe`
  --profile <FILE>          Load/override deterministic MinidoraTuningProfile JSON
  --top-p <F>               Nucleus mass in (0, 1] for `generate` (default 1.0 = disabled)
  --rep-penalty <F>         Repetition penalty over the last 24 bytes for `generate` (default 1.0 = disabled)
  --max-threads <N>         Worker-thread cap for swarm fan-out (0 = one per available core, the default)
  --dummy-weights           Use the built-in dummy PNRLM4 model (ask/answer/pipe/generate only)

L2 Knowledge Server / L1 Representative Receiver Options:
  --corpus <PATH>           Source .jsonl/.txt/.md file or directory for `build-shard`
  --domain-id <u16>         Shard domain id for `build-shard` (default 1)
  --epoch <u32>             Shard epoch for `build-shard` (default 1)
  --bind <ADDR>             `serve` listen address (default 127.0.0.1:9470)
  --manifest <PATH>         Shard manifest for `serve` (enables live reload)
  --shard <PATH>            Direct shard file for `serve` (repeatable, no manifest needed)
  --workers <N>             `serve` worker threads (default 4)
  --reload-poll-ms <MS>     `serve` manifest reload poll interval (default 1000)
  --no-compress             Disable LZSS response compression (`serve`, `remote-ingest`, and `--remote`)
  --writable                Enable live ingest writes on `serve`
  --live-dir <DIR>          Persist live ingested chunks under DIR on `serve`
  --auth-token <TOKEN>      Shared auth token for L2 (`serve`/clients); falls back to BABELEA_AUTH_TOKEN
  --classification <u8>     Classification for `remote-ingest` live facts (default 0)
  --remote <ADDR>           Enable the L1 RepresentativeReceiver on `ask` / `answer` / `pipe` / `vocab-ask` / `swarm-ask` / `repl`
  --domains <ID,ID,...>     Comma-separated domain ids for `--remote` (default 1)
  --l1-cache-mb <N>         L1 hot cache arena limit in MiB for `--remote` (default 8)
  --max-classification <u8> Highest classification served to `--remote` (default 1)
  --external-error <TEXT>   Optional compiler/runtime error text for deterministic REPACK (ask/answer)

Japanese Speech (Minidora-Audio) Options:
  --text <KANA>             Katakana reading to synthesize for `speak`
  --audio-config <PATH>     Explicit `config.json`; defaults to the sibling of `--weights`
  --speed <F>               Duration scale factor (default 1.0)
  --pitch <F>               Log-F0 shift in semitones (default 0.0)

Remote notes:
  --memory is optional once --remote is given (no local repo means an empty local layer).
  --auth-token / BABELEA_AUTH_TOKEN is never printed; banners only show auth=enabled|none.
  --decoder engram uses on-the-fly L1 recall through generate_grounded_with_l1; every other
  decoder routes through the exoskeleton grounded receiver path.
  `repl` keeps one model, one local memory snapshot, and one warm RepresentativeReceiver
  alive; commands: /stats, /domains <ids>, /teach <text>, /speak <out.wav> <kana>, /quit."
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    let sub = args[0].as_str();
    let mut weights_path: Option<PathBuf> = None;
    let mut mixer_path: Option<PathBuf> = None;
    let mut profile_path: Option<PathBuf> = None;
    let mut qa_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut memory_dir: Option<PathBuf> = None;
    let mut queries_file: Option<PathBuf> = None;
    let mut input_file: Option<PathBuf> = None;
    let mut code_path: Option<PathBuf> = None;
    let mut swarm_pod_path: Option<PathBuf> = None;
    let mut vocab_pod_path: Option<PathBuf> = None;
    let mut vocab_add_specs: Vec<String> = Vec::new();
    let mut ridge_lambda: f64 = 0.05;
    let mut remember_text: Option<String> = None;
    let mut max_waves: usize = 5;
    let mut ingest_text = String::new();
    let mut ingest_stdin = false;
    let mut ingest_subject: Option<String> = None;
    let mut ingest_salience: Option<i32> = None;
    let mut ingest_core = false;
    let mut ingest_pin = false;
    let mut prompt = String::new();
    let mut query = String::new();
    let mut pack = String::new();
    let mut today: Option<String> = None;
    let mut audience: Option<String> = None;
    let mut budget: usize = DEFAULT_NEVEREMEM_BUDGET;
    let mut tune_rounds: usize = 3;
    let mut bench_steps: usize = 32;
    let mut show_injected = false;
    let mut explicit_decoder: Option<DecoderBackend> = None;
    let mut copy_boost: f32 = DEFAULT_COPY_BOOST;
    let mut explicit_copy_boost = false;
    let mut explicit_agents_raw: Option<String> = None;
    let mut explicit_fanout: Option<usize> = None;
    let mut cfg = SwarmConfig::default();
    let mut corpus_path: Option<PathBuf> = None;
    let mut shard_paths: Vec<PathBuf> = Vec::new();
    let mut domain_id: u16 = 1;
    let mut shard_epoch: u32 = 1;
    let mut bind_addr = "127.0.0.1:9470".to_string();
    let mut manifest_path: Option<PathBuf> = None;
    let mut server_workers: usize = 4;
    let mut reload_poll_ms: u64 = 1000;
    let mut no_compress = false;
    let mut remote: Option<String> = None;
    let mut domains: Vec<u16> = vec![1];
    let mut l1_cache_mb: usize = 8;
    let mut max_classification: u8 = 1;
    let mut external_error: Option<String> = None;
    let mut dummy_weights = false;
    let mut audio_config_path: Option<PathBuf> = None;
    let mut speak_speed: f32 = 1.0;
    let mut speak_pitch: f32 = 0.0;
    let mut explicit_auth_token: Option<String> = None;
    let mut server_writable = false;
    let mut server_live_dir: Option<PathBuf> = None;
    let mut remote_classification: u8 = 0;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" | "-w" if i + 1 < args.len() => {
                weights_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--mixer" if i + 1 < args.len() => {
                mixer_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--qa" if i + 1 < args.len() => {
                qa_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" | "-o" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--memory" | "-M" if i + 1 < args.len() => {
                memory_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--queries" if i + 1 < args.len() => {
                queries_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--text" | "-t" if i + 1 < args.len() => {
                ingest_text = args[i + 1].clone();
                i += 2;
            }
            "--file" | "-f" if i + 1 < args.len() => {
                input_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--code" if i + 1 < args.len() => {
                code_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--swarm" if i + 1 < args.len() => {
                swarm_pod_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--vocab" if i + 1 < args.len() => {
                vocab_pod_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--vocab-add" if i + 1 < args.len() => {
                vocab_add_specs.push(args[i + 1].clone());
                i += 2;
            }
            "--ridge-lambda" if i + 1 < args.len() => {
                ridge_lambda = args[i + 1].parse().unwrap_or(0.05);
                i += 2;
            }
            "--remember" if i + 1 < args.len() => {
                remember_text = Some(args[i + 1].clone());
                i += 2;
            }
            "--waves" if i + 1 < args.len() => {
                max_waves = args[i + 1].parse().unwrap_or(5).max(1);
                i += 2;
            }
            "--stdin" => {
                ingest_stdin = true;
                i += 1;
            }
            "--subject" if i + 1 < args.len() => {
                ingest_subject = Some(args[i + 1].clone());
                i += 2;
            }
            "--salience" if i + 1 < args.len() => {
                ingest_salience = args[i + 1].parse().ok();
                i += 2;
            }
            "--core" => {
                ingest_core = true;
                i += 1;
            }
            "--pin" => {
                ingest_pin = true;
                i += 1;
            }
            "--prompt" | "-p" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--query" | "-q" if i + 1 < args.len() => {
                query = args[i + 1].clone();
                i += 2;
            }
            "--pack" if i + 1 < args.len() => {
                pack = args[i + 1].clone();
                i += 2;
            }
            "--budget" | "-b" if i + 1 < args.len() => {
                budget = args[i + 1].parse().unwrap_or(DEFAULT_NEVEREMEM_BUDGET);
                i += 2;
            }
            "--copy-boost" if i + 1 < args.len() => {
                copy_boost = args[i + 1].parse().unwrap_or(copy_boost);
                explicit_copy_boost = true;
                i += 2;
            }
            "--decoder" if i + 1 < args.len() => {
                explicit_decoder = match args[i + 1].as_str() {
                    "hybrid" | "auto" => Some(DecoderBackend::Hybrid),
                    "exoskeleton" | "exo" | "lattice" => Some(DecoderBackend::Exoskeleton),
                    "engram" | "pointer" => Some(DecoderBackend::Engram),
                    "raw" => Some(DecoderBackend::Raw),
                    other => {
                        eprintln!(
                            "error: unknown --decoder '{other}' (expected hybrid, exoskeleton, engram, or raw)"
                        );
                        std::process::exit(1);
                    }
                };
                i += 2;
            }
            "--today" if i + 1 < args.len() => {
                today = Some(args[i + 1].clone());
                i += 2;
            }
            "--for" if i + 1 < args.len() => {
                audience = Some(args[i + 1].clone());
                i += 2;
            }
            "--show-injected" => {
                show_injected = true;
                i += 1;
            }
            "--raw-decode" => {
                explicit_decoder = Some(DecoderBackend::Raw);
                i += 1;
            }
            "--agents" | "-n" if i + 1 < args.len() => {
                explicit_agents_raw = Some(args[i + 1].clone());
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                let s: usize = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --steps requires an integer >= 1");
                    std::process::exit(1);
                });
                if s == 0 {
                    eprintln!("error: --steps must be >= 1");
                    std::process::exit(1);
                }
                bench_steps = s;
                i += 2;
            }
            "--fanout" if i + 1 < args.len() => {
                let f: usize = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --fanout expects a non-negative integer");
                    std::process::exit(1);
                });
                explicit_fanout = Some(f);
                i += 2;
            }
            "--mode" | "-m" if i + 1 < args.len() => {
                cfg.topology = SwarmTopology::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--max-pixels" if i + 1 < args.len() => {
                cfg.max_pixels = args[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                cfg.temp = args[i + 1].parse().unwrap_or(0.30);
                i += 2;
            }
            "--topk" if i + 1 < args.len() => {
                cfg.topk = args[i + 1].parse().unwrap_or(20);
                i += 2;
            }
            "--noise" if i + 1 < args.len() => {
                cfg.noise = args[i + 1].parse().unwrap_or(0.035);
                i += 2;
            }
            "--rounds" if i + 1 < args.len() => {
                let r = args[i + 1].parse().unwrap_or(2);
                cfg.comm_rounds = r;
                tune_rounds = r;
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                cfg.seed = args[i + 1].parse().unwrap_or(42);
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                let v: f32 = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --top-p expects a float in (0, 1]");
                    std::process::exit(1);
                });
                let in_range = v > 0.0 && v <= 1.0;
                if !in_range {
                    eprintln!("error: --top-p must be in (0, 1]");
                    std::process::exit(1);
                }
                cfg.top_p = v;
                i += 2;
            }
            "--rep-penalty" if i + 1 < args.len() => {
                let v: f32 = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --rep-penalty expects a positive float");
                    std::process::exit(1);
                });
                let positive = v > 0.0;
                if !positive {
                    eprintln!("error: --rep-penalty must be > 0");
                    std::process::exit(1);
                }
                cfg.rep_penalty = v;
                i += 2;
            }
            "--max-threads" if i + 1 < args.len() => {
                cfg.max_threads = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --max-threads expects a non-negative integer");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--corpus" if i + 1 < args.len() => {
                corpus_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--domain-id" if i + 1 < args.len() => {
                domain_id = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --domain-id expects a u16 in 0..=65535");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--epoch" if i + 1 < args.len() => {
                shard_epoch = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --epoch expects a u32 in 0..=4294967295");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--bind" if i + 1 < args.len() => {
                bind_addr = args[i + 1].clone();
                i += 2;
            }
            "--manifest" if i + 1 < args.len() => {
                manifest_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--shard" if i + 1 < args.len() => {
                shard_paths.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--workers" if i + 1 < args.len() => {
                server_workers = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --workers expects an integer >= 1");
                    std::process::exit(1);
                });
                if server_workers == 0 {
                    eprintln!("error: --workers must be >= 1");
                    std::process::exit(1);
                }
                i += 2;
            }
            "--reload-poll-ms" if i + 1 < args.len() => {
                reload_poll_ms = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --reload-poll-ms expects a non-negative integer");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--writable" => {
                server_writable = true;
                i += 1;
            }
            "--live-dir" if i + 1 < args.len() => {
                server_live_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--auth-token" if i + 1 < args.len() => {
                explicit_auth_token = Some(args[i + 1].clone());
                i += 2;
            }
            "--classification" if i + 1 < args.len() => {
                remote_classification = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --classification expects a u8 in 0..=255");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--no-compress" => {
                no_compress = true;
                i += 1;
            }
            "--remote" if i + 1 < args.len() => {
                remote = Some(args[i + 1].clone());
                i += 2;
            }
            "--domains" if i + 1 < args.len() => {
                domains = parse_domain_list(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--l1-cache-mb" if i + 1 < args.len() => {
                l1_cache_mb = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --l1-cache-mb expects an integer >= 1");
                    std::process::exit(1);
                });
                if l1_cache_mb == 0 {
                    eprintln!("error: --l1-cache-mb must be >= 1");
                    std::process::exit(1);
                }
                i += 2;
            }
            "--max-classification" if i + 1 < args.len() => {
                max_classification = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --max-classification expects a u8 in 0..=255");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--external-error" if i + 1 < args.len() => {
                external_error = Some(args[i + 1].clone());
                i += 2;
            }
            "--dummy-weights" => {
                dummy_weights = true;
                i += 1;
            }
            "--audio-config" if i + 1 < args.len() => {
                audio_config_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--speed" if i + 1 < args.len() => {
                speak_speed = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --speed expects a positive float");
                    std::process::exit(1);
                });
                let positive = speak_speed > 0.0;
                if !positive {
                    eprintln!("error: --speed must be > 0");
                    std::process::exit(1);
                }
                i += 2;
            }
            "--pitch" if i + 1 < args.len() => {
                speak_pitch = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --pitch expects a float in semitones");
                    std::process::exit(1);
                });
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_usage();
                std::process::exit(1);
            }
        }
    }

    let auth_token = resolve_auth_token(
        explicit_auth_token,
        env::var("BABELEA_AUTH_TOKEN").ok(),
    );

    let decoder = explicit_decoder.unwrap_or(if explicit_copy_boost {
        DecoderBackend::Engram
    } else {
        DecoderBackend::Hybrid
    });

    if sub != "bench" {
        if let Some(ref raw) = explicit_agents_raw {
            let n: usize = raw.parse().unwrap_or_else(|_| {
                eprintln!("error: --agents requires an integer >= 1");
                std::process::exit(1);
            });
            if n == 0 {
                eprintln!("error: --agents must be >= 1");
                std::process::exit(1);
            }
            let f = explicit_fanout.unwrap_or(DEFAULT_TREE_FANOUT);
            cfg.topology = SwarmTopology::with_agents_and_fanout(n, f).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
        } else if let Some(f) = explicit_fanout {
            let n = cfg.topology.num_agents();
            cfg.topology = SwarmTopology::with_agents_and_fanout(n, f).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
        }
    }

    let mut profile = if let Some(ref p) = profile_path {
        MinidoraTuningProfile::load_json(p).unwrap_or_else(|e| {
            eprintln!("failed to load tuning profile {}: {e}", p.display());
            std::process::exit(1);
        })
    } else {
        MinidoraTuningProfile::default()
    };
    if explicit_copy_boost {
        profile.engram_copy_boost = copy_boost;
    }

    match sub {
        "ingest" | "remember" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required for ingest");
                std::process::exit(1);
            });
            if let Some(ref cp) = code_path {
                let td = today.unwrap_or_else(|| "2026-12-15".to_string());
                let rep = ingest_codebase_to_repo(&dir, cp, &td).unwrap_or_else(|e| {
                    eprintln!("code ingest error: {e}");
                    std::process::exit(1);
                });
                println!(
                    "ingested codebase {} -> {} (files={}, symbols={}, call_edges={}, total_active={})",
                    cp.display(),
                    dir.display(),
                    rep.files_scanned,
                    rep.symbols_extracted,
                    rep.call_edges_linked,
                    rep.total_active_entries
                );
                return;
            }
            let mut raw_body = ingest_text;
            if let Some(ref fpath) = input_file {
                let fc = fs::read_to_string(fpath).unwrap_or_else(|e| {
                    eprintln!("failed to read {}: {e}", fpath.display());
                    std::process::exit(1);
                });
                if !raw_body.is_empty() {
                    raw_body.push('\n');
                }
                raw_body.push_str(&fc);
            }
            if ingest_stdin || (raw_body.trim().is_empty() && input_file.is_none()) {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf).unwrap_or_else(|e| {
                    eprintln!("failed to read stdin: {e}");
                    std::process::exit(1);
                });
                if !raw_body.is_empty() {
                    raw_body.push('\n');
                }
                raw_body.push_str(&buf);
            }
            if raw_body.trim().is_empty() {
                eprintln!("error: provide --text <text>, --file <path>, or --stdin for ingest");
                std::process::exit(1);
            }
            let opts = IngestOptions {
                today_iso: today.unwrap_or_else(|| "2026-12-14".to_string()),
                subject_override: ingest_subject,
                salience_override: ingest_salience,
                audience,
                force_core: ingest_core,
                pin: ingest_pin,
            };
            let rep = ingest_raw_text_to_repo(&dir, &raw_body, &opts).unwrap_or_else(|e| {
                eprintln!("ingest error: {e}");
                std::process::exit(1);
            });
            println!(
                "ingested into {} (created={:?}, updated={:?}, superseded={:?}, total_active={})",
                dir.display(),
                rep.created_ids,
                rep.updated_ids,
                rep.superseded_ids,
                rep.total_active
            );
            return;
        }
        "index" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required");
                std::process::exit(1);
            });
            let count = build_repository_index(&dir).unwrap_or_else(|e| {
                eprintln!("index error: {e}");
                std::process::exit(1);
            });
            println!("indexed {count} active entries in {}", dir.display());
            return;
        }
        "decay" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required");
                std::process::exit(1);
            });
            let td = today.as_deref().unwrap_or_else(|| {
                eprintln!("error: --today <YYYY-MM-DD> is required for decay");
                std::process::exit(1);
            });
            let (updated, archived) = apply_deterministic_decay(&dir, td).unwrap_or_else(|e| {
                eprintln!("decay error: {e}");
                std::process::exit(1);
            });
            let _ = build_repository_index(&dir);
            println!("decay complete (updated={updated}, archived={archived})");
            return;
        }
        "inject" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required");
                std::process::exit(1);
            });
            let entries = load_memory_repo(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            let inj = inject_within_budget(
                &entries,
                &query,
                budget,
                today.as_deref(),
                audience.as_deref(),
            );
            eprintln!(
                "[neveremem budget={}/{} entries={:?}]",
                inj.used_tokens, budget, inj.selected_ids
            );
            println!("{}", inj.to_unlabeled_prose());
            return;
        }
        "bench" => {
            let agent_counts =
                parse_agent_list(explicit_agents_raw.as_deref().unwrap_or("16,64,256"))
                    .unwrap_or_else(|e| {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    });
            let (model, weight_src) = match weights_path.as_deref() {
                Some(p) => {
                    let st = SafeTensors::load(p).unwrap_or_else(|e| {
                        eprintln!("failed to load safetensors: {e}");
                        std::process::exit(1);
                    });
                    let m = Pnrlm4Model::from_safetensors(&st).unwrap_or_else(|e| {
                        eprintln!("invalid PNRLM4 weights: {e}");
                        std::process::exit(1);
                    });
                    drop(st);
                    (m, p.display().to_string())
                }
                None => (dummy_pnrlm4_model(), "in-memory-dummy".to_string()),
            };
            let engine = SwarmEngine::new(&model, None);
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            let fanout = explicit_fanout.unwrap_or(DEFAULT_TREE_FANOUT);
            cfg.max_pixels = bench_steps;

            println!("babelea-minidora bench (weights={weight_src}, threads={threads}, steps={bench_steps}, fanout={fanout})");
            println!(
                "{:>8} {:>8} {:>8} {:>12} {:>10} {:>12}",
                "agents", "threads", "steps", "total_ms", "ms/step", "pixels/sec"
            );
            for n in agent_counts {
                let mut run_cfg = cfg.clone();
                run_cfg.topology = SwarmTopology::with_agents_and_fanout(n, fanout).unwrap();
                let t0 = Instant::now();
                let _ = engine.generate_with_non_shared_contexts(&[], "bench", &run_cfg);
                let elapsed_s = t0.elapsed().as_secs_f64();
                let total_ms = elapsed_s * 1000.0;
                let ms_per_step = total_ms / (bench_steps as f64);
                let pixels_per_sec = ((n * bench_steps) as f64) / elapsed_s.max(1e-9);
                println!(
                    "{:>8} {:>8} {:>8} {:>12.2} {:>10.2} {:>12.1}",
                    n, threads, bench_steps, total_ms, ms_per_step, pixels_per_sec
                );
            }
            return;
        }
        "build-shard" => {
            let corpus = corpus_path.unwrap_or_else(|| {
                eprintln!("error: --corpus <path> is required for build-shard");
                std::process::exit(1);
            });
            let out = out_path.unwrap_or_else(|| {
                eprintln!("error: --out <shard.bin> is required for build-shard");
                std::process::exit(1);
            });
            let stats =
                build_shard_from_corpus(&corpus, domain_id, shard_epoch, &out).unwrap_or_else(|e| {
                    eprintln!("build-shard error: {e}");
                    std::process::exit(1);
                });
            println!(
                "built shard {} (domain={} epoch={} chunks={} terms={} triggers={} bytes={} fnv1a64={:016x})",
                out.display(),
                stats.domain_id,
                stats.shard_epoch,
                stats.chunk_count,
                stats.term_count,
                stats.trigger_count,
                stats.byte_len,
                stats.content_fnv1a64
            );
            return;
        }
        "serve" => {
            if manifest_path.is_none() && shard_paths.is_empty() {
                eprintln!(
                    "error: serve requires --manifest <manifest.json> and/or at least one --shard <shard.bin>"
                );
                std::process::exit(1);
            }
            let registry = ShardRegistryHandle::new_empty();
            for path in &shard_paths {
                let shard = LoadedShard::load_from_file(path).unwrap_or_else(|e| {
                    eprintln!("failed to load shard {}: {e}", path.display());
                    std::process::exit(1);
                });
                let epoch = registry.hot_swap_shard(Arc::new(shard));
                eprintln!("[shard loaded {} epoch={epoch}]", path.display());
            }
            if let Some(ref path) = manifest_path {
                registry.reload_from_manifest(path).unwrap_or_else(|e| {
                    eprintln!("failed to load manifest {}: {e}", path.display());
                    std::process::exit(1);
                });
            }
            let mut server_cfg = ServerConfig {
                bind_addr: bind_addr.clone(),
                worker_threads: server_workers.max(1),
                compress_responses: !no_compress,
                auth_token: auth_token.clone(),
                writable: server_writable,
                live_dir: server_live_dir.clone(),
                ..ServerConfig::default()
            };
            if manifest_path.is_some() {
                server_cfg.manifest_path = manifest_path.clone();
                server_cfg.reload_poll_ms = reload_poll_ms;
            }
            let handle = DatasetServer::start(server_cfg, registry.clone()).unwrap_or_else(|e| {
                eprintln!("server start error: {e}");
                std::process::exit(1);
            });
            let live = handle.registry();
            eprintln!(
                "[babelea-server listening={} epoch={} shards={} workers={} writable={} auth={}]",
                handle.local_addr(),
                live.current_epoch(),
                live.current().shards().len(),
                server_workers.max(1),
                server_writable,
                auth_status_label(auth_token.as_deref())
            );
            let _ = io::stderr().flush();
            loop {
                std::thread::sleep(Duration::from_secs(60));
            }
        }
        "remote-ingest" => {
            let Some(ref addr) = remote else {
                eprintln!("error: --remote <addr> is required for remote-ingest");
                std::process::exit(1);
            };
            let mut content = ingest_text;
            if let Some(ref fpath) = input_file {
                let fc = fs::read_to_string(fpath).unwrap_or_else(|e| {
                    eprintln!("failed to read {}: {e}", fpath.display());
                    std::process::exit(1);
                });
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(&fc);
            }
            if ingest_stdin {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf).unwrap_or_else(|e| {
                    eprintln!("failed to read stdin: {e}");
                    std::process::exit(1);
                });
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(&buf);
            }
            if content.trim().is_empty() {
                eprintln!(
                    "error: provide --text <text>, --file <path>, or --stdin for remote-ingest"
                );
                std::process::exit(1);
            }
            let receiver = connect_receiver(
                addr,
                l1_cache_mb,
                max_classification,
                !no_compress,
                auth_token.as_deref(),
            );
            let result = receiver.ingest_remote(
                domain_id,
                SlotRole::CurrentFact,
                remote_classification,
                &content,
                &[],
            );
            receiver.shutdown();
            match result {
                Ok(resp) => {
                    println!(
                        "ingested remote domain={} epoch={} chunk_id={} added_chunks={}",
                        domain_id, resp.shard_epoch, resp.chunk_id, resp.added_chunks
                    );
                }
                Err(reason) => {
                    eprintln!(
                        "error: remote-ingest failed: {} (reason={reason:?})",
                        remote_ingest_error_hint(reason)
                    );
                    std::process::exit(1);
                }
            }
            return;
        }
        "speak" => {
            let weights = weights_path.as_deref().unwrap_or_else(|| {
                eprintln!(
                    "error: --weights <Minidora-Audio/model.safetensors> is required for speak"
                );
                std::process::exit(1);
            });
            let kana = ingest_text.trim();
            if kana.is_empty() {
                eprintln!("error: --text <kana_text> is required for speak");
                std::process::exit(1);
            }
            let out = out_path.unwrap_or_else(|| {
                eprintln!("error: --out <out.wav> is required for speak");
                std::process::exit(1);
            });
            let cfg_path = WspJaConfig::resolve_config_path(weights, audio_config_path.as_deref())
                .unwrap_or_else(|e| {
                    eprintln!("audio config error: {e}");
                    std::process::exit(1);
                });
            let t0 = Instant::now();
            let st = SafeTensors::load(weights).unwrap_or_else(|e| {
                eprintln!("failed to load safetensors: {e}");
                std::process::exit(1);
            });
            let model = Pnrlm4Model::from_safetensors(&st).unwrap_or_else(|e| {
                eprintln!("invalid PNRLM4 weights: {e}");
                std::process::exit(1);
            });
            let audio_cfg = WspJaConfig::load_from_json(&cfg_path).unwrap_or_else(|e| {
                eprintln!("invalid WSP-JA config {}: {e}", cfg_path.display());
                std::process::exit(1);
            });
            let engine = MinidoraSpeechEngine::from_safetensors(&model, &st, audio_cfg)
                .unwrap_or_else(|e| {
                    eprintln!("invalid Minidora-Audio weights: {e}");
                    std::process::exit(1);
                });
            let (samples, sample_rate) =
                engine
                    .speak_to_wav(kana, &out, speak_speed, speak_pitch, cfg.seed)
                    .unwrap_or_else(|e| {
                        eprintln!("speak error: {e}");
                        std::process::exit(1);
                    });
            let duration_ms = if sample_rate == 0 {
                0.0
            } else {
                (samples as f64) * 1000.0 / (sample_rate as f64)
            };
            println!(
                "samples: {samples}\nduration_ms: {duration_ms:.1}\nsample_rate: {sample_rate}\nout_path: {}",
                out.display()
            );
            eprintln!(
                "[speak config={} phones={} elapsed={:.1}ms]",
                cfg_path.display(),
                engine.config.phones.len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            return;
        }
        _ => {}
    }

    let use_dummy_weights =
        dummy_weights && matches!(sub, "ask" | "answer" | "pipe" | "generate" | "repl");

    let t_load = Instant::now();
    let mut tts_report: Option<(usize, usize, usize, usize)> = None;
    let mut loaded_st: Option<SafeTensors> = None;
    let (w_path, tensor_count, total_params, dtype_summary, disk_mib, model) = if use_dummy_weights {
        (
            PathBuf::from("<in-memory-dummy>"),
            0usize,
            0usize,
            "in-memory dummy F32".to_string(),
            0.0f64,
            dummy_pnrlm4_model(),
        )
    } else {
        let w_path = weights_path.unwrap_or_else(|| {
            eprintln!("error: --weights <model.safetensors> is required");
            std::process::exit(1);
        });
        let st = SafeTensors::load(&w_path).unwrap_or_else(|e| {
            eprintln!("failed to load safetensors: {e}");
            std::process::exit(1);
        });
        let tensor_count = st.tensors.len();
        let total_params = st.total_params();
        let dtype_summary = st.dtype_summary();
        let disk_mib = (st.file_bytes as f64) / (1024.0 * 1024.0);
        if sub == "inspect" && st.has_prefix("tts.") {
            tts_report = Some(tts_tensor_report(&st));
        }
        let model = Pnrlm4Model::from_safetensors(&st).unwrap_or_else(|e| {
            eprintln!("invalid PNRLM4 weights: {e}");
            std::process::exit(1);
        });
        if sub == "repl" {
            loaded_st = Some(st);
        }
        (
            w_path,
            tensor_count,
            total_params,
            dtype_summary,
            disk_mib,
            model,
        )
    };

    if sub == "inspect" {
        let slow = model.slow_channel_coords(profile.slow_decay_thresh);
        let arch = if tts_report.is_some() {
            "MinidoraForJapaneseSpeech (PNRLM4 + WSP-JA 24kHz Japanese TTS)".to_string()
        } else {
            model.arch_name().to_string()
        };
        println!(
            "file: {} ({:.2} MiB on-disk)\narchitecture: {}\ntensors: {} ({})\ntotal_params: {} (runtime weights={:.2} MiB, native_f16c={}, 100% frozen)\nagent_state: {} KiB/agent base F32 ({} KiB/agent .bswarm FP16, +32 KiB lazy Virtual GLA on 3.42M)\nslow_channels (a >= {:.2}): {}/1024 dims",
            w_path.display(),
            disk_mib,
            arch,
            tensor_count,
            dtype_summary,
            total_params,
            (model.runtime_weight_bytes() as f64) / (1024.0 * 1024.0),
            model.uses_native_f16(),
            model.state_bytes_per_agent() / 1024,
            model.state_bytes_per_agent() / 2048,
            profile.slow_decay_thresh,
            slow.len()
        );
        if let Some((text_n, text_p, speech_n, speech_p)) = tts_report {
            println!(
                "  tts_head: speech tensors={speech_n} params={speech_p} | text tensors={text_n} params={text_p} | sample_rate={}Hz",
                babelea_minidora::audio::DEFAULT_SAMPLE_RATE
            );
        }
        if let Some(ref gla) = model.gla_adapter {
            println!(
                "  gla_adapter: {} layers (CausalConv1d k=7 + 8-head 32x32 GLA + SwiGLU-1024) | router_weights={:?}",
                gla.blocks.len(),
                gla.router_weights.iter().map(|w| (w * 10000.0).round() / 10000.0).collect::<Vec<_>>()
            );
        }
        for (l, blk) in model.blocks.iter().enumerate() {
            let mut sorted_a = blk.a.to_vec();
            sorted_a.sort_by(|a, b| a.total_cmp(b));
            let med = 0.5 * (sorted_a[127] + sorted_a[128]);
            let n_slow = blk
                .a
                .iter()
                .filter(|&&x| x >= profile.slow_decay_thresh)
                .count();
            println!(
                "  layer {l}: decay min={:.4} median={:.4} max={:.4} slow(>={:.2})={n_slow}/256",
                sorted_a[0], med, sorted_a[255], profile.slow_decay_thresh
            );
        }
        return;
    }

    let rl_mixer = mixer_path.as_deref().map(|p: &Path| {
        let mst = SafeTensors::load(p).unwrap_or_else(|e| {
            eprintln!("failed to load RL mixer weights {}: {e}", p.display());
            std::process::exit(1);
        });
        RlConsensusMixer::from_safetensors(&mst).unwrap_or_else(|e| {
            eprintln!("invalid RL mixer schema: {e}");
            std::process::exit(1);
        })
    });
    let vocab_layer = if sub != "vocab-init" {
        vocab_pod_path.as_deref().map(|vp: &Path| {
            BabeleaVocabLayer::load_bvocab(vp).unwrap_or_else(|e| {
                eprintln!("failed to load .bvocab {}: {e}", vp.display());
                std::process::exit(1);
            })
        })
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let engine = SwarmEngine::new(&model, rl_mixer.as_ref()).with_vocab_layer(vocab_layer.as_ref());
    let n_agents = cfg.topology.num_agents();
    let eff_m = (n_agents as f64) * ((model.param_count() as f64) / 1_000_000.0);
    let state_kb = (n_agents * model.state_bytes_per_agent()) / 1024;
    let topo_label = cfg.topology.label();

    match sub {
        "ask" => {
            if remote.is_none() && memory_dir.is_none() {
                eprintln!("error: --memory <repo_dir> is required for ask");
                std::process::exit(1);
            }
            if query.is_empty() {
                eprintln!("error: --query <text> is required for ask");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let entries: Vec<MemoryEntry> = match memory_dir.as_deref() {
                Some(dir) => load_memory_repo(dir).unwrap_or_else(|e| {
                    eprintln!("load error: {e}");
                    std::process::exit(1);
                }),
                None => Vec::new(),
            };

            if let Some(ref addr) = remote {
                let receiver = connect_receiver(
                    addr,
                    l1_cache_mb,
                    max_classification,
                    !no_compress,
                    auth_token.as_deref(),
                );
                let active_domain = *domains.first().unwrap_or(&1u16);
                match decoder {
                    DecoderBackend::Engram => {
                        let (core_premise, evidence_slots) =
                            match receiver.prefetch(&query, &domains, budget_u16(budget)) {
                                Ok(snap) => remote_grounded_slots(
                                    &snap,
                                    &entries,
                                    &query,
                                    &domains,
                                    budget,
                                    max_classification,
                                    today.as_deref(),
                                    audience.as_deref(),
                                    cfg.topology.max_non_shared_slots(),
                                ),
                                Err(_) => (String::new(), Vec::new()),
                            };
                        if show_injected {
                            eprintln!(
                                "--- l1 remote slots ({} slots, epoch={}) ---",
                                evidence_slots.len(),
                                receiver.last_shard_epoch()
                            );
                            if !core_premise.is_empty() {
                                eprintln!("  [core] {core_premise}");
                            }
                            for (si, (sl, elig)) in evidence_slots.iter().enumerate() {
                                let kind = if *elig { "fact/ep" } else { "intent" };
                                eprintln!("  [slot {si} ({kind})] {sl}");
                            }
                        }
                        let source: &dyn KnowledgeSource = &receiver;
                        let ans = engine.generate_grounded_with_l1(
                            &core_premise,
                            &evidence_slots,
                            &query,
                            &cfg,
                            copy_boost,
                            Some(source),
                            active_domain,
                        );
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[l1-remote+engram topology={topo_label} agents={n_agents} eff={eff_m:.2}M addr={addr} epoch={} domains={domains:?} slots={} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                            receiver.last_shard_epoch(),
                            evidence_slots.len()
                        );
                        println!("{ans}");
                    }
                    DecoderBackend::Raw => {
                        let slots = match receiver.prefetch(&query, &domains, budget_u16(budget)) {
                            Ok(snap) => remote_grounded_slots(
                                &snap,
                                &entries,
                                &query,
                                &domains,
                                budget,
                                max_classification,
                                today.as_deref(),
                                audience.as_deref(),
                                cfg.topology.max_non_shared_slots(),
                            )
                            .1,
                            Err(_) => Vec::new(),
                        };
                        let slot_texts: Vec<String> =
                            slots.into_iter().map(|(txt, _)| txt).collect();
                        let aligned_prompt =
                            build_aligned_assistant_prompt_for_model(&model, &query);
                        let ans = engine.generate_with_non_shared_contexts(
                            &slot_texts,
                            &aligned_prompt,
                            &cfg,
                        );
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[l1-remote+raw topology={topo_label} agents={n_agents} eff={eff_m:.2}M addr={addr} epoch={} domains={domains:?} slots={} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                            receiver.last_shard_epoch(),
                            slot_texts.len()
                        );
                        println!("{ans}");
                    }
                    DecoderBackend::Exoskeleton | DecoderBackend::Hybrid => {
                        let is_hybrid = matches!(decoder, DecoderBackend::Hybrid);
                        let exo = if is_hybrid {
                            MinidoraExoskeleton::new_hybrid(&engine, profile.clone())
                        } else {
                            MinidoraExoskeleton::new(&engine, profile.clone())
                        };
                        let mut repack_ctrl = RepackController::new(RepackConfig::default());
                        let out = exo.answer_with_receiver(
                            &query,
                            &entries,
                            &receiver,
                            &domains,
                            budget,
                            max_classification,
                            today.as_deref(),
                            audience.as_deref(),
                            external_error.as_deref(),
                            Some(&mut repack_ctrl),
                            &cfg,
                        );
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[l1-remote+{} topology={topo_label} agents={n_agents} eff={eff_m:.2}M addr={addr} epoch={} domains={domains:?} mem_tok={}/{} slots={} res={:.3} gated={} load={load_ms:.1}ms exec={elapsed_ms:.1}ms]",
                            if is_hybrid { "hybrid" } else { "exoskeleton" },
                            receiver.last_shard_epoch(),
                            out.used_tokens,
                            budget,
                            out.active_slots,
                            out.top_resonance,
                            out.gated
                        );
                        println!("{}", out.answer);
                    }
                }
                receiver.shutdown();
                return;
            }

            let inj = inject_within_budget(
                &entries,
                &query,
                budget,
                today.as_deref(),
                audience.as_deref(),
            );

            match decoder {
                DecoderBackend::Raw => {
                    let slots = inj.to_non_shared_swarm_slots(cfg.topology.max_non_shared_slots());
                    let aligned_prompt = build_aligned_assistant_prompt_for_model(&model, &query);
                    let ans =
                        engine.generate_with_non_shared_contexts(&slots, &aligned_prompt, &cfg);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[raw-decode topology={topo_label} agents={n_agents} eff={eff_m:.2}M mem_tok={}/{} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                        inj.used_tokens, budget
                    );
                    println!("{ans}");
                }
                DecoderBackend::Engram => {
                    let (core_premise, evidence_slots) =
                        inj.to_grounded_evidence_slots(cfg.topology.max_non_shared_slots());
                    if show_injected {
                        eprintln!(
                            "--- injected ({}/{} tok, {} evidence slots -> {} agents) ---",
                            inj.used_tokens,
                            budget,
                            evidence_slots.len(),
                            n_agents
                        );
                        if !core_premise.is_empty() {
                            eprintln!("  [core] {core_premise}");
                        }
                        for (si, (sl, elig)) in evidence_slots.iter().enumerate() {
                            let kind = if *elig { "fact/ep" } else { "intent" };
                            eprintln!("  [slot {si} ({kind})] {sl}");
                        }
                    }
                    let ans = engine.generate_grounded(
                        &core_premise,
                        &evidence_slots,
                        &query,
                        &cfg,
                        copy_boost,
                    );
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[engram topology={topo_label} agents={n_agents} eff={eff_m:.2}M mem_tok={}/{} slots={} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                        inj.used_tokens,
                        budget,
                        evidence_slots.len()
                    );
                    println!("{ans}");
                }
                DecoderBackend::Exoskeleton | DecoderBackend::Hybrid => {
                    let is_hybrid = matches!(decoder, DecoderBackend::Hybrid);
                    let exo = if is_hybrid {
                        MinidoraExoskeleton::new_hybrid(&engine, profile)
                    } else {
                        MinidoraExoskeleton::new(&engine, profile)
                    };
                    if show_injected {
                        let compiled = exo.compile_from_injection(&inj, &query);
                        eprintln!(
                            "--- {} micro-slots ({}/{} tok, style={:?}, slow_dims={}) ---",
                            if is_hybrid { "hybrid" } else { "exoskeleton" },
                            inj.used_tokens,
                            budget,
                            compiled.style,
                            exo.slow_channel_count()
                        );
                        for (si, sl) in compiled.slots.iter().enumerate() {
                            eprintln!(
                                "  [slot {si} role={:?} px={}] {}",
                                sl.role,
                                sl.aligned_pixels.len(),
                                sl.text
                            );
                        }
                    }
                    let out = exo.answer_injection(&query, &inj, &cfg);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[{} topology={topo_label} agents={n_agents} eff={eff_m:.2}M mem_tok={}/{} slots={} res={:.3} engram_win={} gated={} load={load_ms:.1}ms exec={elapsed_ms:.1}ms]",
                        if is_hybrid { "hybrid" } else { "exoskeleton" },
                        out.used_tokens,
                        budget,
                        out.active_slots,
                        out.top_resonance,
                        out.engram_selected,
                        out.gated
                    );
                    println!("{}", out.answer);
                }
            }
        }
        "generate" => {
            if prompt.is_empty() {
                eprintln!("error: --prompt <text> is required for generate");
                std::process::exit(1);
            }
            let aligned = build_aligned_assistant_prompt_for_model(&model, &prompt);
            let t0 = Instant::now();
            let ans = engine.generate_with_non_shared_contexts(&[], &aligned, &cfg);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M state={state_kb}KB load={load_ms:.1}ms gen={elapsed_ms:.1}ms]"
            );
            println!("{ans}");
        }
        "answer" => {
            if query.is_empty() {
                eprintln!("error: --query <text> is required for answer");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            if let Some(ref addr) = remote {
                let entries: Vec<MemoryEntry> = match memory_dir.as_deref() {
                    Some(dir) => load_memory_repo(dir).unwrap_or_else(|e| {
                        eprintln!("load error: {e}");
                        std::process::exit(1);
                    }),
                    None => Vec::new(),
                };
                let receiver = connect_receiver(
                    addr,
                    l1_cache_mb,
                    max_classification,
                    !no_compress,
                    auth_token.as_deref(),
                );
                match decoder {
                    DecoderBackend::Engram | DecoderBackend::Raw => {
                        let slots = match receiver.prefetch(&query, &domains, budget_u16(budget)) {
                            Ok(snap) => remote_grounded_slots(
                                &snap,
                                &entries,
                                &query,
                                &domains,
                                budget,
                                max_classification,
                                today.as_deref(),
                                audience.as_deref(),
                                cfg.topology.max_non_shared_slots(),
                            ),
                            Err(_) => (String::new(), Vec::new()),
                        };
                        let (ans, injected) = if matches!(decoder, DecoderBackend::Raw) {
                            let slot_texts: Vec<String> =
                                slots.1.iter().map(|(txt, _)| txt.clone()).collect();
                            let aligned = build_aligned_assistant_prompt_for_model(&model, &query);
                            let text =
                                engine.generate_with_non_shared_contexts(&slot_texts, &aligned, &cfg);
                            let injected = estimate_o200k_tokens(&slot_texts.join("\n"));
                            (text, injected)
                        } else {
                            let text = engine.generate_grounded_with_l1(
                                &slots.0,
                                &slots.1,
                                &query,
                                &cfg,
                                copy_boost,
                                Some(&receiver as &dyn KnowledgeSource),
                                *domains.first().unwrap_or(&1u16),
                            );
                            let injected = estimate_o200k_tokens(&slots.0);
                            (text, injected)
                        };
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[l1-remote+{} topology={topo_label} agents={n_agents} eff={eff_m:.2}M addr={addr} epoch={} domains={domains:?} injected_tok={injected} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                            if matches!(decoder, DecoderBackend::Raw) {
                                "raw"
                            } else {
                                "engram"
                            },
                            receiver.last_shard_epoch()
                        );
                        println!("{ans}");
                    }
                    DecoderBackend::Exoskeleton | DecoderBackend::Hybrid => {
                        let is_hybrid = matches!(decoder, DecoderBackend::Hybrid);
                        let exo = if is_hybrid {
                            MinidoraExoskeleton::new_hybrid(&engine, profile.clone())
                        } else {
                            MinidoraExoskeleton::new(&engine, profile.clone())
                        };
                        let mut repack_ctrl = RepackController::new(RepackConfig::default());
                        let out = exo.answer_with_receiver(
                            &query,
                            &entries,
                            &receiver,
                            &domains,
                            budget,
                            max_classification,
                            today.as_deref(),
                            audience.as_deref(),
                            external_error.as_deref(),
                            Some(&mut repack_ctrl),
                            &cfg,
                        );
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[l1-remote+{} topology={topo_label} agents={n_agents} eff={eff_m:.2}M addr={addr} epoch={} domains={domains:?} mem_tok={}/{} slots={} res={:.3} gated={} load={load_ms:.1}ms exec={elapsed_ms:.1}ms]",
                            if is_hybrid { "hybrid" } else { "exoskeleton" },
                            receiver.last_shard_epoch(),
                            out.used_tokens,
                            budget,
                            out.active_slots,
                            out.top_resonance,
                            out.gated
                        );
                        println!("{}", out.answer);
                    }
                }
                receiver.shutdown();
                return;
            }
            let (ans, gated, used_toks) = match decoder {
                DecoderBackend::Engram => answer_babelea_pack_with_boost(
                    &engine, &query, &pack, "high", budget, copy_boost, &cfg,
                ),
                DecoderBackend::Exoskeleton => answer_babelea_pack_with_profile(
                    &engine, &query, &pack, "high", budget, &profile, &cfg,
                ),
                _ => {
                    let exo = MinidoraExoskeleton::new_hybrid(&engine, profile);
                    let r = exo.answer_raw_pack(&query, &pack, "high", budget, &cfg);
                    (r.answer, r.gated, r.used_tokens)
                }
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M budget_tok={used_toks}/{budget} gated={gated} exec={elapsed_ms:.1}ms]"
            );
            println!("{ans}");
        }
        "pipe" => {
            let (q_by_id, q_ordered): (HashMap<String, String>, Vec<String>) =
                if let Some(qf) = queries_file.as_deref() {
                    load_queries_sidecar(qf).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(1);
                    })
                } else {
                    (HashMap::new(), Vec::new())
                };

            let stdin = io::stdin();
            let stdout = io::stdout();
            let mut out = io::BufWriter::new(stdout.lock());
            let remote_receiver = remote.as_deref().map(|addr| {
                connect_receiver(
                    addr,
                    l1_cache_mb,
                    max_classification,
                    !no_compress,
                    auth_token.as_deref(),
                )
            });
            let local_entries: Vec<MemoryEntry> = match memory_dir.as_deref() {
                Some(dir) => load_memory_repo(dir).unwrap_or_else(|e| {
                    eprintln!("load error: {e}");
                    std::process::exit(1);
                }),
                None => Vec::new(),
            };
            let exo = if matches!(decoder, DecoderBackend::Hybrid) {
                MinidoraExoskeleton::new_hybrid(&engine, profile.clone())
            } else {
                MinidoraExoskeleton::new(&engine, profile.clone())
            };
            for (line_idx, line_res) in stdin.lock().lines().enumerate() {
                let Ok(line) = line_res else { break };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(rec) = parse_babelea_jsonl_line(trimmed) else {
                    continue;
                };
                let q = if !rec.query.is_empty() {
                    rec.query.as_str()
                } else if let Some(found) = q_by_id.get(&rec.id) {
                    found.as_str()
                } else if let Some(found) = q_ordered.get(line_idx) {
                    found.as_str()
                } else {
                    query.as_str()
                };
                let t0 = Instant::now();
                let (ans, gated, used_toks, res_score) =
                    if let Some(ref receiver) = remote_receiver {
                        match decoder {
                            DecoderBackend::Engram | DecoderBackend::Raw => {
                                let slots =
                                    match receiver.prefetch(q, &domains, budget_u16(budget)) {
                                        Ok(snap) => remote_grounded_slots(
                                            &snap,
                                            &local_entries,
                                            q,
                                            &domains,
                                            budget,
                                            max_classification,
                                            today.as_deref(),
                                            audience.as_deref(),
                                            cfg.topology.max_non_shared_slots(),
                                        ),
                                        Err(_) => (String::new(), Vec::new()),
                                    };
                                let source: &dyn KnowledgeSource = receiver;
                                let (text, injected) = if matches!(decoder, DecoderBackend::Raw) {
                                    let slot_texts: Vec<String> =
                                        slots.1.iter().map(|(txt, _)| txt.clone()).collect();
                                    let aligned =
                                        build_aligned_assistant_prompt_for_model(&model, q);
                                    let text = engine.generate_with_non_shared_contexts(
                                        &slot_texts,
                                        &aligned,
                                        &cfg,
                                    );
                                    let injected = estimate_o200k_tokens(&slot_texts.join("\n"));
                                    (text, injected)
                                } else {
                                    let text = engine.generate_grounded_with_l1(
                                        &slots.0,
                                        &slots.1,
                                        q,
                                        &cfg,
                                        copy_boost,
                                        Some(source),
                                        *domains.first().unwrap_or(&1u16),
                                    );
                                    let injected = estimate_o200k_tokens(&slots.0);
                                    (text, injected)
                                };
                                (text, false, injected, 1.0f32)
                            }
                            DecoderBackend::Exoskeleton | DecoderBackend::Hybrid => {
                                let mut repack_ctrl =
                                    RepackController::new(RepackConfig::default());
                                let r = exo.answer_with_receiver(
                                    q,
                                    &local_entries,
                                    receiver,
                                    &domains,
                                    budget,
                                    max_classification,
                                    today.as_deref(),
                                    audience.as_deref(),
                                    external_error.as_deref(),
                                    Some(&mut repack_ctrl),
                                    &cfg,
                                );
                                (r.answer, r.gated, r.used_tokens, r.top_resonance)
                            }
                        }
                    } else {
                        match decoder {
                            DecoderBackend::Engram => {
                                let (a, g, u) = answer_babelea_pack_with_boost(
                                    &engine,
                                    q,
                                    &rec.pack,
                                    &rec.confidence,
                                    budget,
                                    copy_boost,
                                    &cfg,
                                );
                                (a, g, u, 1.0f32)
                            }
                            _ => {
                                let r =
                                    exo.answer_raw_pack(q, &rec.pack, &rec.confidence, budget, &cfg);
                                (r.answer, r.gated, r.used_tokens, r.top_resonance)
                            }
                        }
                    };
                let reader_us = t0.elapsed().as_micros();
                let _ = writeln!(
                    out,
                    "{{\"id\":{},\"query\":{},\"topology\":{},\"agents\":{},\"gated\":{},\"answer\":{},\"injected_tokens\":{},\"budget\":{},\"resonance\":{:.4},\"hits\":{},\"reader_latency_us\":{}}}",
                    json_escape(&rec.id),
                    json_escape(q),
                    json_escape(&topo_label),
                    n_agents,
                    gated,
                    json_escape(&ans),
                    used_toks,
                    budget,
                    res_score,
                    rec.hits,
                    reader_us
                );
                let _ = out.flush();
            }
            if let Some(receiver) = remote_receiver {
                receiver.shutdown();
            }
        }
        "tune" => {
            let qa_file = qa_path.unwrap_or_else(|| {
                eprintln!("error: --qa <bench.jsonl> is required for tune");
                std::process::exit(1);
            });
            let cases = load_qa_bench_jsonl(&qa_file).unwrap_or_else(|e| {
                eprintln!("failed to load QA benchmark {}: {e}", qa_file.display());
                std::process::exit(1);
            });
            let t0 = Instant::now();
            let report = tune_exoskeleton_profile(
                &engine,
                &cases,
                profile,
                budget,
                &cfg,
                tune_rounds.max(1),
            );
            let elapsed_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "[tune cases={} agents={} rounds={} initial_f1={:.4} -> final_f1={:.4} elapsed={:.2}s]",
                report.cases,
                n_agents,
                tune_rounds.max(1),
                report.initial_f1,
                report.final_f1,
                elapsed_s
            );
            if let Some(ref dest) = out_path {
                report.best_profile.save_json(dest).unwrap_or_else(|e| {
                    eprintln!("failed to write profile {}: {e}", dest.display());
                    std::process::exit(1);
                });
                eprintln!("saved tuned MinidoraTuningProfile -> {}", dest.display());
            }
            print!("{}", report.best_profile.to_json_pretty());
        }
        "swarm-init" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required for swarm-init");
                std::process::exit(1);
            });
            let dest = out_path.or(swarm_pod_path).unwrap_or_else(|| {
                eprintln!("error: --out <pod.bswarm> is required for swarm-init");
                std::process::exit(1);
            });
            let t0 = Instant::now();
            let pod = PersistentSwarmPod::build_from_repo(&model, &dir, n_agents).unwrap_or_else(|e| {
                eprintln!("swarm-init error: {e}");
                std::process::exit(1);
            });
            let bytes = pod.save_bswarm(&dest).unwrap_or_else(|e| {
                eprintln!("failed to save .bswarm: {e}");
                std::process::exit(1);
            });
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "initialized {} persistent specialists ({}) -> {} ({:.1} KiB FP16 pod in {:.1}ms)",
                pod.specialists.len(),
                pod.arch_name,
                dest.display(),
                (bytes as f64) / 1024.0,
                elapsed_ms
            );
            for sp in &pod.specialists {
                println!(
                    "  [agent {:2}] domain={:24} slots={}",
                    sp.agent_id,
                    sp.domain,
                    sp.slots.len()
                );
            }
        }
        "swarm-ask" => {
            let pod_file = swarm_pod_path.unwrap_or_else(|| {
                eprintln!("error: --swarm <pod.bswarm> is required for swarm-ask");
                std::process::exit(1);
            });
            if query.is_empty() {
                eprintln!("error: --query <text> is required for swarm-ask");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let mut pod = PersistentSwarmPod::load_bswarm(&pod_file).unwrap_or_else(|e| {
                eprintln!("failed to load {}: {e}", pod_file.display());
                std::process::exit(1);
            });
            let pod_load_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if let Some(ref rem_txt) = remember_text {
                let dir = memory_dir.as_deref().unwrap_or_else(|| {
                    eprintln!("error: --memory <repo_dir> is required with --remember");
                    std::process::exit(1);
                });
                let td = today.as_deref().unwrap_or("2026-12-15");
                let updated = pod
                    .absorb_incremental_text(&model, dir, rem_txt, td)
                    .unwrap_or_else(|e| {
                        eprintln!("incremental remember error: {e}");
                        std::process::exit(1);
                    });
                if updated > 0 {
                    let _ = pod.save_bswarm(&pod_file);
                }
            }

            let t_q = Instant::now();
            let res = pod.query_stigmergic(&engine, &profile, &query, max_waves, budget, &cfg);
            let q_ms = t_q.elapsed().as_secs_f64() * 1000.0;
            let wave_summary: Vec<String> = res
                .activated_agents
                .iter()
                .map(|a| format!("w{}:#{}({},e={:.3})", a.wave, a.agent_id, a.domain, a.gla_energy))
                .collect();
            if remote.is_none() {
                eprintln!(
                    "[stigmergy specialists={} waves_fired={}/{} active={:?} blackboard={:?} pod_load={pod_load_ms:.1}ms exec={q_ms:.1}ms gated={}]",
                    pod.specialists.len(),
                    res.waves_fired,
                    max_waves,
                    wave_summary,
                    res.blackboard_symbols,
                    res.gated
                );
                println!("{}", res.answer);
                return;
            }
            let addr = remote.as_deref().unwrap_or("127.0.0.1:9470");
            let entries: Vec<MemoryEntry> = match memory_dir.as_deref() {
                Some(dir) => load_memory_repo(dir).unwrap_or_else(|e| {
                    eprintln!("load error: {e}");
                    std::process::exit(1);
                }),
                None => Vec::new(),
            };
            let receiver = connect_receiver(
                addr,
                l1_cache_mb,
                max_classification,
                !no_compress,
                auth_token.as_deref(),
            );
            let mut remote_query = query.clone();
            for sym in res.blackboard_symbols.iter().take(4) {
                if !remote_query.contains(sym.as_str()) {
                    remote_query.push(' ');
                    remote_query.push_str(sym);
                }
            }
            let exo = if matches!(decoder, DecoderBackend::Exoskeleton) {
                MinidoraExoskeleton::new(&engine, profile.clone())
            } else {
                MinidoraExoskeleton::new_hybrid(&engine, profile.clone())
            };
            let mut repack_ctrl = RepackController::new(RepackConfig::default());
            let rem_out = exo.answer_with_receiver(
                &remote_query,
                &entries,
                &receiver,
                &domains,
                budget,
                max_classification,
                today.as_deref(),
                audience.as_deref(),
                external_error.as_deref(),
                Some(&mut repack_ctrl),
                &cfg,
            );
            let (answer, gated, source) = select_swarm_remote_answer(&res, &rem_out);
            let remote_epoch = receiver.last_shard_epoch();
            receiver.shutdown();
            let total_ms = t_q.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[stigmergy+remote specialists={} waves_fired={}/{} active={:?} blackboard={:?} remote_query={:?} local_gated={} remote_gated={} remote_res={:.3} remote_slots={} source={} gated={} pod_load={pod_load_ms:.1}ms local_exec={q_ms:.1}ms exec={total_ms:.1}ms addr={addr} epoch={remote_epoch} domains={domains:?}]",
                pod.specialists.len(),
                res.waves_fired,
                max_waves,
                wave_summary,
                res.blackboard_symbols,
                remote_query,
                res.gated,
                rem_out.gated,
                rem_out.top_resonance,
                rem_out.active_slots,
                source,
                gated
            );
            println!("{answer}");
        }
        "vocab-init" => {
            let dest = out_path.or(vocab_pod_path).unwrap_or_else(|| {
                eprintln!("error: --out <vocab.bvocab> is required for vocab-init");
                std::process::exit(1);
            });
            let t0 = Instant::now();
            let empty_dir = PathBuf::from("");
            let repo_ref = memory_dir.as_deref().unwrap_or(empty_dir.as_path());
            let vl = BabeleaVocabLayer::build_from_repo(
                &model,
                repo_ref,
                &vocab_add_specs,
                ridge_lambda,
            )
            .unwrap_or_else(|e| {
                eprintln!("vocab-init error: {e}");
                std::process::exit(1);
            });
            let bytes = vl.save_bvocab(&dest).unwrap_or_else(|e| {
                eprintln!("failed to save .bvocab: {e}");
                std::process::exit(1);
            });
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "initialized Babelea FP16 Vocab Layer ({}) -> {} (entries={}, anchors={}, f16_ridge={} KiB, pod={:.1} KiB in {:.1}ms)",
                vl.arch_name,
                dest.display(),
                vl.entries.len(),
                vl.anchors.len(),
                vl.ridge.byte_len() / 1024,
                (bytes as f64) / 1024.0,
                elapsed_ms
            );
        }
        "vocab-ask" => {
            let Some(ref vl) = vocab_layer else {
                eprintln!("error: --vocab <vocab.bvocab> is required for vocab-ask");
                std::process::exit(1);
            };
            if query.is_empty() {
                eprintln!("error: --query <text> is required for vocab-ask");
                std::process::exit(1);
            }
            if remote.is_none() && memory_dir.is_none() {
                eprintln!("error: --memory <repo_dir> is required for vocab-ask without --remote");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let entries: Vec<MemoryEntry> = match memory_dir.as_deref() {
                Some(dir) => load_memory_repo(dir).unwrap_or_else(|e| {
                    eprintln!("load error: {e}");
                    std::process::exit(1);
                }),
                None => Vec::new(),
            };
            if let Some(ref addr) = remote {
                let receiver = connect_receiver(
                    addr,
                    l1_cache_mb,
                    max_classification,
                    !no_compress,
                    auth_token.as_deref(),
                );
                match decoder {
                    DecoderBackend::Engram => {
                        let (core_premise, evidence_slots) =
                            match receiver.prefetch(&query, &domains, budget_u16(budget)) {
                                Ok(snap) => remote_grounded_slots(
                                    &snap,
                                    &entries,
                                    &query,
                                    &domains,
                                    budget,
                                    max_classification,
                                    today.as_deref(),
                                    audience.as_deref(),
                                    cfg.topology.max_non_shared_slots(),
                                ),
                                Err(_) => {
                                    let inj = inject_within_budget(
                                        &entries,
                                        &query,
                                        budget,
                                        today.as_deref(),
                                        audience.as_deref(),
                                    );
                                    inj.to_grounded_evidence_slots(
                                        cfg.topology.max_non_shared_slots(),
                                    )
                                }
                            };
                        let (ans, jumps) = vl.generate_grounded_vocab_jump(
                            &engine,
                            &core_premise,
                            &evidence_slots,
                            &query,
                            &cfg,
                            copy_boost,
                        );
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[vocab-remote+engram entries={} copy_jumps={jumps} f16_ridge={} agents={n_agents} addr={addr} epoch={} domains={domains:?} slots={} exec={elapsed_ms:.1}ms]",
                            vl.entries.len(),
                            vl.ridge.is_f16(),
                            receiver.last_shard_epoch(),
                            evidence_slots.len()
                        );
                        println!("{ans}");
                    }
                    _ => {
                        let exo = MinidoraExoskeleton::new_hybrid(&engine, profile.clone());
                        let mut repack_ctrl = RepackController::new(RepackConfig::default());
                        let out = exo.answer_with_receiver(
                            &query,
                            &entries,
                            &receiver,
                            &domains,
                            budget,
                            max_classification,
                            today.as_deref(),
                            audience.as_deref(),
                            external_error.as_deref(),
                            Some(&mut repack_ctrl),
                            &cfg,
                        );
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[vocab-remote+hybrid entries={} f16_ridge={} addr={addr} epoch={} domains={domains:?} slots={} res={:.3} gated={} mem_tok={}/{} exec={elapsed_ms:.1}ms]",
                            vl.entries.len(),
                            vl.ridge.is_f16(),
                            receiver.last_shard_epoch(),
                            out.active_slots,
                            out.top_resonance,
                            out.gated,
                            out.used_tokens,
                            budget
                        );
                        println!("{}", out.answer);
                    }
                }
                receiver.shutdown();
                return;
            }
            let inj = inject_within_budget(
                &entries,
                &query,
                budget,
                today.as_deref(),
                audience.as_deref(),
            );
            match decoder {
                DecoderBackend::Engram => {
                    let (core_premise, evidence_slots) =
                        inj.to_grounded_evidence_slots(cfg.topology.max_non_shared_slots());
                    let (ans, jumps) = vl.generate_grounded_vocab_jump(
                        &engine,
                        &core_premise,
                        &evidence_slots,
                        &query,
                        &cfg,
                        copy_boost,
                    );
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[vocab-engram entries={} copy_jumps={jumps} f16_ridge={} agents={n_agents} exec={elapsed_ms:.1}ms]",
                        vl.entries.len(),
                        vl.ridge.is_f16()
                    );
                    println!("{ans}");
                }
                _ => {
                    let exo = MinidoraExoskeleton::new_hybrid(&engine, profile);
                    let out = exo.answer_injection(&query, &inj, &cfg);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[vocab-hybrid entries={} f16_ridge={} slots={} res={:.3} engram_win={} gated={} exec={elapsed_ms:.1}ms]",
                        vl.entries.len(),
                        vl.ridge.is_f16(),
                        out.active_slots,
                        out.top_resonance,
                        out.engram_selected,
                        out.gated
                    );
                    println!("{}", out.answer);
                }
            }
        }
        "repl" => {
            let mut local_entries: Vec<MemoryEntry> = match memory_dir.as_deref() {
                Some(dir) => load_memory_repo(dir).unwrap_or_else(|e| {
                    eprintln!("load error: {e}");
                    std::process::exit(1);
                }),
                None => Vec::new(),
            };
            let _pod: Option<PersistentSwarmPod> = swarm_pod_path.as_deref().map(|pod_file| {
                PersistentSwarmPod::load_bswarm(pod_file).unwrap_or_else(|e| {
                    eprintln!("failed to load {}: {e}", pod_file.display());
                    std::process::exit(1);
                })
            });
            let mut speech_engine: Option<MinidoraSpeechEngine> = None;
            let mut speech_init_error: Option<String> = None;
            if !use_dummy_weights {
                if let Some(st) = loaded_st.as_ref().filter(|s| s.has_prefix("tts.")) {
                    let built =
                        WspJaConfig::resolve_config_path(&w_path, audio_config_path.as_deref())
                            .and_then(|cp| WspJaConfig::load_from_json(&cp))
                            .and_then(|acfg| {
                                MinidoraSpeechEngine::from_safetensors(&model, st, acfg)
                            });
                    match built {
                        Ok(speech) => speech_engine = Some(speech),
                        Err(e) => speech_init_error = Some(e),
                    }
                }
            }
            let receiver: Option<RepresentativeReceiver> = remote.as_deref().map(|addr| {
                connect_receiver(
                    addr,
                    l1_cache_mb,
                    max_classification,
                    !no_compress,
                    auth_token.as_deref(),
                )
            });
            let remote_label = remote.as_deref().unwrap_or("none");
            eprintln!(
                "[repl model={} remote={} domains={domains:?} auth={} ready]",
                w_path.display(),
                remote_label,
                auth_status_label(auth_token.as_deref())
            );
            let _ = io::stderr().flush();
            let exo = if matches!(decoder, DecoderBackend::Hybrid) {
                MinidoraExoskeleton::new_hybrid(&engine, profile.clone())
            } else {
                MinidoraExoskeleton::new(&engine, profile.clone())
            };
            let mut repack_ctrl = RepackController::new(RepackConfig::default());
            let mut turns: usize = 0;
            let stdin = io::stdin();
            for line_res in stdin.lock().lines() {
                let Ok(line) = line_res else { break };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "/quit" || trimmed == "/exit" {
                    break;
                }
                if trimmed == "/stats" {
                    let (epoch, l1_chunks, l1_bytes, connected) = match receiver.as_ref() {
                        Some(r) => {
                            let s = r.stats();
                            (s.shard_epoch, s.l1_chunks, s.l1_arena_bytes, s.connected)
                        }
                        None => (0u32, 0usize, 0usize, false),
                    };
                    println!(
                        "[repl turns={turns} remote={remote_label} domains={domains:?} epoch={epoch} l1_chunks={l1_chunks} l1_bytes={l1_bytes} connected={connected}]"
                    );
                    let _ = io::stdout().flush();
                    continue;
                }
                if trimmed == "/domains" || trimmed.starts_with("/domains ") {
                    let arg = trimmed["/domains".len()..].trim();
                    if arg.is_empty() {
                        eprintln!("error: /domains requires <id,id,...>");
                    } else {
                        match parse_domain_list(arg) {
                            Ok(parsed) => {
                                domains = parsed;
                                println!("[repl domains={domains:?}]");
                            }
                            Err(e) => eprintln!("error: {e}"),
                        }
                    }
                    let _ = io::stdout().flush();
                    continue;
                }
                if trimmed == "/teach" || trimmed.starts_with("/teach ") {
                    let text = trimmed["/teach".len()..].trim();
                    if text.is_empty() {
                        eprintln!("error: /teach requires <text>");
                        let _ = io::stdout().flush();
                        continue;
                    }
                    if let Some(r) = receiver.as_ref() {
                        let d = *domains.first().unwrap_or(&1u16);
                        match r.ingest_remote(d, SlotRole::CurrentFact, 0, text, &[]) {
                            Ok(resp) => println!(
                                "[taught remote domain={} epoch={} added_chunks={}]",
                                d, resp.shard_epoch, resp.added_chunks
                            ),
                            Err(reason) => eprintln!(
                                "error: /teach remote ingest failed: {} (reason={reason:?})",
                                remote_ingest_error_hint(reason)
                            ),
                        }
                    } else if let Some(dir) = memory_dir.as_deref() {
                        let opts = IngestOptions {
                            today_iso: today
                                .clone()
                                .unwrap_or_else(|| "2026-12-14".to_string()),
                            subject_override: None,
                            salience_override: None,
                            audience: audience.clone(),
                            force_core: false,
                            pin: false,
                        };
                        match ingest_raw_text_to_repo(dir, text, &opts) {
                            Ok(_) => match load_memory_repo(dir) {
                                Ok(entries) => {
                                    local_entries = entries;
                                    println!(
                                        "[taught local entries={}]",
                                        local_entries.len()
                                    );
                                }
                                Err(e) => eprintln!(
                                    "error: /teach local reload failed: {e}"
                                ),
                            },
                            Err(e) => eprintln!("error: /teach local ingest failed: {e}"),
                        }
                    } else {
                        eprintln!("error: /teach requires --remote <addr> or --memory <repo_dir>");
                    }
                    let _ = io::stdout().flush();
                    continue;
                }
                if trimmed == "/speak" || trimmed.starts_with("/speak ") {
                    let rest = trimmed["/speak".len()..].trim();
                    let Some((out_wav, kana)) = parse_speak_command(rest) else {
                        eprintln!("error: usage: /speak <out.wav> <kana_text>");
                        let _ = io::stdout().flush();
                        continue;
                    };
                    if let Some(ref speech) = speech_engine {
                        match speech.speak_to_wav(
                            &kana,
                            &out_wav,
                            speak_speed,
                            speak_pitch,
                            cfg.seed,
                        ) {
                            Ok((samples, sample_rate)) => {
                                let duration_ms = if sample_rate == 0 {
                                    0.0
                                } else {
                                    (samples as f64) * 1000.0 / (sample_rate as f64)
                                };
                                println!(
                                    "[spoke {} samples={samples} ms={duration_ms:.1}]",
                                    out_wav.display()
                                );
                            }
                            Err(e) => eprintln!("error: /speak failed: {e}"),
                        }
                    } else if let Some(ref err) = speech_init_error {
                        eprintln!("error: /speak unavailable: {err}");
                    } else {
                        eprintln!(
                            "error: /speak requires Minidora-Audio weights with tts.* tensors"
                        );
                    }
                    let _ = io::stdout().flush();
                    continue;
                }
                if trimmed.starts_with('/') {
                    eprintln!(
                        "error: unknown repl command '{}'",
                        trimmed.split_whitespace().next().unwrap_or(trimmed)
                    );
                    continue;
                }
                let t0 = Instant::now();
                let (ans, gated, used_toks, res_score, slots, source): (
                    String,
                    bool,
                    usize,
                    f32,
                    usize,
                    &'static str,
                ) = match decoder {
                    DecoderBackend::Engram => {
                        let (core_premise, evidence_slots) = match receiver.as_ref() {
                            Some(r) => {
                                match r.prefetch(trimmed, &domains, budget_u16(budget)) {
                                    Ok(snap) => remote_grounded_slots(
                                        &snap,
                                        &local_entries,
                                        trimmed,
                                        &domains,
                                        budget,
                                        max_classification,
                                        today.as_deref(),
                                        audience.as_deref(),
                                        cfg.topology.max_non_shared_slots(),
                                    ),
                                    Err(_) => {
                                        let inj = inject_within_budget(
                                            &local_entries,
                                            trimmed,
                                            budget,
                                            today.as_deref(),
                                            audience.as_deref(),
                                        );
                                        inj.to_grounded_evidence_slots(
                                            cfg.topology.max_non_shared_slots(),
                                        )
                                    }
                                }
                            }
                            None => {
                                let inj = inject_within_budget(
                                    &local_entries,
                                    trimmed,
                                    budget,
                                    today.as_deref(),
                                    audience.as_deref(),
                                );
                                inj.to_grounded_evidence_slots(
                                    cfg.topology.max_non_shared_slots(),
                                )
                            }
                        };
                        let (text, _jumps) = match vocab_layer.as_ref() {
                            Some(vl) => vl.generate_grounded_vocab_jump(
                                &engine,
                                &core_premise,
                                &evidence_slots,
                                trimmed,
                                &cfg,
                                copy_boost,
                            ),
                            None => (
                                engine.generate_grounded(
                                    &core_premise,
                                    &evidence_slots,
                                    trimmed,
                                    &cfg,
                                    copy_boost,
                                ),
                                0,
                            ),
                        };
                        let used = estimate_o200k_tokens(&core_premise);
                        let source = if receiver.is_some() {
                            "remote+engram"
                        } else {
                            "engram"
                        };
                        (text, false, used, 0.0f32, evidence_slots.len(), source)
                    }
                    DecoderBackend::Raw => {
                        let slot_texts: Vec<String> = match receiver.as_ref() {
                            Some(r) => {
                                match r.prefetch(trimmed, &domains, budget_u16(budget)) {
                                    Ok(snap) => remote_grounded_slots(
                                        &snap,
                                        &local_entries,
                                        trimmed,
                                        &domains,
                                        budget,
                                        max_classification,
                                        today.as_deref(),
                                        audience.as_deref(),
                                        cfg.topology.max_non_shared_slots(),
                                    )
                                    .1
                                    .into_iter()
                                    .map(|(text, _)| text)
                                    .collect(),
                                    Err(_) => inject_within_budget(
                                        &local_entries,
                                        trimmed,
                                        budget,
                                        today.as_deref(),
                                        audience.as_deref(),
                                    )
                                    .to_non_shared_swarm_slots(
                                        cfg.topology.max_non_shared_slots(),
                                    ),
                                }
                            }
                            None => inject_within_budget(
                                &local_entries,
                                trimmed,
                                budget,
                                today.as_deref(),
                                audience.as_deref(),
                            )
                            .to_non_shared_swarm_slots(cfg.topology.max_non_shared_slots()),
                        };
                        let aligned = build_aligned_assistant_prompt_for_model(&model, trimmed);
                        let text =
                            engine.generate_with_non_shared_contexts(&slot_texts, &aligned, &cfg);
                        let used = estimate_o200k_tokens(&slot_texts.join("\n"));
                        let slots = slot_texts.len();
                        let source = if receiver.is_some() { "remote+raw" } else { "raw" };
                        (text, false, used, 0.0f32, slots, source)
                    }
                    _ => {
                        if let Some(r) = receiver.as_ref() {
                            let out = exo.answer_with_receiver(
                                trimmed,
                                &local_entries,
                                r,
                                &domains,
                                budget,
                                max_classification,
                                today.as_deref(),
                                audience.as_deref(),
                                external_error.as_deref(),
                                Some(&mut repack_ctrl),
                                &cfg,
                            );
                            let source = if matches!(decoder, DecoderBackend::Hybrid) {
                                "remote+hybrid"
                            } else {
                                "remote+exoskeleton"
                            };
                            (
                                out.answer,
                                out.gated,
                                out.used_tokens,
                                out.top_resonance,
                                out.active_slots,
                                source,
                            )
                        } else {
                            let inj = inject_within_budget(
                                &local_entries,
                                trimmed,
                                budget,
                                today.as_deref(),
                                audience.as_deref(),
                            );
                            let out = exo.answer_injection(trimmed, &inj, &cfg);
                            let source = if matches!(decoder, DecoderBackend::Hybrid) {
                                "local+hybrid"
                            } else {
                                "local+exoskeleton"
                            };
                            (
                                out.answer,
                                out.gated,
                                out.used_tokens,
                                out.top_resonance,
                                out.active_slots,
                                source,
                            )
                        }
                    }
                };
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                turns += 1;
                let epoch = receiver.as_ref().map(|r| r.last_shard_epoch()).unwrap_or(0);
                eprintln!(
                    "[repl+{source} turn={turns} model={} addr={remote_label} epoch={epoch} domains={domains:?} agents={n_agents} slots={slots} mem_tok={used_toks}/{budget} res={res_score:.3} gated={gated} exec={elapsed_ms:.1}ms]",
                    w_path.display()
                );
                println!("{ans}");
                let _ = io::stdout().flush();
            }
            if let Some(r) = receiver.as_ref() {
                r.shutdown();
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            print_usage();
            std::process::exit(1);
        }
    }
}

fn parse_agent_list(raw: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let n: usize = trimmed
            .parse()
            .map_err(|_| format!("invalid agent count '{trimmed}' in --agents"))?;
        if n == 0 {
            return Err("agent count must be >= 1".to_string());
        }
        out.push(n);
    }
    if out.is_empty() {
        return Err("--agents requires at least one integer >= 1".to_string());
    }
    Ok(out)
}

fn parse_domain_list(raw: &str) -> Result<Vec<u16>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let d: u16 = trimmed
            .parse()
            .map_err(|_| format!("invalid domain id '{trimmed}' in --domains"))?;
        out.push(d);
    }
    if out.is_empty() {
        return Err("--domains requires at least one integer in 0..=65535".to_string());
    }
    Ok(out)
}

fn budget_u16(budget: usize) -> u16 {
    budget.clamp(1, u16::MAX as usize) as u16
}

fn resolve_auth_token(explicit: Option<String>, env_value: Option<String>) -> Option<String> {
    match explicit {
        Some(token) if !token.is_empty() => Some(token),
        Some(_) => None,
        None => env_value.filter(|token| !token.is_empty()),
    }
}

fn auth_status_label(token: Option<&str>) -> &'static str {
    if token.is_some() {
        "enabled"
    } else {
        "none"
    }
}

fn remote_ingest_error_hint(reason: RemoteFallbackReason) -> &'static str {
    match reason {
        RemoteFallbackReason::IoDisconnected => {
            "remote server unreachable or authentication failed"
        }
        RemoteFallbackReason::ProtocolError => {
            "server rejected the write (read-only, unauthorized, or invalid request)"
        }
        RemoteFallbackReason::Timeout => "remote server timed out",
        RemoteFallbackReason::CircuitOpen => {
            "receiver circuit breaker is open after repeated failures"
        }
        RemoteFallbackReason::ChecksumMismatch => "response checksum mismatch",
        RemoteFallbackReason::InsufficientEvidence | RemoteFallbackReason::ZeroHits => {
            "remote server returned no usable response"
        }
    }
}

fn parse_speak_command(rest: &str) -> Option<(PathBuf, String)> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return None;
    }
    let split_at = trimmed
        .char_indices()
        .find(|(_, c)| c.is_whitespace())
        .map(|(i, _)| i)?;
    let out = trimmed[..split_at].trim();
    let kana = trimmed[split_at..].trim();
    if out.is_empty() || kana.is_empty() {
        return None;
    }
    Some((PathBuf::from(out), kana.to_string()))
}

fn select_swarm_remote_answer(
    local: &StigmergicOutput,
    remote: &ExoskeletonOutput,
) -> (String, bool, &'static str) {
    if local.gated && !remote.gated {
        return (remote.answer.clone(), false, "remote");
    }
    if !local.gated && remote.gated {
        return (local.answer.clone(), false, "local");
    }
    if local.gated {
        return (local.answer.clone(), true, "local");
    }
    let local_trim = local.answer.trim();
    let remote_trim = remote.answer.trim();
    if local_trim.is_empty() && !remote_trim.is_empty() {
        return (remote.answer.clone(), false, "remote");
    }
    if !remote_trim.is_empty() && remote_trim != local_trim {
        let supplemented = format!("{}\n{}", local.answer.trim_end(), remote_trim);
        return (supplemented, false, "local+remote");
    }
    (local.answer.clone(), false, "local")
}

fn connect_receiver(
    addr: &str,
    l1_cache_mb: usize,
    max_classification: u8,
    compress: bool,
    auth_token: Option<&str>,
) -> RepresentativeReceiver {
    let rcfg = ReceiverConfig {
        addr: addr.to_string(),
        max_cache_bytes: l1_cache_mb.saturating_mul(1024 * 1024).max(64 * 1024),
        max_classification,
        compress,
        auth_token: auth_token.map(str::to_owned),
        ..ReceiverConfig::default()
    };
    let receiver = RepresentativeReceiver::start(rcfg);
    // The TCP connect manager runs off-thread; wait briefly so the first
    // request does not race an unestablished connection or auth handshake.
    let deadline = Instant::now() + Duration::from_millis(250);
    while !receiver.stats().connected && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    receiver
}

#[allow(clippy::too_many_arguments)]
fn remote_grounded_slots(
    snap: &L1CacheSnapshot,
    local_entries: &[MemoryEntry],
    query: &str,
    domains: &[u16],
    budget: usize,
    max_classification: u8,
    today_iso: Option<&str>,
    audience_filter: Option<&str>,
    max_slots: usize,
) -> (String, Vec<(String, bool)>) {
    let limit = max_slots.max(1);
    let remote_chunks: Vec<(&CachedChunkMeta, &[[u8; 3]])> = snap
        .select_chunks_for_domains(domains, max_classification, limit)
        .into_iter()
        .filter_map(|i| {
            snap.chunks
                .get(i)
                .map(|meta| (meta, snap.chunk_pixels(meta)))
        })
        .collect();
    let merged = merge_four_layers_within_budget(
        local_entries,
        &remote_chunks,
        query,
        budget,
        max_classification,
        today_iso,
        audience_filter,
    );
    let core_fused = merged.core_fused;
    let slots = merged
        .ordered_items
        .into_iter()
        .take(limit)
        .map(|(text, role, _, _)| (text, role != SlotRole::Intention))
        .collect();
    (core_fused, slots)
}

/// `(text tensors, text params, speech tensors, speech params)` split of a safetensors file.
fn tts_tensor_report(st: &SafeTensors) -> (usize, usize, usize, usize) {
    let mut text_n = 0usize;
    let mut text_p = 0usize;
    let mut speech_n = 0usize;
    let mut speech_p = 0usize;
    for (name, t) in st.tensors.iter() {
        if name.starts_with("tts.") {
            speech_n += 1;
            speech_p += t.numel();
        } else {
            text_n += 1;
            text_p += t.numel();
        }
    }
    (text_n, text_p, speech_n, speech_p)
}

fn dummy_pnrlm4_model() -> Pnrlm4Model {
    let mut blocks = Vec::with_capacity(NL);
    for l in 0..NL {
        let sign = if l % 2 == 0 { 1.0 } else { -1.0 };
        blocks.push(Pnrlm4Block {
            a: [0.5; E],
            n1: [1.0; E],
            n2: [1.0; E],
            wi: WeightBuf::F32(vec![0.01 * sign; E * E]),
            wo: WeightBuf::F32(vec![0.01 * sign; E * E]),
            u_kern: vec![0.05; NH * RK * HD],
            w_kern: vec![0.05; NH * RK * HD],
            wgu: WeightBuf::F32(vec![0.01; 2 * MF * E]),
            wd: WeightBuf::F32(vec![0.01; E * MF]),
        });
    }
    let blocks: [Pnrlm4Block; NL] = blocks.try_into().expect("NL blocks");
    let mut br = [0.0f32; V];
    let mut bg = [0.0f32; V];
    let mut bb = [0.0f32; V];
    br[b'a' as usize] = 4.0;
    bg[b'b' as usize] = 4.0;
    bb[b'c' as usize] = 4.0;

    Pnrlm4Model {
        e0: vec![0.01; V * E],
        e1: vec![0.01; V * E],
        e2: vec![0.01; V * E],
        blocks,
        nf: [1.0; E],
        gla_adapter: None,
        cr: vec![0.01; V * E],
        cg: vec![0.01; V * E],
        wr: vec![0.01; V * E],
        br,
        wg: vec![0.01; V * E],
        bg,
        wb: vec![0.01; V * E],
        bb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_agent_list() {
        assert_eq!(parse_agent_list("16,64,256").unwrap(), vec![16, 64, 256]);
        assert_eq!(parse_agent_list(" 8 ").unwrap(), vec![8]);
        assert!(parse_agent_list("0").is_err());
        assert!(parse_agent_list("").is_err());
        assert!(parse_agent_list("abc").is_err());
    }

    #[test]
    fn test_bench_dummy_model_smoke() {
        let model = dummy_pnrlm4_model();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig {
            topology: SwarmTopology::with_agents_and_fanout(4, DEFAULT_TREE_FANOUT).unwrap(),
            max_pixels: 4,
            ..SwarmConfig::default()
        };
        let out = engine.generate_with_non_shared_contexts(&[], "bench", &cfg);
        assert!(!out.is_empty());
    }

    #[test]
    fn test_resolve_auth_token_prefers_explicit_then_env() {
        assert_eq!(
            resolve_auth_token(Some("cli".to_string()), Some("env".to_string())),
            Some("cli".to_string())
        );
        assert_eq!(
            resolve_auth_token(None, Some("env".to_string())),
            Some("env".to_string())
        );
        assert_eq!(resolve_auth_token(None, Some(String::new())), None);
        assert_eq!(resolve_auth_token(Some(String::new()), Some("env".to_string())), None);
        assert_eq!(resolve_auth_token(None, None), None);
    }

    #[test]
    fn test_auth_status_label_never_exposes_token() {
        assert_eq!(auth_status_label(Some("secret-token")), "enabled");
        assert_eq!(auth_status_label(None), "none");
        assert!(!auth_status_label(Some("secret-token")).contains("secret"));
    }

    #[test]
    fn test_parse_speak_command() {
        let (path, kana) = parse_speak_command("out.wav ドウゾ").unwrap();
        assert_eq!(path, PathBuf::from("out.wav"));
        assert_eq!(kana, "ドウゾ");
        assert!(parse_speak_command("").is_none());
        assert!(parse_speak_command("only.wav").is_none());
        assert!(parse_speak_command("out.wav   ").is_none());
    }

    fn swarm_local(answer: &str, gated: bool) -> StigmergicOutput {
        StigmergicOutput {
            answer: answer.to_string(),
            gated,
            waves_fired: 1,
            activated_agents: Vec::new(),
            blackboard_symbols: Vec::new(),
            used_tokens: 0,
        }
    }

    fn swarm_remote(answer: &str, gated: bool, resonance: f32) -> ExoskeletonOutput {
        ExoskeletonOutput {
            answer: answer.to_string(),
            gated,
            used_tokens: 0,
            active_slots: 1,
            top_resonance: resonance,
            winning_cohort: 0,
            engram_selected: false,
        }
    }

    #[test]
    fn test_select_swarm_remote_answer() {
        let (ans, gated, source) =
            select_swarm_remote_answer(&swarm_local("x", true), &swarm_remote("r", false, 0.9));
        assert_eq!((ans.as_str(), gated, source), ("r", false, "remote"));

        let (ans, gated, source) =
            select_swarm_remote_answer(&swarm_local("l", false), &swarm_remote("r", true, 0.1));
        assert_eq!((ans.as_str(), gated, source), ("l", false, "local"));

        let (ans, gated, source) =
            select_swarm_remote_answer(&swarm_local("l", false), &swarm_remote("l", false, 0.2));
        assert_eq!((ans.as_str(), gated, source), ("l", false, "local"));

        let (ans, gated, source) =
            select_swarm_remote_answer(&swarm_local("l", false), &swarm_remote("r", false, 0.2));
        assert_eq!((ans.as_str(), gated, source), ("l\nr", false, "local+remote"));

        let (ans, gated, source) =
            select_swarm_remote_answer(&swarm_local("l", true), &swarm_remote("r", true, 0.2));
        assert_eq!((ans.as_str(), gated, source), ("l", true, "local"));
    }
}
