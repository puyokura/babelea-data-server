//! `babelea-minidora` (`v0.8.1`): Zero-dependency Rust Minidora-dedicated deterministic
//! Exoskeleton, Attention-Free Byte-RGB Engram Copy-Pointer, & Arbitrary-$N$ Swarm Reader
//! (`N = 1 .. ∞`) powered by a built-in **Neveremem 100-token deterministic memory engine**
//! for 100% frozen `summerAIO/minidora` (`PNRLM4ForByteRGB`, 3,420,160 shared parameters).

pub mod audio;
pub mod babelea;
pub mod code_ast;
pub mod dataset_server;
pub mod engram;
pub mod exoskeleton;
pub mod l1_cache;
pub mod net_proto;
pub mod neveremem;
pub mod pnrlm4;
pub mod reasoning;
pub mod receiver;
pub mod repack;
pub mod safetensors;
pub mod stigmergy;
pub mod swarm;
pub mod vocab_layer;

#[cfg(test)]
mod tests {
    use super::babelea::{
        is_gated_insufficient, parse_babelea_jsonl_line, split_pack_into_non_shared_slots,
        INSUFFICIENT_MARKER,
    };
    use super::exoskeleton::{
        extract_content_units, extract_topic_prefix, grounded_answer_f1, parse_qa_bench_line,
        MinidoraExoskeleton, MinidoraTuningProfile, SlotRole, StyleRegister,
    };
    use super::neveremem::{
        days_to_iso, estimate_o200k_tokens, inject_within_budget, parse_entry_markdown,
        parse_iso_days, Depth, EntryType, InjectionPack, DEFAULT_NEVEREMEM_BUDGET,
    };
    use super::pnrlm4::{
        align_utf8_rgb3, decode_valid_utf8_prefix, pack_aligned_rgb3, pack_utf8_to_pixels,
        rms_norm_256, Pnrlm4Block, Pnrlm4Model, WeightBuf, XorShift64, E, HD, MF, NH, NL, RK, V,
    };
    use super::safetensors::SafeTensors;
    use super::swarm::{
        agent_noise_schedule, assign_agent_cohort, balanced_cluster_ranges,
        linear_time_cosine_centrality, zero_shot_fuse_slice, RlConsensusMixer, SwarmConfig,
        SwarmEngine, SwarmTopology,
    };
    use std::path::Path;

    fn dummy_frozen_minidora() -> Pnrlm4Model {
        let mut blocks_vec = Vec::with_capacity(NL);
        for l in 0..NL {
            let mut a = [0.22f32; E];
            for d in 0..6 {
                a[d + l] = 0.985;
            }
            blocks_vec.push(Pnrlm4Block {
                a,
                n1: [1.0; E],
                n2: [1.0; E],
                wi: WeightBuf::F32(vec![0.01; E * E]),
                wo: WeightBuf::F32(vec![0.01; E * E]),
                u_kern: vec![0.01; NH * RK * HD],
                w_kern: vec![0.01; NH * RK * HD],
                wgu: WeightBuf::F32(vec![0.01; 2 * MF * E]),
                wd: WeightBuf::F32(vec![0.01; E * MF]),
            });
        }
        Pnrlm4Model {
            e0: vec![0.02; V * E],
            e1: vec![0.02; V * E],
            e2: vec![0.02; V * E],
            blocks: blocks_vec.try_into().unwrap(),
            nf: [1.0; E],
            gla_adapter: None,
            cr: vec![0.01; V * E],
            cg: vec![0.01; V * E],
            wr: vec![0.01; V * E],
            br: [0.0; V],
            wg: vec![0.01; V * E],
            bg: [0.0; V],
            wb: vec![0.01; V * E],
            bb: [0.0; V],
        }
    }

    #[test]
    fn test_utf8_pixel_packing_and_lossless_rgb3_alignment() {
        let text = "雨が降ったら";
        let (px, rem) = pack_utf8_to_pixels(text.as_bytes());
        assert_eq!(px.len(), 6);
        assert!(rem.is_empty());

        let mixed = "入館料は8ドルである。";
        assert_ne!(mixed.len() % 3, 0);
        let aligned = align_utf8_rgb3(mixed.as_bytes());
        assert_eq!(aligned.len() % 3, 0);
        let recovered = std::str::from_utf8(&aligned).unwrap().trim_end();
        assert_eq!(recovered, mixed);
        assert_eq!(pack_aligned_rgb3(mixed).len() * 3, aligned.len());

        let full = "東京".as_bytes();
        let chopped = &full[..5];
        assert_eq!(decode_valid_utf8_prefix(chopped), "東");
    }

    #[test]
    fn test_safetensors_f32_roundtrip() {
        let header = r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"__metadata__":{"format":"pt"}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        for v in [1.5f32, -2.0, 3.25, 4.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let st = SafeTensors::from_bytes(&buf).expect("parse safetensors");
        assert_eq!(st.total_params(), 4);
        let t = st.require("a", &[2, 2]).expect("tensor a");
        assert_eq!(t, &[1.5, -2.0, 3.25, 4.0]);
    }

    #[test]
    fn test_neveremem_frontmatter_stripping_and_temporal_grounding() {
        let md = "\
---
id: trip-kyoto
type: episode
subject: counterpart
updated: 2026-12-10
event_date: 2026-12-10
salience: 4
status: active
related: [likes-spicy]
depth: surface
---

# 見出しは剥がされる
昨日京都の宿を予約した。
";
        let entry = parse_entry_markdown(md, Path::new("entries/trip-kyoto.md")).unwrap();
        assert_eq!(entry.id, "trip-kyoto");
        assert_eq!(entry.etype, EntryType::Episode);
        assert_eq!(entry.depth, Depth::Surface);
        assert!(!entry.body.contains("見出し"));
        assert!(!entry.body.contains("id:"));
        assert!(
            entry.body.contains("[2026-12-09]"),
            "unexpected body: {}",
            entry.body
        );
    }

    #[test]
    fn test_neveremem_strict_100_token_budget_and_core_fusion() {
        let core1 = parse_entry_markdown(
            "---\nid: c1\ntype: fact\nsubject: self\nupdated: 2026-12-14\nsalience: 5\nstatus: active\nrelated: []\ndepth: core\n---\n私は落ち着いた口調で話す。\n",
            Path::new("c1.md"),
        )
        .unwrap();
        let core2 = parse_entry_markdown(
            "---\nid: c2\ntype: fact\nsubject: self\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\ndepth: core\n---\n舞台は愛知県の豊田である。\n",
            Path::new("c2.md"),
        )
        .unwrap();
        let mut entries = vec![core1, core2];
        for i in 0..12 {
            let md = format!(
                "---\nid: f{i}\ntype: fact\nsubject: counterpart\nupdated: 2026-12-14\nsalience: 3\nstatus: active\nrelated: []\n---\n京都旅行の第{i}候補として嵐山の温泉旅館を検討している。\n"
            );
            entries.push(parse_entry_markdown(&md, Path::new("f.md")).unwrap());
        }
        let intent = parse_entry_markdown(
            "---\nid: int1\ntype: intention\nsubject: self\nupdated: 2026-12-14\nsalience: 5\nstatus: active\nrelated: []\n---\n次に京都の話題が出たら嵐山の宿を提案するつもりだ。\n",
            Path::new("int1.md"),
        )
        .unwrap();
        entries.push(intent);

        let pack = inject_within_budget(
            &entries,
            "京都旅行の宿はどこにする？",
            DEFAULT_NEVEREMEM_BUDGET,
            Some("2026-12-14"),
            None,
        );

        assert!(pack.used_tokens <= DEFAULT_NEVEREMEM_BUDGET);
        assert_eq!(
            pack.core_fused,
            "私は落ち着いた口調で話す。舞台は愛知県の豊田である。"
        );
        let prose = pack.to_unlabeled_prose();
        assert!(!prose.contains("記憶:"));
        assert!(estimate_o200k_tokens(&prose) <= DEFAULT_NEVEREMEM_BUDGET);

        let slots = pack.to_non_shared_swarm_slots(8);
        assert!(!slots.is_empty() && slots.len() <= 8);
    }

    #[test]
    fn test_neveremem_digit_and_negation_conflict_not_deduped() {
        let e1 = parse_entry_markdown(
            "---\nid: p1\ntype: fact\nsubject: world\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\n---\n博物館の入館料は4ドルである。\n",
            Path::new("p1.md"),
        )
        .unwrap();
        let e2 = parse_entry_markdown(
            "---\nid: p2\ntype: fact\nsubject: world\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\n---\n博物館の入館料は8ドルである。\n",
            Path::new("p2.md"),
        )
        .unwrap();
        let e3 = parse_entry_markdown(
            "---\nid: p3\ntype: fact\nsubject: world\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\n---\n博物館の入館料は無料ではない。\n",
            Path::new("p3.md"),
        )
        .unwrap();

        let pack = inject_within_budget(&[e1, e2, e3], "博物館の入館料", 100, None, None);
        assert_eq!(pack.items.len(), 3);
    }

    #[test]
    fn test_iso_calendar_roundtrip() {
        let d = parse_iso_days("2026-12-14").unwrap();
        assert_eq!(days_to_iso(d), "2026-12-14");
        assert_eq!(days_to_iso(d - 1), "2026-12-13");
    }

    #[test]
    fn test_babelea_pack_unlabeled_slot_splitting_arbitrary_n() {
        let pack = "[CURRENT] サーバー移転先は東京リージョン\n[PAST] 旧拠点は大阪リージョン\n予算上限は月額5万円 | 担当者は佐藤";
        let slots = split_pack_into_non_shared_slots(pack, 16);
        assert_eq!(slots.len(), 4);
        for s in &slots {
            assert!(!s.contains("[CURRENT]"));
            assert!(!s.contains("根拠:"));
        }
    }

    #[test]
    fn test_babelea_pack_preserves_text_without_search_terms() {
        let slots = split_pack_into_non_shared_slots("おはよう\nこんにちは\nおはよう", 8);
        assert_eq!(slots, vec!["おはよう\n", "こんにちは\n"]);
    }

    #[test]
    fn test_u4_insufficient_gate_and_jsonl() {
        assert!(is_gated_insufficient(INSUFFICIENT_MARKER, "high"));
        let line = r#"{"id":"q-1","query":"Q","pack":"P","tokens":5,"hits":1,"confidence":"high","answer":"A","abstain":false}"#;
        let rec = parse_babelea_jsonl_line(line).unwrap();
        assert_eq!(rec.id, "q-1");
        assert_eq!(rec.answer, "A");
        assert!(!rec.abstain);
    }

    #[test]
    fn test_linear_time_centrality_matches_exact_quadratic_for_any_n() {
        let mut rng = XorShift64::new(1234);
        for n in [2usize, 5, 17, 73] {
            let mut vecs = vec![[0.0f32; E]; n];
            for v in &mut vecs {
                for x in v.iter_mut() {
                    *x = rng.next_f32() * 2.0 - 1.0;
                }
            }
            let mut fast = vec![0.0f32; n];
            linear_time_cosine_centrality(&vecs, &mut fast);

            let mut unit = vec![[0.0f32; E]; n];
            for i in 0..n {
                let norm = vecs[i].iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-6;
                for d in 0..E {
                    unit[i][d] = vecs[i][d] / norm;
                }
            }
            for i in 0..n {
                let mut s = 0.0f32;
                for j in 0..n {
                    let dot: f32 = (0..E).map(|d| unit[i][d] * unit[j][d]).sum();
                    s += dot;
                }
                let exact = s / (n as f32);
                assert!((fast[i] - exact).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_arbitrary_swarm_topologies_and_balanced_prime_trees() {
        assert_eq!(SwarmTopology::parse("1").unwrap().num_agents(), 1);
        assert_eq!(SwarmTopology::parse("17").unwrap().num_agents(), 17);
        assert_eq!(SwarmTopology::parse("flat:100").unwrap().num_agents(), 100);
        assert_eq!(
            SwarmTopology::parse("auto:250:10").unwrap().num_agents(),
            250
        );
        assert_eq!(SwarmTopology::parse("12x5").unwrap().num_agents(), 60);
        assert_eq!(SwarmTopology::parse("3/8/8").unwrap().num_agents(), 64);

        let ranges = balanced_cluster_ranges(17, 8);
        let sizes: Vec<usize> = ranges.iter().map(|(s, e)| e - s).collect();
        assert_eq!(sizes, vec![5, 6, 6]);

        let mixer = RlConsensusMixer {
            w_score: vec![0.01; E],
            w_gate: vec![0.0; E * E],
            w_msg: vec![0.0; E * E],
            temperature: 4.0,
        };
        for m in [1usize, 3, 19, 100] {
            let mut group = vec![[0.0f32; E]; m];
            for item in &mut group {
                item[0] = 1.0;
            }
            if m >= 5 {
                group[m - 1][0] = 0.0;
                group[m - 1][1] = -10.0;
            }
            let z_out = zero_shot_fuse_slice(&group, 2);
            let rl_out = mixer.fuse_slice(&group, 2);
            assert!(z_out[0] > 0.80);
            assert!(rl_out[0] > 0.80);
        }
    }

    #[test]
    fn test_cohort_assignment_and_anchor_noise_schedule() {
        let mut anchors = 0;
        for ag in 0..19 {
            let (slot, rank, clen) = assign_agent_cohort(ag, 19, 4);
            assert!(slot < 4);
            assert!(clen >= 4);
            let n = agent_noise_schedule(ag, 19, 4, 0.04);
            if rank == 0 {
                assert_eq!(n, 0.0);
                anchors += 1;
            } else {
                assert!(n > 0.0);
            }
        }
        assert_eq!(anchors, 4);

        let w = [1.0f32; E];
        let x = [0.5f32; E];
        let mut out = [0.0f32; E];
        rms_norm_256(&x, &w, &mut out);
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / (E as f32);
        assert!((mean_sq - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_exoskeleton_tone_separation_temporal_polarity_and_arbitrary_n() {
        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let profile = MinidoraTuningProfile::default();
        let json = profile.to_json_pretty();
        assert_eq!(MinidoraTuningProfile::from_json_str(&json).unwrap(), profile);

        let exo = MinidoraExoskeleton::new(&engine, profile);
        assert_eq!(exo.slow_channel_count(), 24);

        let inj = InjectionPack {
            core_fused: "私は簡潔で落ち着いた丁寧な日本語で話す。舞台は愛知県の豊田である。".into(),
            items: vec![
                "玄関の傘立てに青い折りたたみ傘を常備している。".into(),
                "雨の日の外出の話題が出たら折りたたみ傘を持っていくよう気にかけるつもりだ。".into(),
            ],
            typed_items: vec![
                (
                    "玄関の傘立てに青い折りたたみ傘を常備している。".into(),
                    EntryType::Fact,
                ),
                (
                    "雨の日の外出の話題が出たら折りたたみ傘を持っていくよう気にかけるつもりだ。".into(),
                    EntryType::Intention,
                ),
            ],
            settled_flags: vec![false, false],
            used_tokens: 80,
            selected_ids: vec!["c1".into(), "f1".into(), "i1".into()],
        };
        let compiled = exo.compile_from_injection(&inj, "雨が降ったらどうする？");
        assert_eq!(compiled.style, StyleRegister::PoliteJa);
        assert!(!compiled
            .slots
            .iter()
            .any(|s| s.text.contains("日本語で話す")));
        assert!(compiled
            .slots
            .iter()
            .any(|s| s.role == SlotRole::Intention));

        let cfg = SwarmConfig {
            topology: SwarmTopology::parse("17").unwrap(),
            ..SwarmConfig::default()
        };

        let loc_ans = exo.answer_injection("傘はどこにありますか？", &inj, &cfg);
        assert!(
            loc_ans.answer.contains("玄関の傘立て"),
            "got: {}",
            loc_ans.answer
        );

        let pack = "[CURRENT] 本番環境は東京リージョンで稼働している。<|endoftext|>[PAST] 旧環境は大阪リージョンだった。";
        let curr_ans = exo.answer_raw_pack("本番環境はどこで動いていますか？", pack, "high", 100, &cfg);
        assert!(!curr_ans.gated);
        assert!(
            curr_ans.answer.contains("東京リージョン"),
            "got: {}",
            curr_ans.answer
        );

        let past_ans = exo.answer_raw_pack("旧環境はどこでしたか？", pack, "high", 100, &cfg);
        assert!(!past_ans.gated);
        assert!(
            past_ans.answer.contains("大阪リージョン"),
            "got: {}",
            past_ans.answer
        );

        let u4_out = exo.answer_raw_pack("火星の重力加速度はいくつですか？", pack, "high", 100, &cfg);
        assert!(u4_out.gated);
    }

    #[test]
    fn test_topic_prefix_and_bench_metrics() {
        assert_eq!(
            extract_topic_prefix("本番環境はどこで動いていますか？"),
            "本番環境は"
        );
        assert_eq!(
            extract_topic_prefix("博物館の入館料はいくらですか？"),
            "博物館の入館料は"
        );
        let units = extract_content_units("雨が降ったらどうする？");
        assert!(units.contains(&"雨".to_string()));
        assert!(
            grounded_answer_f1(
                "本番環境は東京リージョンです。",
                "本番環境は東京リージョンで稼働しています。"
            ) > 0.65
        );

        let case = parse_qa_bench_line(
            r#"{"id":"b1","query":"Q","pack":"P","answer":"A","abstain":false}"#,
        )
        .unwrap();
        assert_eq!(case.gold_answer, "A");
    }

    #[test]
    fn test_babelea_endoftext_delimiter_and_rgb_alignment() {
        let bpack_out = "本番サーバーは東京へ移行した。<|endoftext|>旧サーバーは大阪であった。";
        let inj = super::neveremem::compress_raw_pack_to_budget(bpack_out, "本番サーバー", 100);
        assert_eq!(inj.items.len(), 2);
        assert!(!inj.items[0].contains("endoftext"));
        for q in ["雨が降ったら？", "APIのリージョンは？", "x"] {
            let p = super::engram::build_aligned_assistant_prompt(q);
            assert_eq!(p.len() % 3, 0);
        }
    }

    #[test]
    fn test_hybrid_fusion_attribute_u4_gate_and_ingest_e2e() {
        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig::default();

        // Entity-shared missing-attribute U4 trap: shares "本番環境" & "東京リージョン",
        // but asks for monthly cost (price/digit) absent from the pack.
        let pack = "本番環境は東京リージョンで稼働している。";
        let trap = exo.answer_raw_pack("本番環境の月額コストはいくらですか？", pack, "high", 100, &cfg);
        assert!(trap.gated, "expected U4 abstention on missing price attribute, got: {}", trap.answer);

        // E2E write-time ingest -> temporal supersession -> hybrid answer
        let tmp = std::env::temp_dir().join(format!("babelea_hybrid_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let opts1 = super::neveremem::IngestOptions {
            today_iso: "2026-12-10".into(),
            ..Default::default()
        };
        super::neveremem::ingest_raw_text_to_repo(
            &tmp,
            "私は丁寧な日本語で話す。本番環境は大阪リージョンで稼働している。",
            &opts1,
        )
        .unwrap();

        let opts2 = super::neveremem::IngestOptions {
            today_iso: "2026-12-14".into(),
            ..Default::default()
        };
        let rep2 = super::neveremem::ingest_raw_text_to_repo(
            &tmp,
            "昨日、本番環境は東京リージョンへ移行した。",
            &opts2,
        )
        .unwrap();
        assert_eq!(rep2.superseded_ids.len(), 1);

        let entries = super::neveremem::load_memory_repo(&tmp).unwrap();
        let inj = inject_within_budget(&entries, "本番環境はどこですか？", 100, Some("2026-12-14"), None);
        let ans = exo.answer_injection("本番環境はどこですか？", &inj, &cfg);
        assert!(!ans.gated);
        assert!(ans.answer.contains("東京リージョン"), "got: {}", ans.answer);
        let past_inj = inject_within_budget(&entries, "以前の本番環境はどこでしたか？", 100, Some("2026-12-14"), None);
        let past_ans = exo.answer_injection("以前の本番環境はどこでしたか？", &past_inj, &cfg);
        assert!(past_ans.answer.contains("大阪リージョン"), "got past: {}", past_ans.answer);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_v050_zero_training_xscript_multihop_symbolic_and_multiclause() {
        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig::default();

        // 1. Cross-script Katakana <-> English without dictionary
        let xs = exo.answer_raw_pack(
            "キャッシュの有効期間は何秒ですか？",
            "Auth tokens expire after 24 hours.<|endoftext|>User profile cache expires in 300 seconds.",
            "high",
            100,
            &cfg,
        );
        assert!(!xs.gated);
        assert!(xs.answer.contains("300 seconds"), "got: {}", xs.answer);

        // 2. 3-hop directional chain (S1 -> S2 -> S3) + missing possessive attribute U4 trap
        let hop3 = exo.answer_raw_pack(
            "バッチ処理ワーカーのGPU構成は何ですか？",
            "バッチ処理ワーカーはクラスタ k8s-batch-east で動いている。\nk8s-batch-east はノードプール pool-g5 に属している。\npool-g5 のGPU構成は NVIDIA A10G である。\npool-c6 の構成は CPU 専用である。",
            "high",
            100,
            &cfg,
        );
        assert!(!hop3.gated);
        assert!(hop3.answer.contains("NVIDIA A10G"), "got: {}", hop3.answer);

        let hop_u4 = exo.answer_raw_pack(
            "決済APIの担当者の自宅住所はどこですか？",
            "決済APIの担当者は高橋である。\n高橋の内線番号は4512番である。",
            "high",
            100,
            &cfg,
        );
        assert!(hop_u4.gated, "expected possessive U4 abstention, got: {}", hop_u4.answer);

        // 3. Symbolic day-delta & coordinated multi-clause synthesis
        let calc = exo.answer_raw_pack(
            "設計開始からリリース完了まで何日間かかりましたか？",
            "2026-12-02に設計を開始した。\n2026-12-14にリリースが完了した。",
            "high",
            100,
            &cfg,
        );
        assert!(calc.answer.contains("12日間"), "got: {}", calc.answer);

        let multi = exo.answer_raw_pack(
            "白波会館の開館時間と休館日を教えてください。",
            "白波会館の開館時間は午前9時から午後5時までである。\n駐車場は南側にある。\n白波会館の休館日は毎週月曜日である。",
            "high",
            100,
            &cfg,
        );
        assert!(
            multi.answer.contains("午前9時") && multi.answer.contains("毎週月曜日") && !multi.answer.contains("南側"),
            "got: {}",
            multi.answer
        );
    }

    #[test]
    fn test_v060_dual_8m_gla_comm_model_superposition_and_hybrid_qa() {
        use super::engram::build_aligned_assistant_prompt_for_model;
        use super::pnrlm4::{GlaAdapterBlock, GlaCommAdapter, AF_CONV_K, AF_MLP};

        let mut model = dummy_frozen_minidora();
        assert_eq!(model.param_count(), 3_420_160);
        assert_eq!(model.state_bytes_per_agent(), 4_096);

        let af_blocks: Vec<GlaAdapterBlock> = (0..4)
            .map(|_| GlaAdapterBlock {
                norm_conv_w: [1.0; E],
                norm_conv_b: [0.0; E],
                conv_w: vec![0.01; E * AF_CONV_K],
                conv_b: [0.0; E],
                conv_gate_w: WeightBuf::F32(vec![0.01; E * E]),
                conv_gate_b: [0.0; E],
                norm_mix_w: [1.0; E],
                norm_mix_b: [0.0; E],
                qkvg_w: WeightBuf::F32(vec![0.01; 4 * E * E]),
                decay_proj_w: vec![0.01; NH * E],
                decay_proj_b: [0.0; NH],
                proj_w: WeightBuf::F32(vec![0.01; E * E]),
                norm_mlp_w: [1.0; E],
                norm_mlp_b: [0.0; E],
                w_gate_w: WeightBuf::F32(vec![0.01; AF_MLP * E]),
                w_gate_b: vec![0.0; AF_MLP],
                w_up_w: WeightBuf::F32(vec![0.01; AF_MLP * E]),
                w_up_b: vec![0.0; AF_MLP],
                w_down_w: WeightBuf::F32(vec![0.01; E * AF_MLP]),
                w_down_b: [0.0; E],
            })
            .collect();
        model.gla_adapter = Some(GlaCommAdapter {
            blocks: af_blocks,
            router_logits: vec![0.0, 0.0, 0.0, 3.0],
            router_weights: vec![0.0429, 0.0429, 0.0429, 0.8713],
            router_norm_w: [1.0; E],
            router_norm_b: [0.0; E],
        });

        assert!(model.has_gla_adapter());
        assert_eq!(model.arch_name(), "MiniDoraGLACommModel");
        assert_eq!(model.param_count(), 8_172_068);
        assert_eq!(model.state_bytes_per_agent(), 159_744); // 156 KiB

        let p_json = build_aligned_assistant_prompt_for_model(&model, "こんにちは");
        assert_eq!(p_json.len() % 3, 0);
        assert!(p_json.starts_with("{\"user\": \"こんにちは\","));
        assert!(p_json.ends_with("\"assistant\": \""));

        let engine = SwarmEngine::new(&model, None);
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig {
            topology: SwarmTopology::parse("7").unwrap(),
            ..SwarmConfig::default()
        };

        let ans = exo.answer_raw_pack(
            "本番環境はどこで動いていますか？",
            "[PAST] 旧本番環境は大阪リージョンだった。<|endoftext|>[CURRENT] 本番環境は東京リージョンで稼働している。",
            "high",
            100,
            &cfg,
        );
        assert!(!ans.gated);
        assert!(ans.answer.contains("東京リージョン"), "got: {}", ans.answer);
    }

    // -------------------------------------------------------------------------
    // L2 knowledge server + L1 representative receiver integration (`v0.8.0`)
    // -------------------------------------------------------------------------

    use super::babelea::{answer_babelea_with_receiver, is_remote_fallback_insufficient};
    use super::dataset_server::{
        build_shard_bytes, DatasetServer, LoadedShard, ServerConfig, ServerHandle, ShardBuildInput,
        ShardRegistryHandle,
    };
    use super::l1_cache::{
        merge_four_layers_within_budget, CachedChunkMeta, L1CacheSnapshot, L1HotCache,
        L1MergedPack,
    };
    use super::net_proto::VocabTriggerId;
    use super::receiver::{
        KnowledgeSource, OfflineKnowledgeSource, ReceiverConfig, RemoteFallbackReason,
        RepresentativeReceiver,
    };
    use super::repack::{RepackConfig, RepackController};
    use super::neveremem::MemoryEntry;
    use super::swarm::DEFAULT_TREE_FANOUT;
    use super::engram;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const L2_PROBE_DOMAIN: u16 = 7;

    fn l2_shard_input(text: &str, doc_id: &str) -> ShardBuildInput {
        ShardBuildInput {
            text: text.to_string(),
            keywords: vec![doc_id.to_string()],
            role: SlotRole::CurrentFact,
            access_tier: 0,
            doc_id: doc_id.to_string(),
        }
    }

    fn l2_shard_bytes(domain: u16, epoch: u32, docs: &[(&str, &str)]) -> Vec<u8> {
        let inputs: Vec<ShardBuildInput> = docs
            .iter()
            .map(|(text, id)| l2_shard_input(text, id))
            .collect();
        let (bytes, _stats) = build_shard_bytes(domain, epoch, &inputs).expect("build shard bytes");
        assert!(!bytes.is_empty());
        bytes
    }

    fn l2_start_server(
        bytes: Vec<u8>,
        compress: bool,
    ) -> (ServerHandle, RepresentativeReceiver) {
        let shard = Arc::new(LoadedShard::load_from_bytes(&bytes).expect("load shard"));
        let registry = ShardRegistryHandle::from_shards(1, vec![shard]);
        let scfg = ServerConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            compress_responses: compress,
            ..ServerConfig::default()
        };
        let handle = DatasetServer::start(scfg, registry).expect("start dataset server");
        let rcfg = ReceiverConfig {
            addr: handle.local_addr().to_string(),
            ..ReceiverConfig::default()
        };
        let receiver = RepresentativeReceiver::start(rcfg);
        (handle, receiver)
    }

    fn l2_wait_prefetch(
        receiver: &RepresentativeReceiver,
        query: &str,
        domains: &[u16],
        budget: u16,
    ) -> Arc<L1CacheSnapshot> {
        for _attempt in 0..40 {
            if let Ok(snap) = receiver.prefetch(query, domains, budget) {
                return snap;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        panic!("prefetch did not succeed within 40 attempts");
    }

    fn l2_memory_entry(markdown: &str) -> MemoryEntry {
        parse_entry_markdown(markdown, Path::new("e1.md")).expect("parse memory entry")
    }

    fn l2_flip_one_bit(raw: &[u8]) -> Vec<u8> {
        let mut broken = raw.to_vec();
        let mid = broken.len() / 2;
        broken[mid] ^= 0x01;
        broken
    }

    /// A `KnowledgeSource` whose prefetch answers "insufficient evidence" (the remote `U4`
    /// flag) while `repack` can still ground on the shard.
    struct InsufficientPrefetchSource {
        shard: Arc<LoadedShard>,
        empty: Arc<L1CacheSnapshot>,
    }

    impl InsufficientPrefetchSource {
        fn new(bytes: &[u8]) -> Self {
            Self {
                shard: Arc::new(LoadedShard::load_from_bytes(bytes).expect("load shard")),
                empty: Arc::new(L1CacheSnapshot::empty()),
            }
        }
    }

    impl KnowledgeSource for InsufficientPrefetchSource {
        fn current_snapshot(&self) -> Arc<L1CacheSnapshot> {
            Arc::clone(&self.empty)
        }

        fn read_snapshot_wait_free(
            &self,
            local_cache: &mut Arc<L1CacheSnapshot>,
        ) -> Arc<L1CacheSnapshot> {
            *local_cache = Arc::clone(&self.empty);
            Arc::clone(&self.empty)
        }

        fn prefetch(
            &self,
            _query: &str,
            _domains: &[u16],
            _budget: u16,
        ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
            Err(RemoteFallbackReason::InsufficientEvidence)
        }

        fn try_trigger_async(&self, _vocab_ids: &[VocabTriggerId], _active_domain: u16) {}

        fn repack(
            &self,
            _event: super::net_proto::RepackEvent,
            _domains: &[u16],
            ident_keys: &[String],
            spec_texts: &[String],
            budget: u16,
        ) -> Result<Arc<L1CacheSnapshot>, RemoteFallbackReason> {
            let (chunks, _epoch) = self
                .shard
                .search_repack(ident_keys, spec_texts, 3, 8, u32::from(budget));
            if chunks.is_empty() {
                return Err(RemoteFallbackReason::ZeroHits);
            }
            let mut hot = L1HotCache::with_default_limits();
            hot.insert_chunks(&chunks, 1, true);
            Ok(hot.build_snapshot())
        }
    }

    #[test]
    fn test_l2_e2e_rgb3_alignment_lzss_tcp_l1_roundtrip() {
        let bytes = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            1,
            &[
                ("東京データセンターの遅延は2.4msである。", "doc-tokyo"),
                ("APIゲートウェイはポート9470で待機する。", "doc-gateway"),
            ],
        );
        let (handle, receiver) = l2_start_server(bytes, true);
        let snap = l2_wait_prefetch(&receiver, "東京データセンターの遅延", &[L2_PROBE_DOMAIN], 256);
        assert!(!snap.chunks.is_empty(), "snapshot must carry chunks");

        let mut joined = String::new();
        for meta in &snap.chunks {
            let pixels = snap.chunk_pixels(meta);
            assert!(!pixels.is_empty(), "each chunk must expose rgb3 pixels");
            let mut raw = Vec::with_capacity(pixels.len() * 3);
            for px in pixels {
                raw.extend_from_slice(px);
            }
            let decoded = String::from_utf8(raw).expect("chunk pixels must be valid UTF-8");
            let cached = snap.chunk_text(meta);
            assert_eq!(
                decoded.trim_end(),
                cached.trim_end(),
                "rgb3 lzss roundtrip must be lossless"
            );
            assert!(!cached.is_empty());
            joined.push_str(&cached);
        }
        assert!(joined.contains("東京データセンター") || joined.contains("2.4ms"));

        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig {
            max_pixels: 6,
            ..SwarmConfig::default()
        };
        let out = answer_babelea_with_receiver(
            &engine,
            "東京データセンターの遅延は何msか",
            &[],
            &receiver as &dyn KnowledgeSource,
            &[L2_PROBE_DOMAIN],
            256,
            3,
            None,
            None,
            None,
            None,
            &cfg,
        );
        assert!(!out.gated, "grounded remote answer must not be gated");
        assert!(out.answer.contains("2.4ms") || out.answer.contains("東京データセンター"));
        assert!(out.used_tokens > 0);

        receiver.shutdown();
        handle.shutdown();
    }

    #[test]
    fn test_l2_e2e_four_layer_budget_100_and_conflict_preservation() {
        let local = vec![
            l2_memory_entry(
                "---\nid: c1\ntype: fact\nsubject: self\nupdated: 2026-12-14\nsalience: 5\nstatus: active\nrelated: []\ndepth: core\n---\n現在の作業対象は郷土博物館の入館料改定である。\n",
            ),
            l2_memory_entry(
                "---\nid: r1\ntype: fact\nsubject: world\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\ndepth: surface\n---\n過去の議論では入館料は4ドルであった。\n",
            ),
            l2_memory_entry(
                "---\nid: i1\ntype: intention\nsubject: self\nupdated: 2026-12-14\nsalience: 5\nstatus: active\nrelated: []\ndepth: surface\n---\n入館料が4ドルか8ドルかを確定させる必要がある。\n",
            ),
        ];

        let budget_tokens = 100usize;
        let bytes = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            1,
            &[
                ("博物館の入館料は4ドルである。", "doc-fee-4"),
                ("博物館の入館料は8ドルである。", "doc-fee-8"),
            ],
        );
        let (handle, receiver) = l2_start_server(bytes, false);
        let snap = l2_wait_prefetch(&receiver, "博物館の入館料は何ドルか", &[L2_PROBE_DOMAIN], 256);

        let picked = snap.select_chunks_for_domains(&[L2_PROBE_DOMAIN], 3, 4);
        assert!(!picked.is_empty(), "remote chunks must be selectable");
        let remote: Vec<(&CachedChunkMeta, &[[u8; 3]])> = picked
            .iter()
            .filter_map(|idx| snap.chunks.get(*idx))
            .map(|meta| (meta, snap.chunk_pixels(meta)))
            .collect();
        assert!(!remote.is_empty());

        let merged: L1MergedPack = merge_four_layers_within_budget(
            &local,
            &remote,
            "博物館の入館料は何ドルか",
            budget_tokens,
            3,
            None,
            None,
        );
        assert!(
            merged.used_tokens <= budget_tokens,
            "budget must be respected"
        );
        assert!(!merged.core_fused.is_empty());

        for label in ["記憶:", "根拠:", "[CURRENT]", "[PAST]"] {
            assert!(!merged.core_fused.contains(label), "core_fused leaked meta label");
            assert!(
                !merged.ordered_items.iter().any(|(t, _, _, _)| t.contains(label)),
                "ordered_items leaked meta label"
            );
        }
        assert!(merged
            .ordered_items
            .iter()
            .any(|(t, _, _, _)| t.contains("4ドル")));
        assert!(merged
            .ordered_items
            .iter()
            .any(|(t, _, _, _)| t.contains("8ドル")));
        assert!(estimate_o200k_tokens(&merged.core_fused) > 0);

        receiver.shutdown();
        handle.shutdown();
    }

    #[test]
    fn test_l2_e2e_onthefly_trigger_hot_slot_and_zero_rtt_miss() {
        let bytes = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            1,
            &[("ホットスロットのトリガは即時応答する。", "doc-hot")],
        );
        let (handle, receiver) = l2_start_server(bytes, false);
        let snap = l2_wait_prefetch(&receiver, "ホットスロットのトリガ", &[L2_PROBE_DOMAIN], 128);

        let trigger = VocabTriggerId::from_content_unit("ホットスロットのトリガ");
        let mut indices: Vec<usize> = Vec::new();
        let started = Instant::now();
        snap.lookup_triggers(std::slice::from_ref(&trigger), None, &mut indices);
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(5),
            "trigger lookup must stay under 5ms, measured {elapsed:?}"
        );

        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig {
            max_pixels: 6,
            ..SwarmConfig::default()
        };
        let evidence = vec![("ホットスロットのトリガは即時応答する。".to_string(), true)];
        let answer = engine.generate_grounded_with_l1(
            "ホットスロットのトリガは即時応答する。",
            &evidence,
            "ホットスロットのトリガ",
            &cfg,
            0.25,
            Some(&receiver as &dyn KnowledgeSource),
            L2_PROBE_DOMAIN,
        );
        assert!(!answer.is_empty());

        // Engram hot-slot injection accepts a fresh fact, rejects a duplicate of it.
        let mut cursor = engram::ByteEngramCursor::build(
            &model,
            "ホットスロットのトリガ",
            &evidence,
            None,
            0.25,
        );
        assert!(cursor.inject_hot_slot(
            "新事実A".to_string(),
            vec![[1, 2, 3], [4, 5, 6]],
            65_535,
            true
        ));
        assert!(!cursor.inject_hot_slot("新事実A".to_string(), vec![[9, 9, 9]], 65_535, true));
        assert!(!cursor.inject_hot_slot("空".to_string(), Vec::new(), 65_535, true));

        let offline = OfflineKnowledgeSource::new();
        let miss_started = Instant::now();
        offline.try_trigger_async(&[VocabTriggerId::from_content_unit("test")], 1);
        let miss_elapsed = miss_started.elapsed();
        assert!(
            miss_elapsed < Duration::from_millis(5),
            "offline miss must return immediately, measured {miss_elapsed:?}"
        );

        receiver.shutdown();
        handle.shutdown();
    }

    #[test]
    fn test_l2_e2e_deterministic_repack_on_error_and_clean_refork() {
        let bytes = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            1,
            &[(
                "error[E0412]はcrate::widget::MyCustomWidgetの未インポートが原因である。",
                "doc-e0412",
            )],
        );
        let (handle, receiver) = l2_start_server(bytes, false);
        let snap = l2_wait_prefetch(&receiver, "MyCustomWidgetの未インポート", &[L2_PROBE_DOMAIN], 256);
        assert!(!snap.chunks.is_empty());

        let noisy_log = concat!(
            "   Compiling demo v0.1.0\n",
            "error[E0412]: cannot find type MyCustomWidget in this scope\n",
            "  --> src/main.rs:3:17\n",
            "   |\n",
            " 3 |     let w: MyCustomWidget = MyCustomWidget::default();\n",
            "   |            ^^^^^^^^^^^^^ not found in this scope\n",
            "   |\n",
            "   = help: consider importing crate::widget::MyCustomWidget\n",
            "\n",
            "error: aborting due to 1 previous error\n",
        );

        let keys = crate::repack::extract_ident_keys(noisy_log);
        assert!(keys.len() <= 16, "ident key extraction must be capped at 16");
        assert!(
            keys.iter().any(|k| k.contains("E0412"))
                || keys.iter().any(|k| k.contains("MyCustomWidget"))
        );

        let covered = vec!["crate::widget::MyCustomWidget".to_string()];
        let specs = crate::repack::extract_missing_spec_texts(
            "MyCustomWidgetの未インポートを直す",
            &[],
            noisy_log,
            &covered,
        );
        assert!(specs.len() <= 8, "missing spec extraction must be capped at 8");

        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig::default();
        let mut controller = RepackController::new(RepackConfig::default());
        let out = answer_babelea_with_receiver(
            &engine,
            "MyCustomWidgetの未インポートを直す",
            &[],
            &receiver as &dyn KnowledgeSource,
            &[L2_PROBE_DOMAIN],
            256,
            3,
            None,
            None,
            Some(noisy_log),
            Some(&mut controller),
            &cfg,
        );
        assert!(!out.gated, "repacked answer must stay ungated");
        assert!(out.answer.contains("MyCustomWidget") || out.answer.contains("E0412"));

        receiver.shutdown();
        handle.shutdown();
    }

    /// Bugfix #2: a single-shot `--external-error` `REPACK` must recover even when the initial
    /// `prefetch` already answered `InsufficientEvidence`, and the mechanically extracted
    /// identifiers (`SQLSTATE 40001`) must ground the recovered pack against a query that only
    /// states intent.
    #[test]
    fn test_l2_external_error_single_shot_repack_recovers_from_insufficient_evidence() {
        let bytes = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            1,
            &[(
                "SQLSTATE 40001 が発生した場合は指数バックオフでトランザクションを再試行する。",
                "doc-sqlstate-40001",
            )],
        );
        let source = InsufficientPrefetchSource::new(&bytes);

        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig::default();
        let mut controller = RepackController::new(RepackConfig::default());

        let out = answer_babelea_with_receiver(
            &engine,
            "どう対処すればいいですか？",
            &[],
            &source,
            &[L2_PROBE_DOMAIN],
            256,
            3,
            None,
            None,
            Some("ERROR: could not serialize access due to concurrent update (SQLSTATE 40001)"),
            Some(&mut controller),
            &cfg,
        );
        assert!(
            !out.gated,
            "single-shot REPACK on a recoverable remote insufficiency must not abstain: {}",
            out.answer
        );
        assert!(
            out.answer.contains("指数バックオフ")
                || out.answer.contains("SQLSTATE")
                || out.answer.contains("40001"),
            "recovered answer must ground on the error identifiers, got: {}",
            out.answer
        );

        // A genuine network failure stays strictly fail-closed even with `--external-error`.
        let offline = OfflineKnowledgeSource::new();
        let mut ctrl2 = RepackController::new(RepackConfig::default());
        let closed = answer_babelea_with_receiver(
            &engine,
            "どう対処すればいいですか？",
            &[],
            &offline,
            &[L2_PROBE_DOMAIN],
            256,
            3,
            None,
            None,
            Some("ERROR: (SQLSTATE 40001)"),
            Some(&mut ctrl2),
            &cfg,
        );
        assert!(
            closed.gated,
            "an unreachable L2 server must still abstain (U4 fail-closed)"
        );
    }

    /// Bugfix #3: a fixed `--max-pixels` cutoff can land mid-UTF-8; the generated answer must be
    /// decoded only up to the last complete sequence, never as trailing U+FFFD.
    #[test]
    fn test_l2_mid_utf8_cutoff_never_yields_replacement_char() {
        let japanese = "本番環境は東京リージョンで稼働している。";
        let raw = japanese.as_bytes();
        for cut in 0..=raw.len() {
            let decoded = decode_valid_utf8_prefix(&raw[..cut]);
            assert!(
                !decoded.contains('\u{FFFD}'),
                "mid-UTF-8 prefix of {cut} bytes produced U+FFFD"
            );
        }
        // A cut inside the first multi-byte sequence yields nothing rather than a replacement char.
        assert_eq!(decode_valid_utf8_prefix(&raw[..1]), "");
        assert_eq!(decode_valid_utf8_prefix(&raw[..2]), "");

        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let evidence = vec![(japanese.to_string(), true)];
        for max_pixels in 1..=24usize {
        let cfg = SwarmConfig {
            max_pixels,
            ..SwarmConfig::default()
        };
            let answer = engine.generate_grounded(japanese, &evidence, japanese, &cfg, 0.25);
            assert!(
                !answer.ends_with('\u{FFFD}'),
                "max_pixels={max_pixels} ended in a replacement char: {answer:?}"
            );
            let with_l1 = engine.generate_grounded_with_l1(
                japanese,
                &evidence,
                japanese,
                &cfg,
                0.25,
                None,
                L2_PROBE_DOMAIN,
            );
            assert!(
                !with_l1.ends_with('\u{FFFD}'),
                "max_pixels={max_pixels} L1 path ended in a replacement char: {with_l1:?}"
            );
        }
    }

    #[test]
    fn test_l2_e2e_fault_injection_u4_abstention_gate() {
        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig::default();
        let offline = OfflineKnowledgeSource::new();
        let offline_out = answer_babelea_with_receiver(
            &engine,
            "火星の重力定数XYZ999は？",
            &[],
            &offline as &dyn KnowledgeSource,
            &[L2_PROBE_DOMAIN],
            128,
            3,
            None,
            None,
            None,
            None,
            &cfg,
        );
        assert!(offline_out.gated, "empty local plus offline source must abstain");

        let bytes = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            1,
            &[("東京データセンターの遅延は2.4msである。", "doc-tokyo")],
        );
        let (handle, receiver) = l2_start_server(bytes.clone(), false);
        let _snap = l2_wait_prefetch(&receiver, "東京データセンターの遅延", &[L2_PROBE_DOMAIN], 128);
        let remote_out = answer_babelea_with_receiver(
            &engine,
            "火星の重力定数XYZ999は？",
            &[],
            &receiver as &dyn KnowledgeSource,
            &[L2_PROBE_DOMAIN],
            128,
            3,
            None,
            None,
            None,
            None,
            &cfg,
        );
        assert!(remote_out.gated, "unrelated query must be gated");

        for reason in [
            RemoteFallbackReason::Timeout,
            RemoteFallbackReason::CircuitOpen,
            RemoteFallbackReason::IoDisconnected,
            RemoteFallbackReason::ChecksumMismatch,
            RemoteFallbackReason::ProtocolError,
            RemoteFallbackReason::InsufficientEvidence,
            RemoteFallbackReason::ZeroHits,
        ] {
            assert!(
                is_remote_fallback_insufficient(reason),
                "{reason:?} must abstain (U4 fail-closed)"
            );
        }

        let broken = l2_flip_one_bit(&bytes);
        assert_ne!(broken, bytes);
        assert!(
            LoadedShard::load_from_bytes(&broken).is_err(),
            "one flipped bit must be rejected"
        );

        receiver.shutdown();
        handle.shutdown();
    }

    #[test]
    fn test_l2_e2e_tiled_swarm_and_zero_downtime_hot_swap() {
        let epoch1 = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            1,
            &[("旧リージョンは大阪である。", "doc-osaka")],
        );
        let (handle, receiver) = l2_start_server(epoch1.clone(), false);
        let _snap1 = l2_wait_prefetch(&receiver, "リージョンはどこか", &[L2_PROBE_DOMAIN], 128);

        let epoch2 = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            2,
            &[("新リージョンは東京である。", "doc-tokyo")],
        );
        let shard2 = Arc::new(LoadedShard::load_from_bytes(&epoch2).expect("load epoch 2 shard"));
        let live_epoch = handle.registry().hot_swap_shard(shard2);
        assert!(live_epoch >= 2, "hot swap must advance the shard epoch");

        let broken = l2_flip_one_bit(&epoch2);
        assert!(
            LoadedShard::load_from_bytes(&broken).is_err(),
            "corrupted epoch 2 bytes must be rejected while the live shard keeps serving"
        );

        let _snap2 = l2_wait_prefetch(&receiver, "新リージョンは東京", &[L2_PROBE_DOMAIN], 256);
        assert!(
            receiver.last_shard_epoch() >= 2,
            "receiver must observe the swapped epoch"
        );

        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig {
            topology: SwarmTopology::with_agents_and_fanout(512, DEFAULT_TREE_FANOUT)
                .expect("topology"),
            ..SwarmConfig::default()
        };
        let out = answer_babelea_with_receiver(
            &engine,
            "新リージョンはどこか",
            &[],
            &receiver as &dyn KnowledgeSource,
            &[L2_PROBE_DOMAIN],
            256,
            3,
            None,
            None,
            None,
            None,
            &cfg,
        );
        assert!(!out.gated, "tiled swarm answer after hot swap must not be gated");
        assert!(out.answer.contains("東京"));

        receiver.shutdown();
        handle.shutdown();
    }

    #[test]
    fn test_l2_e2e_auth_token_rejects_unauthorized_and_accepts_valid() {
        let bytes = l2_shard_bytes(
            L2_PROBE_DOMAIN,
            1,
            &[("認証済みサーバーは東京リージョンで稼働している。", "doc-auth")],
        );
        let shard = Arc::new(LoadedShard::load_from_bytes(&bytes).expect("load shard"));
        let registry = ShardRegistryHandle::from_shards(1, vec![shard]);
        let scfg = ServerConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            compress_responses: false,
            auth_token: Some("s3cr3t-test-token".to_string()),
            ..ServerConfig::default()
        };
        let handle = DatasetServer::start(scfg, registry).expect("start dataset server");
        let addr = handle.local_addr().to_string();

        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig::default();

        // Unauthenticated client: TCP connects, but RPCs are rejected with 401.
        let unauth = RepresentativeReceiver::start(ReceiverConfig {
            addr: addr.clone(),
            connect_timeout_ms: 200,
            prefetch_timeout_ms: 300,
            repack_timeout_ms: 300,
            ..ReceiverConfig::default()
        });
        let deadline = Instant::now() + Duration::from_millis(1000);
        while !unauth.stats().connected && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            unauth.stats().connected,
            "unauthenticated TCP link should connect before being rejected"
        );
        assert_eq!(
            unauth
                .prefetch("認証済みサーバー", &[L2_PROBE_DOMAIN], 128)
                .err(),
            Some(RemoteFallbackReason::ProtocolError)
        );
        let unauth_out = answer_babelea_with_receiver(
            &engine,
            "認証済みサーバーはどこで稼働しているか",
            &[],
            &unauth as &dyn KnowledgeSource,
            &[L2_PROBE_DOMAIN],
            256,
            3,
            None,
            None,
            None,
            None,
            &cfg,
        );
        assert!(
            unauth_out.gated,
            "unauthenticated client must abstain (U4), got: {}",
            unauth_out.answer
        );

        // Wrong token: handshake fails closed and the receiver never comes online.
        let wrong = RepresentativeReceiver::start(ReceiverConfig {
            addr: addr.clone(),
            connect_timeout_ms: 200,
            prefetch_timeout_ms: 200,
            repack_timeout_ms: 200,
            auth_token: Some("wrong-token".to_string()),
            ..ReceiverConfig::default()
        });
        std::thread::sleep(Duration::from_millis(150));
        assert!(
            !wrong.stats().connected,
            "wrong token must not complete the BBL2 auth handshake"
        );
        assert!(wrong
            .prefetch("認証済みサーバー", &[L2_PROBE_DOMAIN], 128)
            .is_err());
        let wrong_out = answer_babelea_with_receiver(
            &engine,
            "認証済みサーバーはどこで稼働しているか",
            &[],
            &wrong as &dyn KnowledgeSource,
            &[L2_PROBE_DOMAIN],
            256,
            3,
            None,
            None,
            None,
            None,
            &cfg,
        );
        assert!(
            wrong_out.gated,
            "wrong-token client must abstain (U4), got: {}",
            wrong_out.answer
        );

        // Matching token: prefetch succeeds and answers accurately.
        let good = RepresentativeReceiver::start(ReceiverConfig {
            addr,
            connect_timeout_ms: 200,
            prefetch_timeout_ms: 500,
            repack_timeout_ms: 500,
            auth_token: Some("s3cr3t-test-token".to_string()),
            ..ReceiverConfig::default()
        });
        let snap = l2_wait_prefetch(
            &good,
            "認証済みサーバー",
            &[L2_PROBE_DOMAIN],
            256,
        );
        assert!(!snap.chunks.is_empty(), "authenticated prefetch must hit");
        assert!(good.stats().connected);
        let good_out = answer_babelea_with_receiver(
            &engine,
            "認証済みサーバーはどこで稼働しているか",
            &[],
            &good as &dyn KnowledgeSource,
            &[L2_PROBE_DOMAIN],
            256,
            3,
            None,
            None,
            None,
            None,
            &cfg,
        );
        assert!(
            !good_out.gated,
            "authenticated client must not abstain: {}",
            good_out.answer
        );
        assert!(
            good_out.answer.contains("東京"),
            "authenticated answer must ground on the shard, got: {}",
            good_out.answer
        );

        unauth.shutdown();
        wrong.shutdown();
        good.shutdown();
        handle.shutdown();
    }

    #[test]
    fn test_l2_e2e_writable_live_ingest_and_readonly_rejection() {
        const LIVE_DOMAIN: u16 = 1;
        let static_bytes = l2_shard_bytes(
            LIVE_DOMAIN,
            1,
            &[("既存の静的知識は大阪リージョンである。", "doc-static")],
        );
        let static_shard =
            Arc::new(LoadedShard::load_from_bytes(&static_bytes).expect("load static shard"));

        // Default (`writable = false`) server rejects live ingest.
        let readonly_registry =
            ShardRegistryHandle::from_shards(1, vec![Arc::clone(&static_shard)]);
        let readonly_handle = DatasetServer::start(
            ServerConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                compress_responses: false,
                ..ServerConfig::default()
            },
            readonly_registry,
        )
        .expect("start read-only server");
        let readonly_receiver = RepresentativeReceiver::start(ReceiverConfig {
            addr: readonly_handle.local_addr().to_string(),
            connect_timeout_ms: 200,
            prefetch_timeout_ms: 300,
            repack_timeout_ms: 300,
            ..ReceiverConfig::default()
        });
        let _ = l2_wait_prefetch(
            &readonly_receiver,
            "既存の静的知識は",
            &[LIVE_DOMAIN],
            128,
        );
        let rejected = readonly_receiver.ingest_remote(
            LIVE_DOMAIN,
            SlotRole::CurrentFact,
            0,
            "読み取り専用サーバーへ書き込んではならない。",
            &[],
        );
        assert!(
            rejected.is_err(),
            "read-only server must reject ingest_remote, got: {rejected:?}"
        );
        assert_eq!(rejected.err(), Some(RemoteFallbackReason::ProtocolError));
        readonly_receiver.shutdown();
        readonly_handle.shutdown();

        // Writable server accepts live ingest, preserves static shards and bumps epoch.
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|delta| delta.as_nanos())
            .unwrap_or(0);
        let live_dir = std::env::temp_dir().join(format!(
            "babelea_live_ingest_{}_{}",
            std::process::id(),
            stamp
        ));
        let _ = std::fs::remove_dir_all(&live_dir);

        let registry = ShardRegistryHandle::from_shards(1, vec![Arc::clone(&static_shard)]);
        let handle = DatasetServer::start(
            ServerConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                compress_responses: false,
                writable: true,
                live_dir: Some(live_dir.clone()),
                ..ServerConfig::default()
            },
            registry,
        )
        .expect("start writable server");
        let receiver = RepresentativeReceiver::start(ReceiverConfig {
            addr: handle.local_addr().to_string(),
            connect_timeout_ms: 200,
            prefetch_timeout_ms: 500,
            repack_timeout_ms: 500,
            ..ReceiverConfig::default()
        });
        let old_snap = l2_wait_prefetch(
            &receiver,
            "既存の静的知識は",
            &[LIVE_DOMAIN],
            128,
        );
        assert!(
            old_snap
                .chunks
                .iter()
                .any(|meta| old_snap.chunk_text(meta).contains("大阪")),
            "static fact must be served before live ingest"
        );
        let epoch_before = receiver.last_shard_epoch();
        let resp = receiver
            .ingest_remote(
                LIVE_DOMAIN,
                SlotRole::CurrentFact,
                1,
                "新しく追加された知識は東京リージョンである。",
                &["東京リージョン".to_string()],
            )
            .expect("writable server must accept ingest_remote");
        assert!(resp.added_chunks >= 1, "ingest must add at least one chunk");
        assert!(
            resp.shard_epoch > epoch_before,
            "ingest must bump shard_epoch"
        );
        assert_eq!(receiver.last_shard_epoch(), resp.shard_epoch);
        assert_ne!(resp.chunk_id, 0);

        // Existing static chunks remain intact alongside the live overlay shard.
        let snapshot = handle.registry().current();
        assert_eq!(snapshot.shards().len(), 1);
        assert_eq!(snapshot.shards()[0].chunk_count(), static_shard.chunk_count());
        assert!(snapshot.shards()[0]
            .search_bm25("既存の静的知識", 255, 4, 1000)
            .1
            > 0);
        assert_eq!(snapshot.live_shards().len(), 1);

        let new_snap = l2_wait_prefetch(
            &receiver,
            "新しく追加された知識は",
            &[LIVE_DOMAIN],
            256,
        );
        let has_new = new_snap.chunks.iter().any(|meta| {
            meta.classification == 1 && new_snap.chunk_text(meta).contains("東京")
        });
        assert!(
            has_new,
            "live-ingested fact must be immediately served with classification=1"
        );
        let old_again = l2_wait_prefetch(
            &receiver,
            "既存の静的知識は",
            &[LIVE_DOMAIN],
            128,
        );
        assert!(
            old_again
                .chunks
                .iter()
                .any(|meta| old_again.chunk_text(meta).contains("大阪")),
            "static chunks must remain searchable after live ingest"
        );
        let live_file = live_dir.join("domain_1.jsonl");
        assert!(
            live_file.is_file(),
            "live_dir must persist domain_1.jsonl"
        );

        receiver.shutdown();
        handle.shutdown();

        // Startup reload restores the persisted live overlay without erasing statics.
        let reload_registry =
            ShardRegistryHandle::from_shards(1, vec![Arc::clone(&static_shard)]);
        let reload_handle = DatasetServer::start(
            ServerConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                compress_responses: false,
                live_dir: Some(live_dir.clone()),
                ..ServerConfig::default()
            },
            reload_registry,
        )
        .expect("restart server with live_dir");
        let reload_receiver = RepresentativeReceiver::start(ReceiverConfig {
            addr: reload_handle.local_addr().to_string(),
            connect_timeout_ms: 200,
            prefetch_timeout_ms: 500,
            repack_timeout_ms: 500,
            ..ReceiverConfig::default()
        });
        let reloaded_snap = l2_wait_prefetch(
            &reload_receiver,
            "新しく追加された知識は",
            &[LIVE_DOMAIN],
            256,
        );
        assert!(
            reloaded_snap
                .chunks
                .iter()
                .any(|meta| reloaded_snap.chunk_text(meta).contains("東京")),
            "reloaded live overlay must serve the persisted fact"
        );
        let reloaded_old = l2_wait_prefetch(
            &reload_receiver,
            "既存の静的知識は",
            &[LIVE_DOMAIN],
            128,
        );
        assert!(
            reloaded_old
                .chunks
                .iter()
                .any(|meta| reloaded_old.chunk_text(meta).contains("大阪")),
            "static chunks must remain intact after live_dir reload"
        );

        reload_receiver.shutdown();
        reload_handle.shutdown();
        let _ = std::fs::remove_dir_all(&live_dir);
    }
}
