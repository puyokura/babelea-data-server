//! Minidora-dedicated deterministic Babelea Exoskeleton & Hybrid Engram Fusion (`v0.4.0`).
//!
//! Leaves `summerAIO/minidora` (`PNRLM4ForByteRGB`, 3,420,160 parameters) **100% frozen and
//! untouched** (zero weight changes, zero external crates), uniting:
//! 1. **Layer 1 — RGB-3 Phase-Locked Micro-Slot Compiler**
//! 2. **Layer 2 — Dual-Band State Resonance (`256d` + `25d` Slow Registers) & Attribute-Aware `U4` Gate**
//! 3. **Layer 3 — Query-First State Fork & Cohort-Separated Arbitrary-$N$ Swarm**
//! 4. **Layer 4 — Hybrid `Exoskeleton × Engram` Contrastive Lattice RGB Decoder**: Merges
//!    `ByteEngramCursor`'s pointer-copied neural generation path directly into the Exoskeleton's
//!    Null-contrastive Byte-RGB candidate lattice so frozen `minidora` selects the optimal answer.
//! 5. **Layer 5 — Gradient-Free Auto-Tuner (`babelea-minidora tune`)**

use crate::babelea::{is_gated_insufficient, DEFAULT_ABSTENTION_JA};
use crate::engram::DEFAULT_COPY_BOOST;
use crate::neveremem::{estimate_o200k_tokens, InjectionPack};
use crate::reasoning::{
    compute_whitened_span_maxsim, count_cross_script_phonetic_hits, discover_multihop_chains,
    extract_phonetic_tokens, is_symbolic_calc_query, synthesize_coordinated_multiclause,
    synthesize_symbolic_candidates, violates_possessive_target_u4,
};
use crate::engram::escape_json_str_body;
use crate::pnrlm4::{pack_aligned_rgb3, pack_utf8_to_pixels, AgentState, E};
use crate::swarm::{
    agent_noise_schedule, assign_agent_cohort, fuse_cohort_states_and_hidden, SwarmConfig,
    SwarmEngine,
};
use std::fs;
use std::path::Path;

pub const DEFAULT_ABSTENTION_EN: &str =
    "Insufficient grounded evidence to answer this question.";

/// Deterministic tuning parameters tailored to frozen `summerAIO/minidora`.
#[derive(Clone, Debug, PartialEq)]
pub struct MinidoraTuningProfile {
    pub max_slot_pixels: usize,
    pub slow_decay_thresh: f32,
    pub lexical_weight: f32,
    pub traj_cos_weight: f32,
    pub slow_cos_weight: f32,
    pub u4_gate_thresh: f32,
    pub inter_cohort_temp: f32,
    pub contrastive_lambda: f32,
    pub anchor_cov_bonus: f32,
    pub cohort_prior_bonus: f32,
    pub engram_copy_boost: f32,
}

impl Default for MinidoraTuningProfile {
    fn default() -> Self {
        Self {
            max_slot_pixels: 18,
            slow_decay_thresh: 0.95,
            lexical_weight: 0.55,
            traj_cos_weight: 0.30,
            slow_cos_weight: 0.15,
            u4_gate_thresh: 0.36,
            inter_cohort_temp: 7.5,
            contrastive_lambda: 0.35,
            anchor_cov_bonus: 1.40,
            cohort_prior_bonus: 0.90,
            engram_copy_boost: DEFAULT_COPY_BOOST,
        }
    }
}

impl MinidoraTuningProfile {
    pub fn to_json_pretty(&self) -> String {
        format!(
            "{{\n  \"max_slot_pixels\": {},\n  \"slow_decay_thresh\": {:.4},\n  \"lexical_weight\": {:.4},\n  \"traj_cos_weight\": {:.4},\n  \"slow_cos_weight\": {:.4},\n  \"u4_gate_thresh\": {:.4},\n  \"inter_cohort_temp\": {:.4},\n  \"contrastive_lambda\": {:.4},\n  \"anchor_cov_bonus\": {:.4},\n  \"cohort_prior_bonus\": {:.4},\n  \"engram_copy_boost\": {:.4}\n}}\n",
            self.max_slot_pixels,
            self.slow_decay_thresh,
            self.lexical_weight,
            self.traj_cos_weight,
            self.slow_cos_weight,
            self.u4_gate_thresh,
            self.inter_cohort_temp,
            self.contrastive_lambda,
            self.anchor_cov_bonus,
            self.cohort_prior_bonus,
            self.engram_copy_boost
        )
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(path, self.to_json_pretty()).map_err(|e| e.to_string())
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let mut p = Self::default();
        for line in raw.lines() {
            let t = line
                .trim()
                .trim_matches(|c| c == '{' || c == '}' || c == ',');
            if t.is_empty() {
                continue;
            }
            let Some((k_raw, v_raw)) = t.split_once(':') else {
                continue;
            };
            let k = k_raw.trim().trim_matches('"');
            let v = v_raw.trim().trim_matches(',');
            match k {
                "max_slot_pixels" => {
                    p.max_slot_pixels = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "slow_decay_thresh" => {
                    p.slow_decay_thresh = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "lexical_weight" => {
                    p.lexical_weight = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "traj_cos_weight" => {
                    p.traj_cos_weight = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "slow_cos_weight" => {
                    p.slow_cos_weight = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "u4_gate_thresh" => {
                    p.u4_gate_thresh = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "inter_cohort_temp" => {
                    p.inter_cohort_temp = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "contrastive_lambda" => {
                    p.contrastive_lambda = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "anchor_cov_bonus" => {
                    p.anchor_cov_bonus = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "cohort_prior_bonus" => {
                    p.cohort_prior_bonus = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "engram_copy_boost" => {
                    p.engram_copy_boost = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                _ => {}
            }
        }
        Ok(p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotRole {
    CurrentFact,
    PastFact,
    Intention,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StyleRegister {
    PoliteJa,
    PlainJa,
    English,
}

#[derive(Clone, Debug)]
pub struct MicroSlot {
    pub text: String,
    pub role: SlotRole,
    pub aligned_pixels: Vec<[u8; 3]>,
    pub lexical_score: f32,
    pub traj_cos: f32,
    pub slow_cos: f32,
    pub resonance: f32,
    pub has_anchor_hit: bool,
}

#[derive(Clone, Debug)]
pub struct CompiledSlots {
    pub slots: Vec<MicroSlot>,
    pub style: StyleRegister,
    pub used_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct ExoskeletonOutput {
    pub answer: String,
    pub gated: bool,
    pub used_tokens: usize,
    pub active_slots: usize,
    pub top_resonance: f32,
    pub winning_cohort: usize,
    pub engram_selected: bool,
}

pub struct MinidoraExoskeleton<'a> {
    pub engine: &'a SwarmEngine<'a>,
    pub profile: MinidoraTuningProfile,
    pub fuse_engram_candidate: bool,
    slow_coords: Vec<(usize, usize)>,
}

impl<'a> MinidoraExoskeleton<'a> {
    pub fn new(engine: &'a SwarmEngine<'a>, profile: MinidoraTuningProfile) -> Self {
        let slow_coords = engine.model.slow_channel_coords(profile.slow_decay_thresh);
        Self {
            engine,
            profile,
            fuse_engram_candidate: false,
            slow_coords,
        }
    }

    /// Creates a Hybrid `Exoskeleton × Engram` executor that injects `ByteEngramCursor`'s
    /// free-form pointer-copied sequence directly into the Contrastive Byte-RGB Lattice.
    pub fn new_hybrid(engine: &'a SwarmEngine<'a>, profile: MinidoraTuningProfile) -> Self {
        let mut s = Self::new(engine, profile);
        s.fuse_engram_candidate = true;
        s
    }

    pub fn slow_channel_count(&self) -> usize {
        self.slow_coords.len()
    }

    pub fn answer_injection(
        &self,
        query: &str,
        inj: &InjectionPack,
        cfg: &SwarmConfig,
    ) -> ExoskeletonOutput {
        let compiled = self.compile_from_injection(inj, query);
        self.execute_compiled(query, compiled, false, cfg)
    }

    pub fn answer_raw_pack(
        &self,
        query: &str,
        raw_pack: &str,
        confidence: &str,
        budget_tokens: usize,
        cfg: &SwarmConfig,
    ) -> ExoskeletonOutput {
        if is_gated_insufficient(raw_pack, confidence) {
            return ExoskeletonOutput {
                answer: abstention_for_query(query).to_string(),
                gated: true,
                used_tokens: 0,
                active_slots: 0,
                top_resonance: 0.0,
                winning_cohort: 0,
                engram_selected: false,
            };
        }
        let compiled = self.compile_from_raw_pack(raw_pack, query, budget_tokens);
        self.execute_compiled(query, compiled, true, cfg)
    }

    pub fn compile_from_injection(&self, inj: &InjectionPack, query: &str) -> CompiledSlots {
        let mut style = infer_query_style(query);
        let mut raw_items: Vec<(String, SlotRole)> = Vec::new();

        if !inj.core_fused.is_empty() {
            for sent in split_atomic_clauses(&inj.core_fused, self.profile.max_slot_pixels * 3) {
                if is_pure_tone_directive(&sent) {
                    if sent.contains("丁寧")
                        || sent.contains("敬語")
                        || sent.contains("です")
                        || sent.contains("ます")
                    {
                        style = StyleRegister::PoliteJa;
                    }
                } else {
                    raw_items.push((sent, classify_slot_role("", false)));
                }
            }
        }

        for (idx, item) in inj.items.iter().enumerate() {
            let is_settled = inj.settled_flags.get(idx).copied().unwrap_or(false);
            let role_hint = classify_slot_role(item, is_settled);
            for sent in split_atomic_clauses(item, self.profile.max_slot_pixels * 3) {
                let role = if is_intention_text(&sent) {
                    SlotRole::Intention
                } else {
                    role_hint
                };
                raw_items.push((sent, role));
            }
        }

        let slots = raw_items
            .into_iter()
            .filter(|(t, _)| !t.trim().is_empty())
            .map(|(text, role)| {
                let slot_fmt = if self.engine.model.has_gla_adapter() { format!("\\n{}", escape_json_str_body(&text)) } else { format!("\n{text}") };
                let aligned_pixels = pack_aligned_rgb3(&slot_fmt);
                MicroSlot {
                    text,
                    role,
                    aligned_pixels,
                    lexical_score: 0.0,
                    traj_cos: 0.0,
                    slow_cos: 0.0,
                    resonance: 0.0,
                    has_anchor_hit: false,
                }
            })
            .collect();

        CompiledSlots {
            slots,
            style,
            used_tokens: inj.used_tokens,
        }
    }

    pub fn compile_from_raw_pack(
        &self,
        raw_pack: &str,
        query: &str,
        budget_tokens: usize,
    ) -> CompiledSlots {
        let budget = budget_tokens.max(1);
        let style = infer_query_style(query);
        let q_units = extract_content_units(query);
        let asks_past = query_asks_past(query);
        let normalized_pack = raw_pack
            .replace("<|endoftext|>", "\n")
            .replace("\\n", "\n");

        let mut candidates: Vec<(f32, usize, String, SlotRole)> = Vec::new();
        for (ord, chunk) in normalized_pack
            .split('\n')
            .flat_map(|l| l.split(" | "))
            .enumerate()
        {
            let trimmed = chunk.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed == "---" {
                continue;
            }
            let explicit_past = trimmed.contains("[PAST]");
            let explicit_curr = trimmed.contains("[CURRENT]");

            let mut clean = trimmed;
            for tag in ["[CURRENT]", "[PAST]", "根拠:", "記憶:"] {
                if let Some(rest) = clean.strip_prefix(tag) {
                    clean = rest.trim();
                }
            }
            if clean.is_empty() {
                continue;
            }

            for sent in split_atomic_clauses(clean, self.profile.max_slot_pixels * 3) {
                let role = if is_intention_text(&sent) {
                    SlotRole::Intention
                } else {
                    classify_slot_role(&sent, explicit_past && !explicit_curr)
                };
                let (lex, _) = lexical_anchor_overlap(&q_units, query, &sent);
                let temp_bonus = match (asks_past, role) {
                    (false, SlotRole::CurrentFact) if explicit_curr => 0.25,
                    (false, SlotRole::PastFact) => -0.15,
                    (true, SlotRole::PastFact) => 0.30,
                    _ => 0.0,
                };
                candidates.push((lex + temp_bonus, ord, sent, role));
            }
        }

        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut used_tokens = 0usize;
        let mut slots = Vec::new();
        let mut seen: Vec<String> = Vec::new();

        for (_, _, sent, role) in candidates {
            if seen.iter().any(|prev| prev == &sent) {
                continue;
            }
            let cost = estimate_o200k_tokens(&sent);
            if used_tokens + cost > budget && !slots.is_empty() {
                continue;
            }
            if used_tokens + cost <= budget || slots.is_empty() {
                used_tokens += cost;
                let slot_fmt = if self.engine.model.has_gla_adapter() { format!("\\n{}", escape_json_str_body(&sent)) } else { format!("\n{sent}") };
                let aligned_pixels = pack_aligned_rgb3(&slot_fmt);
                seen.push(sent.clone());
                slots.push(MicroSlot {
                    text: sent,
                    role,
                    aligned_pixels,
                    lexical_score: 0.0,
                    traj_cos: 0.0,
                    slow_cos: 0.0,
                    resonance: 0.0,
                    has_anchor_hit: false,
                });
            }
        }

        CompiledSlots {
            slots,
            style,
            used_tokens,
        }
    }

    /// Compiles a four-layer merged L1 pack into [`CompiledSlots`] without re-tokenising the
    /// already-budgeted evidence: style is inferred once, `ordered_items` map straight to micro
    /// slots, and every slice payload reuses its aligned RGB3 pixels (`len % 3 == 0`).
    pub fn compile_from_l1_pack(
        &self,
        pack: &crate::l1_cache::L1MergedPack,
        query: &str,
    ) -> CompiledSlots {
        let mut style = infer_query_style(query);

        if !pack.core_fused.trim().is_empty() {
            for sent in split_atomic_clauses(&pack.core_fused, self.profile.max_slot_pixels * 3) {
                if is_pure_tone_directive(&sent)
                    && (sent.contains("丁寧")
                        || sent.contains("敬語")
                        || sent.contains("です")
                        || sent.contains("ます"))
                {
                    style = StyleRegister::PoliteJa;
                }
            }
        }

        let mut slots: Vec<MicroSlot> = Vec::with_capacity(pack.ordered_items.len());
        for (text, role, _entry_type, pixels) in &pack.ordered_items {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let aligned_pixels = if pixels.is_empty() {
                pack_aligned_rgb3(&format!("\n{trimmed}"))
            } else {
                pixels.clone()
            };
            slots.push(MicroSlot {
                text: trimmed.to_string(),
                role: *role,
                aligned_pixels,
                lexical_score: 0.0,
                traj_cos: 0.0,
                slow_cos: 0.0,
                resonance: 0.0,
                has_anchor_hit: false,
            });
        }

        CompiledSlots {
            slots,
            style,
            used_tokens: pack.used_tokens,
        }
    }

    fn u4_abstention(query: &str, used_tokens: usize) -> ExoskeletonOutput {
        ExoskeletonOutput {
            answer: abstention_for_query(query).to_string(),
            gated: true,
            used_tokens,
            active_slots: 0,
            top_resonance: 0.0,
            winning_cohort: 0,
            engram_selected: false,
        }
    }

    fn l1_anchor_coverage(&self, query: &str, texts: &[String]) -> f32 {
        let q_units = extract_content_units(query);
        if q_units.is_empty() {
            // No measurable query units: treat a non-empty cache as fully covering, an empty one
            // as uncovered, so a shared cache never triggers a pointless `REPACK`.
            return if texts.is_empty() { 0.0 } else { 1.0 };
        }
        // Coverage is measured over the *current query's* content units, never over the whole
        // shared L1 cache: earlier queries may have accumulated unrelated chunks there.
        let covered = q_units
            .iter()
            .filter(|u| {
                texts.iter().any(|t| {
                    t.contains(u.as_str()) || t.to_ascii_lowercase().contains(u.as_str())
                })
            })
            .count();
        covered as f32 / q_units.len() as f32
    }

    const REPACK_COVERAGE_FLOOR: f32 = 0.34;

    /// Answers through a [`crate::receiver::KnowledgeSource`]: prefetch an L1 snapshot, merge the
    /// four layers within budget, and run at most one deterministic `REPACK` retry before the
    /// `U4` gate abstains.
    ///
    /// A remote error carrying a usable `REPACK` controller (`--external-error`) is recoverable,
    /// so the gate is deferred for it; a circuit-open / timeout / unreachable server is not, and
    /// abstains exactly as the offline path does.
    #[allow(clippy::too_many_arguments)]
    pub fn answer_with_receiver(
        &self,
        query: &str,
        local_entries: &[crate::neveremem::MemoryEntry],
        source: &dyn crate::receiver::KnowledgeSource,
        domains: &[u16],
        budget_tokens: usize,
        max_classification: u8,
        today_iso: Option<&str>,
        audience_filter: Option<&str>,
        external_error: Option<&str>,
        repack_ctrl: Option<&mut crate::repack::RepackController>,
        cfg: &SwarmConfig,
    ) -> ExoskeletonOutput {
        use crate::receiver::RemoteFallbackReason;

        let budget = budget_tokens.max(1);
        let remote_limit = cfg.topology.max_non_shared_slots().max(1);
        let active_intentions: Vec<String> = Vec::new();

        let mut fallback_reason: Option<RemoteFallbackReason> = None;
        let pack = match source.prefetch(query, domains, budget as u16) {
            Ok(snap) => {
                let idxs =
                    snap.select_chunks_for_domains(domains, max_classification, remote_limit);
                let remote_chunks: Vec<(&crate::l1_cache::CachedChunkMeta, &[[u8; 3]])> = idxs
                    .iter()
                    .filter_map(|&i| snap.chunks.get(i))
                    .map(|meta| (meta, snap.chunk_pixels(meta)))
                    .collect();
                crate::l1_cache::merge_four_layers_within_budget(
                    local_entries,
                    &remote_chunks,
                    query,
                    budget,
                    max_classification,
                    today_iso,
                    audience_filter,
                )
            }
            Err(reason) => {
                fallback_reason = Some(reason);
                crate::l1_cache::merge_four_layers_within_budget(
                    local_entries,
                    &[],
                    query,
                    budget,
                    max_classification,
                    today_iso,
                    audience_filter,
                )
            }
        };

        // A remote error with a usable REPACK controller is recoverable: defer the `U4` gate so
        // the single-shot `REPACK` retry below gets a chance to refill the empty pack. Only the
        // remote's own "insufficient evidence" answer qualifies — circuit-open, timeout,
        // checksum, protocol, and disconnected links stay strictly fail-closed.
        let repack_deferred = repack_ctrl.is_some()
            && external_error.is_some()
            && matches!(
                fallback_reason,
                None | Some(RemoteFallbackReason::InsufficientEvidence)
            );
        let remote_insufficient = match fallback_reason {
            Some(reason) => crate::babelea::is_remote_fallback_insufficient(reason),
            None => true,
        };
        if pack.fallback_insufficient && remote_insufficient && !repack_deferred {
            return Self::u4_abstention(query, 0);
        }

        let l1_covered_texts: Vec<String> = pack
            .ordered_items
            .iter()
            .map(|(text, _, _, _)| text.clone())
            .collect();
        let anchor_coverage = self.l1_anchor_coverage(query, &l1_covered_texts);

        let compiled = self.compile_from_l1_pack(&pack, query);
        if compiled.slots.is_empty() && !repack_deferred {
            return Self::u4_abstention(query, 0);
        }
        let first = self.execute_compiled(query, compiled, true, cfg);

        let wants_repack = external_error.is_some() || anchor_coverage < Self::REPACK_COVERAGE_FLOOR;
        if !wants_repack {
            return first;
        }
        let Some(ctrl) = repack_ctrl else {
            return first;
        };

        let slow_regs = {
            let q_px = pack_aligned_rgb3(query);
            self.engine
                .model
                .extract_dual_band_signature(&q_px, &self.slow_coords)
                .slow_regs
        };
        let payload = match external_error {
            Some(err) => ctrl.detect_on_error(
                Some(err),
                anchor_coverage,
                0.0,
                query,
                &active_intentions,
                &l1_covered_texts,
                0,
            ),
            None => ctrl.detect_stage_boundary(
                true,
                &slow_regs[..],
                query,
                &active_intentions,
                &l1_covered_texts,
            ),
        };
        let Some(payload) = payload else {
            return if repack_deferred {
                Self::u4_abstention(query, 0)
            } else {
                first
            };
        };

        // An empty `REPACK` request can never refill anything: answering it would either drop a
        // valid grounded result or force a spurious `U4` abstention.
        if payload.ident_keys.is_empty() && payload.spec_texts.is_empty() {
            return if repack_deferred {
                Self::u4_abstention(query, 0)
            } else {
                first
            };
        }

        let snap = match source.repack(
            payload.event,
            domains,
            &payload.ident_keys,
            &payload.spec_texts,
            budget as u16,
        ) {
            Ok(s) => s,
            Err(_) => {
                return if repack_deferred || first.gated {
                    Self::u4_abstention(query, 0)
                } else {
                    first
                }
            }
        };

        // Grounding query for the recovered pack: an `--external-error` query states intent only
        // ("どう対処すればいいですか？"), so the mechanically extracted error identifiers
        // (`SQLSTATE 40001`, `CVE-…`, `HTTP_503`, symbols) join it. Without this the repacked
        // evidence shares no lexical anchor with the query and the `U4` gate still abstains.
        let grounding_query: String =
            if external_error.is_some() && !payload.ident_keys.is_empty() {
                format!("{query} {}", payload.ident_keys.join(" "))
            } else {
                query.to_string()
            };

        let idxs = snap.select_chunks_for_domains(domains, max_classification, remote_limit);
        let remote_chunks: Vec<(&crate::l1_cache::CachedChunkMeta, &[[u8; 3]])> = idxs
            .iter()
            .filter_map(|&i| snap.chunks.get(i))
            .map(|meta| (meta, snap.chunk_pixels(meta)))
            .collect();
        let repacked = crate::l1_cache::merge_four_layers_within_budget(
            local_entries,
            &remote_chunks,
            &grounding_query,
            budget,
            max_classification,
            today_iso,
            audience_filter,
        );
        if repacked.remote_hits == 0 {
            return if repack_deferred || first.gated {
                Self::u4_abstention(query, 0)
            } else {
                first
            };
        }
        let recompiled = self.compile_from_l1_pack(&repacked, &grounding_query);
        if recompiled.slots.is_empty() {
            return if repack_deferred || first.gated {
                Self::u4_abstention(query, 0)
            } else {
                first
            };
        }
        // `execute_compiled` re-forks from a fresh `base_query_state`, so the retry cannot
        // inherit RNN drift from the first pass.
        self.execute_compiled(&grounding_query, recompiled, true, cfg)
    }

    fn execute_compiled(
        &self,
        query: &str,
        mut compiled: CompiledSlots,
        strict_u4: bool,
        cfg: &SwarmConfig,
    ) -> ExoskeletonOutput {
        if compiled.slots.is_empty() {
            return ExoskeletonOutput {
                answer: abstention_for_query(query).to_string(),
                gated: true,
                used_tokens: 0,
                active_slots: 0,
                top_resonance: 0.0,
                winning_cohort: 0,
                engram_selected: false,
            };
        }

        let model = self.engine.model;

        let q_px = pack_aligned_rgb3(query);
        let q_sig = model.extract_dual_band_signature(&q_px, &self.slow_coords);
        let q_units = extract_content_units(query);
        let asks_past = query_asks_past(query);
        let asks_action = query_asks_action(query);

        let mut any_anchor_hit = false;
        let mut has_current_competitor = false;
        let mut has_past_competitor = false;
        let mut slot_trajs: Vec<Vec<[f32; E]>> = Vec::with_capacity(compiled.slots.len());
        for sl in &mut compiled.slots {
            let (lex, hit) = lexical_anchor_overlap(&q_units, query, &sl.text);
            sl.lexical_score = lex;
            sl.has_anchor_hit = hit;
            if hit {
                any_anchor_hit = true;
            }
            if sl.role == SlotRole::CurrentFact && hit {
                has_current_competitor = true;
            }
            if sl.role == SlotRole::PastFact && (hit || asks_past) {
                has_past_competitor = true;
            }

            let s_px = pack_aligned_rgb3(&sl.text);
            let s_sig = model.extract_dual_band_signature(&s_px, &self.slow_coords);
            sl.traj_cos = dot_256(&q_sig.mean_traj, &s_sig.mean_traj).clamp(0.0, 1.0);
            sl.slow_cos = dot_slice(&q_sig.slow_regs, &s_sig.slow_regs).clamp(0.0, 1.0);
            slot_trajs.push(s_sig.pixel_traj);
        }

        let whitened_maxsim = compute_whitened_span_maxsim(&q_sig.pixel_traj, &slot_trajs);
        for (sl, &wms) in compiled.slots.iter_mut().zip(whitened_maxsim.iter()) {
            sl.traj_cos = (0.40 * sl.traj_cos + 0.60 * wms).clamp(0.0, 1.0);
        }

        for sl in &mut compiled.slots {
            let temporal_adj = match (asks_past, sl.role) {
                (false, SlotRole::PastFact) if has_current_competitor => -0.32,
                (false, SlotRole::CurrentFact) => 0.08,
                (true, SlotRole::PastFact) => 0.30,
                (true, SlotRole::CurrentFact) if has_past_competitor => -0.22,
                (_, SlotRole::Intention) if !asks_action && has_current_competitor => -0.18,
                _ => 0.0,
            };
            sl.resonance = (self.profile.lexical_weight * sl.lexical_score
                + self.profile.traj_cos_weight * sl.traj_cos
                + self.profile.slow_cos_weight * sl.slow_cos
                + temporal_adj)
                .max(0.0);
        }

        if any_anchor_hit && compiled.slots.len() >= 2 {
            let mut bridge_terms: Vec<String> = Vec::new();
            let mut peak_hit_res = 0.0f32;
            for sl in &compiled.slots {
                if sl.has_anchor_hit {
                    if sl.resonance > peak_hit_res {
                        peak_hit_res = sl.resonance;
                    }
                    for u in extract_content_units(&sl.text) {
                        if u.chars().count() >= 2 && !bridge_terms.contains(&u) {
                            bridge_terms.push(u);
                        }
                    }
                }
            }
            if !bridge_terms.is_empty() && peak_hit_res > 0.30 {
                for sl in &mut compiled.slots {
                    let needs_bridge = !sl.has_anchor_hit
                        || (asks_action && sl.role == SlotRole::Intention && sl.resonance < peak_hit_res * 0.80);
                    if needs_bridge
                        && (sl.role != SlotRole::Intention || asks_action)
                        && (sl.role != SlotRole::PastFact || asks_past)
                        && bridge_terms
                            .iter()
                            .any(|bt| !q_units.contains(bt) && sl.text.contains(bt.as_str()))
                    {
                        sl.resonance = sl.resonance.max(peak_hit_res * 0.88);
                        sl.has_anchor_hit = true;
                    }
                }
            }
        }

        let pre_texts: Vec<String> = compiled.slots.iter().map(|s| s.text.clone()).collect();
        let pre_chains = discover_multihop_chains(query, &q_units, &pre_texts, compiled.style);
        for ch in &pre_chains {
            let base_res = compiled.slots[ch.hop1_idx].resonance;
            if let Some(mid) = ch.mid_idx {
                compiled.slots[mid].resonance = compiled.slots[mid].resonance.max(base_res * 0.94);
                compiled.slots[mid].has_anchor_hit = true;
            }
            compiled.slots[ch.final_idx].resonance =
                compiled.slots[ch.final_idx].resonance.max(base_res * 0.96);
            compiled.slots[ch.final_idx].has_anchor_hit = true;
            any_anchor_hit = true;
        }

        let has_symbolic = is_symbolic_calc_query(query)
            && !synthesize_symbolic_candidates(
                query,
                &extract_topic_prefix(query),
                &pre_texts,
                compiled.style,
            )
            .is_empty();
        if has_symbolic {
            any_anchor_hit = true;
        }

        compiled
            .slots
            .sort_by(|a, b| b.resonance.total_cmp(&a.resonance));

        let sorted_texts: Vec<String> = compiled.slots.iter().map(|s| s.text.clone()).collect();
        let top_res = compiled.slots[0].resonance;
        let attr_incompatible = violates_u4_interrogative_attribute(query, &compiled.slots)
            || violates_possessive_target_u4(query, &sorted_texts, asks_action);
        if attr_incompatible
            || (!any_anchor_hit
                && (top_res < self.profile.u4_gate_thresh
                    || (strict_u4 && !q_units.is_empty() && compiled.slots[0].lexical_score < 0.08)))
        {
            return ExoskeletonOutput {
                answer: abstention_for_query(query).to_string(),
                gated: true,
                used_tokens: compiled.used_tokens,
                active_slots: compiled.slots.len(),
                top_resonance: top_res,
                winning_cohort: 0,
                engram_selected: false,
            };
        }

        // Layer 3: Query-First State Fork & Arbitrary-N Cohort-Separated Swarm
        let query_header = if model.has_gla_adapter() {
            format!("{{\"user\": \"{}", escape_json_str_body(query))
        } else {
            format!("### ユーザー:\n{query}")
        };
        let query_pixels = pack_aligned_rgb3(&query_header);
        let mut base_query_state = AgentState::new();
        let base_query_x =
            model.encode_pixels_unscaled(&query_pixels, &mut base_query_state, 0.0, cfg.seed, 0);
        if let Some(vl) = self.engine.vocab_layer {
            vl.inject_matched_gla_bindings(model, query, &mut base_query_state, 0.45);
        }

        let null_state = base_query_state.clone();
        let null_x = base_query_x;

        let n_agents = cfg.topology.num_agents().max(1);
        let active_k = compiled.slots.len().min(n_agents.max(4));
        let total_exec_agents = n_agents.max(active_k);

        // Agent-tile width: one eager tile holds ~1 MiB of pixel state, so the Layer 3 footprint
        // stays bounded even at 65,536 agents.
        const AGENT_TILE: usize = 256;

        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(total_exec_agents)
            .min(32);

        let mut cohort_x: Vec<[f32; E]> = Vec::with_capacity(active_k);
        let mut cohort_states: Vec<AgentState> = Vec::with_capacity(active_k);

        if total_exec_agents <= AGENT_TILE {
            let mut agent_states = vec![base_query_state; total_exec_agents];
            let mut agent_x = vec![[0.0f32; E]; total_exec_agents];

            if total_exec_agents == 1 || hw_threads <= 1 {
                for ag in 0..total_exec_agents {
                    let (slot_idx, _, _) = assign_agent_cohort(ag, total_exec_agents, active_k);
                    let ag_noise =
                        agent_noise_schedule(ag, total_exec_agents, active_k, cfg.noise);
                    agent_x[ag] = model.encode_pixels_unscaled(
                        &compiled.slots[slot_idx].aligned_pixels,
                        &mut agent_states[ag],
                        ag_noise,
                        cfg.seed.wrapping_add(17),
                        ag,
                    );
                }
            } else {
                let chunk_size = total_exec_agents.div_ceil(hw_threads);
                std::thread::scope(|s| {
                    for (chunk_idx, (st_chunk, x_chunk)) in agent_states
                        .chunks_mut(chunk_size)
                        .zip(agent_x.chunks_mut(chunk_size))
                        .enumerate()
                    {
                        let base_ag = chunk_idx * chunk_size;
                        let slots_ref = &compiled.slots[..active_k];
                        let base_noise = cfg.noise;
                        let seed = cfg.seed;
                        s.spawn(move || {
                            for (local_i, (st, xl)) in
                                st_chunk.iter_mut().zip(x_chunk.iter_mut()).enumerate()
                            {
                                let ag = base_ag + local_i;
                                let (slot_idx, _, _) =
                                    assign_agent_cohort(ag, total_exec_agents, active_k);
                                let ag_noise = agent_noise_schedule(
                                    ag,
                                    total_exec_agents,
                                    active_k,
                                    base_noise,
                                );
                                *xl = model.encode_pixels_unscaled(
                                    &slots_ref[slot_idx].aligned_pixels,
                                    st,
                                    ag_noise,
                                    seed.wrapping_add(17),
                                    ag,
                                );
                            }
                        });
                    }
                });
            }

            for slot_idx in 0..active_k {
                let mut grp_x = Vec::new();
                let mut grp_st = Vec::new();
                for ag in 0..total_exec_agents {
                    let (s_i, _, _) = assign_agent_cohort(ag, total_exec_agents, active_k);
                    if s_i == slot_idx {
                        grp_x.push(agent_x[ag]);
                        grp_st.push(agent_states[ag].clone());
                    }
                }
                let (fx, mut fst) = fuse_cohort_states_and_hidden(
                    &grp_x,
                    &grp_st,
                    cfg.comm_rounds,
                    self.engine.rl_mixer,
                );
                if let Some(vl) = self.engine.vocab_layer {
                    vl.inject_matched_gla_bindings(
                        model,
                        &compiled.slots[slot_idx].text,
                        &mut fst,
                        1.0,
                    );
                }
                cohort_x.push(fx);
                cohort_states.push(fst);
            }
        } else {
            // Tiled path: encode and fuse `AGENT_TILE`-wide agent tiles, then fold the tile
            // results into the cohort accumulators weighted by agent count. No full-length agent
            // vector is ever allocated. `AgentState::add_scaled` accumulates the PNRLM4 layers,
            // the lag-aligned Conv1d history and the GLA associative KV matrices, so a 3.42M
            // PNRLM4 and an 8.17M GLA model run identically.
            let tiles = total_exec_agents.div_ceil(AGENT_TILE);
            let tile_threads = hw_threads.min(tiles).max(1);
            let tiles_per_thread = tiles.div_ceil(tile_threads);
            let slots_ref = &compiled.slots[..active_k];
            let base_noise = cfg.noise;
            let seed = cfg.seed.wrapping_add(17);
            let comm_rounds = cfg.comm_rounds;
            let rl = self.engine.rl_mixer;

            // Exact agent count per cohort, so every accumulated tile result is normalised
            // without a second pass over the fused states.
            let mut cohort_count = vec![0usize; active_k];
            for ag in 0..total_exec_agents {
                let (slot_idx, _, _) = assign_agent_cohort(ag, total_exec_agents, active_k);
                cohort_count[slot_idx] += 1;
            }

            type TilePart = (usize, usize, [f32; E], AgentState);
            let run_tile = |tile: usize, initial: &AgentState| -> Vec<TilePart> {
                let start = tile * AGENT_TILE;
                let end = (start + AGENT_TILE).min(total_exec_agents);
                let len = end - start;
                let mut tile_states = vec![initial.clone(); len];
                let mut tile_x = vec![[0.0f32; E]; len];
                for (local_i, (st, xl)) in
                    tile_states.iter_mut().zip(tile_x.iter_mut()).enumerate()
                {
                    let ag = start + local_i;
                    let (slot_idx, _, _) = assign_agent_cohort(ag, total_exec_agents, active_k);
                    let ag_noise =
                        agent_noise_schedule(ag, total_exec_agents, active_k, base_noise);
                    *xl = model.encode_pixels_unscaled(
                        &slots_ref[slot_idx].aligned_pixels,
                        st,
                        ag_noise,
                        seed,
                        ag,
                    );
                }
                let mut fused: Vec<TilePart> = Vec::with_capacity(active_k);
                for k in 0..active_k {
                    if cohort_count[k] == 0 {
                        continue;
                    }
                    let mut grp_x: Vec<[f32; E]> = Vec::with_capacity(len);
                    let mut grp_st: Vec<AgentState> = Vec::with_capacity(len);
                    for local_i in 0..len {
                        let ag = start + local_i;
                        let (s_i, _, _) = assign_agent_cohort(ag, total_exec_agents, active_k);
                        if s_i == k {
                            grp_x.push(tile_x[local_i]);
                            grp_st.push(tile_states[local_i].clone());
                        }
                    }
                    if grp_x.is_empty() {
                        continue;
                    }
                    let (fx, fst) = fuse_cohort_states_and_hidden(&grp_x, &grp_st, comm_rounds, rl);
                    fused.push((k, grp_x.len(), fx, fst));
                }
                fused
            };

            let mut parts: Vec<Vec<TilePart>> = Vec::new();
            if tile_threads <= 1 || tiles <= 1 {
                for tile in 0..tiles {
                    parts.push(run_tile(tile, &base_query_state));
                }
            } else {
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(tile_threads);
                    for tid in 0..tile_threads {
                        let first = tid * tiles_per_thread;
                        let last = (first + tiles_per_thread).min(tiles);
                        if first >= last {
                            continue;
                        }
                        let tile_fn = &run_tile;
                        let mine = base_query_state.clone();
                        handles.push(s.spawn(move || {
                            let mut local: Vec<TilePart> = Vec::new();
                            for tile in first..last {
                                local.extend(tile_fn(tile, &mine));
                            }
                            local
                        }));
                    }
                    for h in handles {
                        if let Ok(local) = h.join() {
                            parts.push(local);
                        }
                    }
                });
            }

            let mut acc_x = vec![[0.0f32; E]; active_k];
            let mut acc_states: Vec<AgentState> =
                (0..active_k).map(|_| AgentState::new()).collect();
            for part in parts {
                for (k, count, fx, fst) in part {
                    let share = if cohort_count[k] == 0 {
                        0.0
                    } else {
                        count as f32 / cohort_count[k] as f32
                    };
                    if share == 0.0 {
                        continue;
                    }
                    for d in 0..E {
                        acc_x[k][d] = share.mul_add(fx[d], acc_x[k][d]);
                    }
                    acc_states[k].add_scaled(share, &fst);
                }
            }
            for k in 0..active_k {
                if cohort_count[k] == 0 {
                    cohort_x.push(null_x);
                    cohort_states.push(null_state.clone());
                    continue;
                }
                if let Some(vl) = self.engine.vocab_layer {
                    vl.inject_matched_gla_bindings(
                        model,
                        &compiled.slots[k].text,
                        &mut acc_states[k],
                        1.0,
                    );
                }
                cohort_x.push(acc_x[k]);
                cohort_states.push(acc_states[k].clone());
            }
        }

        let mut raw_logits = Vec::with_capacity(active_k);
        let mut max_logit = f32::NEG_INFINITY;
        for k in 0..active_k {
            let shift = l2_distance_256(&cohort_x[k], &null_x) / (E as f32).sqrt();
            let rl_bonus = self
                .engine
                .rl_mixer
                .map(|rl| rl.score_state(&cohort_x[k]).clamp(-5.0, 5.0) * 0.25)
                .unwrap_or(0.0);
            let lg =
                self.profile.inter_cohort_temp * compiled.slots[k].resonance + 0.35 * shift + rl_bonus;
            if lg > max_logit {
                max_logit = lg;
            }
            raw_logits.push(lg);
        }
        let mut cohort_weights = vec![0.0f32; active_k];
        let mut w_sum = 0.0f32;
        for k in 0..active_k {
            cohort_weights[k] = (raw_logits[k] - max_logit).exp();
            w_sum += cohort_weights[k];
        }
        for w in &mut cohort_weights {
            *w /= w_sum.max(1e-6);
        }

        let mut fused_swarm_state = AgentState::new();
        for (k, &wk) in cohort_weights.iter().enumerate() {
            if wk < 0.02 {
                continue;
            }
            fused_swarm_state.add_scaled(wk, &cohort_states[k]);
        }

        let (answer, engram_selected) = self.decode_contrastive_lattice(
            query,
            &compiled.slots[..active_k],
            compiled.style,
            asks_action,
            asks_past,
            &fused_swarm_state,
            &null_state,
            cfg,
        );

        ExoskeletonOutput {
            answer,
            gated: false,
            used_tokens: compiled.used_tokens,
            active_slots: active_k,
            top_resonance: top_res,
            winning_cohort: 0,
            engram_selected,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_contrastive_lattice(
        &self,
        query: &str,
        slots: &[MicroSlot],
        style: StyleRegister,
        asks_action: bool,
        asks_past: bool,
        swarm_state: &AgentState,
        null_state: &AgentState,
        cfg: &SwarmConfig,
    ) -> (String, bool) {
        let model = self.engine.model;
        let topic_pfx = extract_topic_prefix(query);
        let mut candidates = build_candidate_lattice(query, &topic_pfx, slots, style, asks_action);

        // Phase 3 Hybrid Fusion: Inject `ByteEngramCursor` pointer-copied path into the lattice!
        if self.fuse_engram_candidate && self.profile.engram_copy_boost > 0.0 && !slots.is_empty() {
            let top_res = slots[0].resonance;
            let evidence_pairs: Vec<(String, bool)> = slots
                .iter()
                .filter(|s| {
                    s.resonance >= top_res * 0.55
                        && (asks_past || s.role != SlotRole::PastFact || slots.len() == 1)
                })
                .take(4)
                .map(|s| (s.text.clone(), s.role != SlotRole::Intention))
                .collect();

            if evidence_pairs.iter().any(|(_, elig)| *elig) {
                let mut eng_cfg = cfg.clone();
                let target_px = (slots[0].text.len() / 3 + 3).clamp(10, 22);
                eng_cfg.max_pixels = cfg.max_pixels.min(target_px).max(10);
                let eng_out = self.engine.generate_grounded(
                    "",
                    &evidence_pairs,
                    query,
                    &eng_cfg,
                    self.profile.engram_copy_boost,
                );
                let trimmed_eng = trim_grounded_engram_sentences(&eng_out, &evidence_pairs);
                let cleaned = trimmed_eng.trim();
                if is_usable_engram_candidate(cleaned) {
                    let primary_anchors = extract_must_anchors(&slots[0].text, query);
                    if !candidates.iter().any(|c| c.text == cleaned) {
                        candidates.push(LatticeCandidate {
                            text: cleaned.to_string(),
                            must_anchors: primary_anchors.clone(),
                            source_resonance: top_res,
                            synthesis_bonus: 0.05,
                            from_engram: true,
                        });
                    }
                    if matches!(style, StyleRegister::PoliteJa) {
                        let pol_eng = to_polite_japanese(cleaned);
                        if !candidates.iter().any(|c| c.text == pol_eng) {
                            candidates.push(LatticeCandidate {
                                text: pol_eng,
                                must_anchors: primary_anchors,
                                source_resonance: top_res,
                                synthesis_bonus: 0.08,
                                from_engram: true,
                            });
                        }
                    }
                }
            }
        }

        if candidates.is_empty() {
            return (slots[0].text.clone(), false);
        }
        if candidates.len() == 1 {
            return (candidates[0].text.clone(), candidates[0].from_engram);
        }

        let cue: &[u8] = if model.has_gla_adapter() {
            b"\", \"assistant\": \""
        } else {
            b"\n### \xe3\x82\xa2\xe3\x82\xb7\xe3\x82\xb9\xe3\x82\xbf\xe3\x83\xb3\xe3\x83\x88:\n"
        };
        let (cue_px, cue_rem) = pack_utf8_to_pixels(cue);

        let mut pre_swarm_st = swarm_state.clone();
        let pre_swarm_x = model.encode_pixels_unscaled(&cue_px, &mut pre_swarm_st, 0.0, 1, 0);
        let pre_swarm_h = model.apply_final_norm(&pre_swarm_x);

        let mut pre_null_st = null_state.clone();
        let pre_null_x = model.encode_pixels_unscaled(&cue_px, &mut pre_null_st, 0.0, 1, 0);
        let pre_null_h = model.apply_final_norm(&pre_null_x);

        let q_units = extract_content_units(query);
        let lam = self.profile.contrastive_lambda;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_text = candidates[0].text.clone();
        let mut best_engram = candidates[0].from_engram;

        let mut prev_pixels: Vec<[u8; 3]> = Vec::new();
        let mut prev_ckpts: Vec<(AgentState, [f32; E], AgentState, [f32; E], f32, usize)> =
            Vec::new();

        for cand in &candidates {
            let (eval_surface, cand_vids) = if let Some(vl) = self.engine.vocab_layer {
                vl.rewrite_oov_to_anchors(&cand.text)
            } else {
                (cand.text.clone(), Vec::new())
            };
            let mut full_bytes = Vec::with_capacity(cue_rem.len() + eval_surface.len() + 3);
            full_bytes.extend_from_slice(cue_rem);
            full_bytes.extend_from_slice(eval_surface.as_bytes());
            let valid_len = full_bytes.len();
            let pad = (3 - (valid_len % 3)) % 3;
            for _ in 0..pad {
                full_bytes.push(b'\n');
            }

            let cur_pixels: Vec<[u8; 3]> = full_bytes
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect();

            let safe_reuse = cur_pixels
                .len()
                .saturating_sub(1)
                .min(prev_pixels.len().saturating_sub(1));
            let mut shared = 0usize;
            while shared < safe_reuse && cur_pixels[shared] == prev_pixels[shared] {
                shared += 1;
            }

            let (mut s_st, mut s_h, mut n_st, mut n_h, mut ll_acc, mut byte_cnt) = if shared > 0 {
                prev_ckpts[shared - 1].clone()
            } else {
                (
                    pre_swarm_st.clone(),
                    pre_swarm_h,
                    pre_null_st.clone(),
                    pre_null_h,
                    0.0f32,
                    0usize,
                )
            };
            prev_ckpts.truncate(shared);

            for (offset, &rgb) in cur_pixels[shared..].iter().enumerate() {
                let p_idx = shared + offset;
                let swarm_lps = model.rgb_triple_log_probs(&s_h, rgb);
                let null_lps = model.rgb_triple_log_probs(&n_h, rgb);

                for sub in 0..3 {
                    let global_b = p_idx * 3 + sub;
                    if global_b >= cue_rem.len() && global_b < valid_len {
                        ll_acc += (1.0 + lam) * swarm_lps[sub] - lam * null_lps[sub];
                        byte_cnt += 1;
                    }
                }

                let sx = model.step_pixel_unscaled(rgb, &mut s_st, 0.0, 1, 0);
                s_h = model.apply_final_norm(&sx);
                let nx = model.step_pixel_unscaled(rgb, &mut n_st, 0.0, 1, 0);
                n_h = model.apply_final_norm(&nx);

                prev_ckpts.push((s_st.clone(), s_h, n_st.clone(), n_h, ll_acc, byte_cnt));
            }
            prev_pixels = cur_pixels;

            let ll_temp = if model.has_gla_adapter() { 0.52 } else { 1.0 };
            let mean_contrastive_ll = (ll_acc / (byte_cnt.max(1) as f32)) * ll_temp;
            let must_cov = anchor_coverage_ratio(&cand.must_anchors, &cand.text);
            let rep_pen = duplicate_phrase_penalty(&cand.text);
            let style_bonus =
                if matches!(style, StyleRegister::PoliteJa) && is_polite_japanese(&cand.text) {
                    0.18
                } else {
                    0.0
                };

            let (q_lex, _) = lexical_anchor_overlap(&q_units, query, &cand.text);
            let topic_bonus = if !topic_pfx.is_empty() && cand.text.starts_with(&topic_pfx) {
                0.42
            } else {
                0.0
            };
            let gla_vocab_bonus = if let Some(vl) = self.engine.vocab_layer {
                (vl.mean_gla_energy(model, &pre_swarm_st, &cand_vids) * 0.08).min(0.10)
            } else {
                0.0
            };
            let total = mean_contrastive_ll
                + self.profile.anchor_cov_bonus * must_cov
                + self.profile.cohort_prior_bonus * cand.source_resonance
                + 0.45 * q_lex
                + topic_bonus
                + cand.synthesis_bonus
                + style_bonus
                + gla_vocab_bonus
                - rep_pen;

            if total > best_score {
                best_score = total;
                best_text = cand.text.clone();
                best_engram = cand.from_engram;
            }
        }

        (best_text, best_engram)
    }
}

fn trim_grounded_engram_sentences(raw: &str, evidence_pairs: &[(String, bool)]) -> String {
    let mut ev_blob = String::new();
    for (txt, _) in evidence_pairs {
        ev_blob.push_str(txt);
        ev_blob.push('\n');
    }
    let ev_low = ev_blob.to_ascii_lowercase();
    let mut kept = Vec::new();
    for sent in split_atomic_clauses(raw.trim(), 256) {
        let st = sent.trim();
        if st.is_empty() {
            continue;
        }
        if !st.ends_with(['。', '！', '？', '.', '!', '?']) {
            break;
        }
        let units = extract_content_units(st);
        if units.is_empty() {
            break;
        }
        let hits = units
            .iter()
            .filter(|u| u.chars().count() >= 2 && (ev_blob.contains(u.as_str()) || ev_low.contains(u.as_str())))
            .count();
        let ratio = (hits as f32) / (units.len() as f32);
        if ratio >= 0.65 {
            kept.push(st.to_string());
        } else {
            break;
        }
    }
    if contains_cjk_or_kana(raw) {
        kept.join("")
    } else {
        kept.join(" ")
    }
}

fn is_usable_engram_candidate(s: &str) -> bool {
    if s.chars().count() < 4 || s.contains('\u{FFFD}') {
        return false;
    }
    for bad in ["私はAI", "申し訳ありません", "このフレーズは", "そのような文"] {
        if s.contains(bad) {
            return false;
        }
    }
    true
}

/// Attribute-aware `U4` check: catches high-similarity entity traps where the subject matches
/// (e.g. `"本番環境"`) but the specifically queried quantitative/temporal/contact attribute
/// (`"月額コストはいくら"`, `"予約日はいつ"`, `"電話番号は何番"`, `"monthly cost"`) is absent.
fn violates_u4_interrogative_attribute(query: &str, ranked_slots: &[MicroSlot]) -> bool {
    let ql = query.to_ascii_lowercase();
    let active: Vec<&str> = ranked_slots
        .iter()
        .take(3)
        .filter(|s| s.has_anchor_hit || s.resonance >= 0.35)
        .map(|s| s.text.as_str())
        .collect();
    if active.is_empty() {
        return false;
    }

    // 1. Price / Cost / Fee queries require a currency, fee, or free-admission indicator
    let asks_price = query.contains("いくら")
        || query.contains("何円")
        || query.contains("料金")
        || query.contains("コスト")
        || query.contains("費用")
        || ql.contains("how much")
        || ql.contains("monthly cost")
        || ql.contains("price")
        || ql.contains("admission fee");
    if asks_price {
        let has_money = active.iter().any(|s| {
            let sl = s.to_ascii_lowercase();
            s.contains('円')
                || s.contains("ドル")
                || s.contains("無料")
                || s.contains("有料")
                || s.contains("料金")
                || s.contains("予算")
                || s.contains("入館料")
                || s.contains('$')
                || sl.contains("dollar")
                || sl.contains("usd")
                || sl.contains("yen")
                || sl.contains("cost")
                || sl.contains("price")
                || sl.contains("free")
        });
        if !has_money {
            return true;
        }
    }

    // 2. Date / Time / When / Expiration queries require a digit or temporal noun
    let asks_time = query.contains("いつ")
        || query.contains("何時")
        || query.contains("何日")
        || query.contains("何曜日")
        || query.contains("有効期限")
        || ql.starts_with("when ")
        || ql.contains("what time")
        || ql.contains("expiration date");
    if asks_time {
        let has_time = active.iter().any(|s| {
            let sl = s.to_ascii_lowercase();
            s.chars().any(|c| c.is_ascii_digit())
                || s.contains("曜日")
                || s.contains("昨日")
                || s.contains("明日")
                || s.contains("今日")
                || s.contains("深夜")
                || s.contains("午前")
                || s.contains("午後")
                || sl.contains("monday")
                || sl.contains("tuesday")
                || sl.contains("wednesday")
                || sl.contains("thursday")
                || sl.contains("friday")
                || sl.contains("second")
                || sl.contains("hour")
                || sl.contains("day")
        });
        if !has_time {
            return true;
        }
    }

    // 3. Phone number / Contact ID queries require phone/tel or port/ID match
    let asks_phone =
        query.contains("電話番号") || ql.contains("phone number") || ql.contains("telephone");
    if asks_phone {
        let has_phone = active.iter().any(|s| {
            let sl = s.to_ascii_lowercase();
            s.contains("電話") || sl.contains("tel") || sl.contains("phone")
        });
        if !has_phone {
            return true;
        }
    }

    false
}

#[derive(Clone, Debug)]
struct LatticeCandidate {
    text: String,
    must_anchors: Vec<String>,
    source_resonance: f32,
    synthesis_bonus: f32,
    from_engram: bool,
}

fn build_candidate_lattice(
    query: &str,
    topic_pfx: &str,
    slots: &[MicroSlot],
    style: StyleRegister,
    asks_action: bool,
) -> Vec<LatticeCandidate> {
    let mut out: Vec<LatticeCandidate> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let polite = matches!(style, StyleRegister::PoliteJa);

    let mut push_cand = |txt: String, anchors: Vec<String>, res: f32, bonus: f32| {
        let clean = txt.trim().to_string();
        if clean.chars().count() < 2 || seen.iter().any(|s| s == &clean) {
            return;
        }
        seen.push(clean.clone());
        out.push(LatticeCandidate {
            text: clean,
            must_anchors: anchors,
            source_resonance: res,
            synthesis_bonus: bonus,
            from_engram: false,
        });
    };

    let top_res = slots.first().map(|s| s.resonance).unwrap_or(0.0);
    let top_lex = slots
        .iter()
        .filter(|s| s.role != SlotRole::Intention)
        .map(|s| s.lexical_score)
        .fold(0.0f32, f32::max);
    let asks_past = query_asks_past(query);
    let lead_role = slots.first().map(|s| s.role);
    let top_facts: Vec<&MicroSlot> = slots
        .iter()
        .filter(|s| {
            if s.role == SlotRole::Intention || s.resonance < top_res * 0.65 {
                return false;
            }
            if top_lex >= 0.25 && (!s.has_anchor_hit || (s.lexical_score > 0.0 && s.lexical_score < top_lex * 0.72)) {
                return false;
            }
            if !asks_past && lead_role == Some(SlotRole::CurrentFact) && s.role == SlotRole::PastFact {
                return false;
            }
            if asks_past && lead_role == Some(SlotRole::PastFact) && s.role == SlotRole::CurrentFact {
                return false;
            }
            true
        })
        .take(3)
        .collect();
    let top_intentions: Vec<&MicroSlot> = slots
        .iter()
        .filter(|s| s.role == SlotRole::Intention && s.resonance >= top_res * 0.60)
        .take(2)
        .collect();

    let all_slot_texts: Vec<String> = slots
        .iter()
        .filter(|s| s.role != SlotRole::Intention)
        .map(|s| s.text.clone())
        .collect();
    let q_units_lat = extract_content_units(query);
    let mh_chains = discover_multihop_chains(query, &q_units_lat, &all_slot_texts, style);

    for fact in &top_facts {
        let anchors = extract_must_anchors(&fact.text, query);
        push_cand(fact.text.clone(), anchors.clone(), fact.resonance, 0.0);

        if polite {
            let pol = to_polite_japanese(&fact.text);
            push_cand(pol, anchors.clone(), fact.resonance, 0.05);
        }

        if !topic_pfx.is_empty()
            && mh_chains.is_empty()
            && !crate::reasoning::has_explicit_coordination(query)
        {
            if let Some(pos) = fact.text.find(topic_pfx) {
                let tail = &fact.text[pos + topic_pfx.len()..];
                if !tail.is_empty() {
                    let joined = format!("{topic_pfx}{tail}");
                    push_cand(joined.clone(), anchors.clone(), fact.resonance, 0.06);
                    if polite {
                        push_cand(
                            to_polite_japanese(&joined),
                            anchors.clone(),
                            fact.resonance,
                            0.08,
                        );
                    }
                }
            } else {
                for sep in ["は", "が"] {
                    if let Some(k) = fact.text.find(sep) {
                        let tail = &fact.text[k + sep.len()..];
                        if tail.chars().count() >= 3 {
                            let cand = format!("{topic_pfx}{tail}");
                            push_cand(cand.clone(), anchors.clone(), fact.resonance, 0.0);
                            if polite {
                                push_cand(
                                    to_polite_japanese(&cand),
                                    anchors.clone(),
                                    fact.resonance,
                                    0.04,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    if asks_action || top_facts.is_empty() {
        for intent in &top_intentions {
            if let Some(action_core) = extract_intention_action(&intent.text) {
                let intent_anchors = extract_must_anchors(&action_core, query);
                let advice = format_action_advice(&action_core, polite);
                push_cand(advice.clone(), intent_anchors.clone(), intent.resonance, 0.08);

                if let Some(primary_fact) = top_facts.first() {
                    let mut combined_anchors = extract_must_anchors(&primary_fact.text, query);
                    for a in &intent_anchors {
                        if !combined_anchors.contains(a) {
                            combined_anchors.push(a.clone());
                        }
                    }
                    let stem = strip_terminal_period(&primary_fact.text);
                    let connector = if stem.ends_with("いる")
                        || (stem.ends_with("ある") && !stem.ends_with("である"))
                        || stem.ends_with("ます")
                    {
                        format!("{stem}ので、{advice}")
                    } else {
                        let f_pol = if polite {
                            to_polite_japanese(&primary_fact.text)
                        } else {
                            primary_fact.text.clone()
                        };
                        format!("{f_pol}{advice}")
                    };
                    let avg_res = 0.5 * (primary_fact.resonance + intent.resonance);
                    push_cand(connector, combined_anchors, avg_res, 0.46);
                }
            }
        }
    }



    // Zero-training Symbolic Micro-Operators (chronological min/max, day-delta, unit sum, count)
    if is_symbolic_calc_query(query) {
        let relevant_texts: Vec<String> = if slots.iter().filter(|s| s.has_anchor_hit).count() >= 2 {
            slots
                .iter()
                .filter(|s| s.role != SlotRole::Intention && s.has_anchor_hit)
                .map(|s| s.text.clone())
                .collect()
        } else {
            all_slot_texts.clone()
        };
        for (sym_txt, sym_anchors) in
            synthesize_symbolic_candidates(query, topic_pfx, &relevant_texts, style)
        {
            push_cand(sym_txt, sym_anchors, top_res, 1.15);
        }
    }

    // Zero-training 2-3 Hop Transitive Entity-Chain Candidates
    for ch in mh_chains {
        let mut mh_anchors = extract_must_anchors(&all_slot_texts[ch.hop1_idx], query);
        for a in extract_must_anchors(&all_slot_texts[ch.final_idx], query) {
            if !mh_anchors.contains(&a) {
                mh_anchors.push(a);
            }
        }
        let hop1_res = slots.get(ch.hop1_idx).map_or(top_res, |s| s.resonance);
        push_cand(ch.synthesized_text, mh_anchors, hop1_res, 0.92);
    }

    // Zero-training Submodular Coordinated Multi-Clause Synthesis (`AとB` / `A and B`)
    if let Some((i1, i2, coord_txt)) =
        synthesize_coordinated_multiclause(query, &q_units_lat, &all_slot_texts, style)
    {
        let mut coord_anchors = extract_must_anchors(&all_slot_texts[i1], query);
        for a in extract_must_anchors(&all_slot_texts[i2], query) {
            if !coord_anchors.contains(&a) {
                coord_anchors.push(a);
            }
        }
        push_cand(coord_txt, coord_anchors, top_res, 0.95);
    }

    if top_facts.len() >= 2 {
        let f0 = top_facts[0];
        let f1 = top_facts[1];
        if f0.role == SlotRole::CurrentFact
            && f1.role == SlotRole::CurrentFact
            && (f0.resonance - f1.resonance).abs() <= 0.04
            && has_conflicting_digits_or_negation(&f0.text, &f1.text)
        {
            let mut both_anchors = extract_must_anchors(&f0.text, query);
            for a in extract_must_anchors(&f1.text, query) {
                if !both_anchors.contains(&a) {
                    both_anchors.push(a);
                }
            }
            let a_txt = if polite {
                to_polite_japanese(&f0.text)
            } else {
                f0.text.clone()
            };
            let b_txt = if polite {
                to_polite_japanese(&f1.text)
            } else {
                f1.text.clone()
            };
            push_cand(
                format!("{a_txt}また、{b_txt}"),
                both_anchors,
                f0.resonance,
                0.15,
            );
        }
    }

    out
}

#[derive(Clone, Debug, Default)]
pub struct QaBenchCase {
    pub id: String,
    pub query: String,
    pub pack: String,
    pub gold_answer: String,
    pub expect_abstain: bool,
}

#[derive(Clone, Debug)]
pub struct TuneReport {
    pub initial_f1: f32,
    pub final_f1: f32,
    pub cases: usize,
    pub best_profile: MinidoraTuningProfile,
}

pub fn load_qa_bench_jsonl(path: &Path) -> Result<Vec<QaBenchCase>, String> {
    let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut cases = Vec::new();
    for (ln_no, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        cases.push(parse_qa_bench_line(t).map_err(|e| format!("line {}: {e}", ln_no + 1))?);
    }
    if cases.is_empty() {
        return Err("benchmark JSONL contains 0 valid cases".into());
    }
    Ok(cases)
}

pub fn parse_qa_bench_line(line: &str) -> Result<QaBenchCase, String> {
    let rec = crate::babelea::parse_babelea_jsonl_ext(line)?;
    Ok(QaBenchCase {
        id: rec.id,
        query: rec.query,
        pack: rec.pack,
        gold_answer: rec.answer,
        expect_abstain: rec.abstain || rec.confidence.eq_ignore_ascii_case("insufficient"),
    })
}

pub fn evaluate_profile_f1(
    engine: &SwarmEngine<'_>,
    cases: &[QaBenchCase],
    profile: &MinidoraTuningProfile,
    budget_tokens: usize,
    cfg: &SwarmConfig,
) -> f32 {
    evaluate_profile_f1_with_mode(engine, cases, profile, budget_tokens, true, cfg)
}

pub fn evaluate_profile_f1_with_mode(
    engine: &SwarmEngine<'_>,
    cases: &[QaBenchCase],
    profile: &MinidoraTuningProfile,
    budget_tokens: usize,
    hybrid: bool,
    cfg: &SwarmConfig,
) -> f32 {
    if cases.is_empty() {
        return 0.0;
    }
    let exo = if hybrid {
        MinidoraExoskeleton::new_hybrid(engine, profile.clone())
    } else {
        MinidoraExoskeleton::new(engine, profile.clone())
    };
    let mut sum = 0.0f32;
    for c in cases {
        let conf = if c.pack.trim().is_empty() {
            "insufficient"
        } else {
            "high"
        };
        let out = exo.answer_raw_pack(&c.query, &c.pack, conf, budget_tokens, cfg);
        let sc = if c.expect_abstain {
            if out.gated {
                1.0
            } else {
                0.0
            }
        } else if out.gated {
            0.0
        } else {
            grounded_answer_f1(&out.answer, &c.gold_answer)
        };
        sum += sc;
    }
    sum / (cases.len() as f32)
}

pub fn tune_exoskeleton_profile(
    engine: &SwarmEngine<'_>,
    cases: &[QaBenchCase],
    initial: MinidoraTuningProfile,
    budget_tokens: usize,
    cfg: &SwarmConfig,
    rounds: usize,
) -> TuneReport {
    let initial_f1 = evaluate_profile_f1(engine, cases, &initial, budget_tokens, cfg);
    let mut best = initial;
    let mut best_f1 = initial_f1;

    for pass in 0..rounds.max(1) {
        let scale = 0.65f32.powi(pass as i32);
        let steps: &[(usize, f32)] = &[
            (0, 0.12 * scale),
            (1, 0.10 * scale),
            (2, 0.08 * scale),
            (3, 0.06 * scale),
            (4, 2.00 * scale),
            (5, 0.15 * scale),
            (6, 0.30 * scale),
            (7, 0.25 * scale),
            (8, 0.03 * scale),
            (9, 2.50 * scale),
        ];

        let mut improved = false;
        for &(param_id, delta) in steps {
            for &dir in &[1.0f32, -1.0f32] {
                let mut cand = best.clone();
                apply_param_step(&mut cand, param_id, dir * delta);
                let f1 = evaluate_profile_f1(engine, cases, &cand, budget_tokens, cfg);
                if f1 > best_f1 + 1e-5 {
                    best_f1 = f1;
                    best = cand;
                    improved = true;
                    break;
                }
            }
        }
        if !improved && pass > 0 {
            break;
        }
    }

    TuneReport {
        initial_f1,
        final_f1: best_f1,
        cases: cases.len(),
        best_profile: best,
    }
}

fn apply_param_step(p: &mut MinidoraTuningProfile, id: usize, step: f32) {
    match id {
        0 => p.lexical_weight = (p.lexical_weight + step).clamp(0.05, 1.50),
        1 => p.traj_cos_weight = (p.traj_cos_weight + step).clamp(0.0, 1.20),
        2 => p.slow_cos_weight = (p.slow_cos_weight + step).clamp(0.0, 1.00),
        3 => p.u4_gate_thresh = (p.u4_gate_thresh + step).clamp(0.10, 0.85),
        4 => p.inter_cohort_temp = (p.inter_cohort_temp + step).clamp(1.0, 20.0),
        5 => p.contrastive_lambda = (p.contrastive_lambda + step).clamp(0.0, 1.20),
        6 => p.anchor_cov_bonus = (p.anchor_cov_bonus + step).clamp(0.0, 3.50),
        7 => p.cohort_prior_bonus = (p.cohort_prior_bonus + step).clamp(0.0, 2.50),
        8 => p.slow_decay_thresh = (p.slow_decay_thresh + step).clamp(0.75, 0.99),
        9 => p.engram_copy_boost = (p.engram_copy_boost + step).clamp(0.0, 22.0),
        _ => {}
    }
}

pub fn grounded_answer_f1(pred: &str, gold: &str) -> f32 {
    let p = pred.trim();
    let g = gold.trim();
    if p.is_empty() && g.is_empty() {
        return 1.0;
    }
    if p.is_empty() || g.is_empty() {
        return 0.0;
    }
    let p_chars: Vec<char> = p.chars().filter(|c| !c.is_whitespace()).collect();
    let g_chars: Vec<char> = g.chars().filter(|c| !c.is_whitespace()).collect();
    if p_chars.is_empty() || g_chars.is_empty() {
        return 0.0;
    }

    let mut used = vec![false; g_chars.len()];
    let mut common = 0usize;
    for &ch in &p_chars {
        for (j, &gch) in g_chars.iter().enumerate() {
            if !used[j] && ch.eq_ignore_ascii_case(&gch) {
                used[j] = true;
                common += 1;
                break;
            }
        }
    }
    if common == 0 {
        return 0.0;
    }
    let prec = (common as f32) / (p_chars.len() as f32);
    let rec = (common as f32) / (g_chars.len() as f32);
    2.0 * prec * rec / (prec + rec)
}

fn abstention_for_query(query: &str) -> &'static str {
    if contains_cjk_or_kana(query) {
        DEFAULT_ABSTENTION_JA
    } else {
        DEFAULT_ABSTENTION_EN
    }
}

fn infer_query_style(query: &str) -> StyleRegister {
    if !contains_cjk_or_kana(query) {
        StyleRegister::English
    } else if query.contains("ですか")
        || query.contains("ますか")
        || query.contains("でしょうか")
        || query.contains("ください")
        || query.contains("でしたか")
        || query.contains("ましたか")
        || query.contains("いいですか")
    {
        StyleRegister::PoliteJa
    } else {
        StyleRegister::PlainJa
    }
}

fn contains_cjk_or_kana(s: &str) -> bool {
    s.chars().any(|c| {
        let u = c as u32;
        (0x3040..=0x30FF).contains(&u) || (0x4E00..=0x9FFF).contains(&u)
    })
}

fn is_pure_tone_directive(s: &str) -> bool {
    (s.contains("口調")
        || s.contains("日本語で話")
        || s.contains("話し方")
        || s.contains("敬語で話"))
        && (s.contains("私") || s.contains("簡潔") || s.contains("丁寧") || s.contains("落ち着い"))
}

fn is_intention_text(s: &str) -> bool {
    let t = s.trim_end_matches('。').trim();
    t.ends_with("つもりだ")
        || t.ends_with("予定だ")
        || t.ends_with("よう気にかける")
        || t.ends_with("ようにする")
        || t.ends_with("つもりです")
}

fn classify_slot_role(s: &str, explicit_past: bool) -> SlotRole {
    if explicit_past {
        return SlotRole::PastFact;
    }
    if is_intention_text(s) {
        return SlotRole::Intention;
    }
    let sl = s.to_ascii_lowercase();
    if ((s.starts_with("旧") || s.starts_with("以前") || s.starts_with("かつて"))
        && (s.contains("だった") || s.contains("でした") || s.contains("していた")))
        || sl.starts_with("previously ")
        || sl.starts_with("formerly ")
    {
        return SlotRole::PastFact;
    }
    SlotRole::CurrentFact
}

fn query_asks_past(q: &str) -> bool {
    let ql = q.to_ascii_lowercase();
    q.contains("旧")
        || q.contains("以前")
        || q.contains("昔")
        || q.contains("かつて")
        || (q.contains("前") && q.contains("どこでし"))
        || q.contains("だった")
        || q.contains("でしたか")
        || q.contains("ましたか") && q.contains("以前")
        || ql.contains("previous")
        || ql.contains("previously")
        || ql.contains("former")
        || ql.contains("used to")
        || ql.contains("originally")
}

fn query_asks_action(q: &str) -> bool {
    let ql = q.to_ascii_lowercase();
    q.contains("どうする")
        || q.contains("どうすれば")
        || q.contains("どうしたら")
        || q.contains("どうしよ")
        || q.contains("何を持って")
        || q.contains("おすすめ")
        || q.contains("提案")
        || q.contains("すべき")
        || q.contains("したらいい")
        || ql.contains("what should")
        || ql.contains("how should")
}

fn split_atomic_clauses(text: &str, max_bytes: usize) -> Vec<String> {
    let mut sents = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut idx = 0usize;

    while idx < chars.len() {
        let ch = chars[idx];
        if ch == '\n' {
            let t = buf.trim();
            if !t.is_empty() {
                sents.push(t.to_string());
            }
            buf.clear();
            idx += 1;
            continue;
        }
        buf.push(ch);
        let is_en_end = ch == '.'
            && (idx + 1 == chars.len() || chars[idx + 1].is_whitespace() || !chars[idx + 1].is_ascii())
            && !(idx > 0 && chars[idx - 1].is_ascii_digit() && idx + 1 < chars.len() && chars[idx + 1].is_ascii_digit());
        if matches!(ch, '。' | '！' | '？') || is_en_end {
            let t = buf.trim();
            if !t.is_empty() {
                sents.push(t.to_string());
            }
            buf.clear();
        }
        idx += 1;
    }
    if !buf.trim().is_empty() {
        sents.push(buf.trim().to_string());
    }

    let limit = max_bytes.max(30);
    let mut refined = Vec::new();
    for s in sents {
        if s.len() <= limit * 2 {
            refined.push(s);
            continue;
        }
        let subject_prefix = s
            .find('は')
            .filter(|&i| i <= 24)
            .map(|i| &s[..i + 'は'.len_utf8()])
            .unwrap_or("");
        let mut cur = String::new();
        for (pi, part) in s.split('、').enumerate() {
            if cur.len() + part.len() > limit && !cur.is_empty() {
                if !cur.ends_with('。') {
                    cur.push('。');
                }
                refined.push(cur);
                cur = if pi > 0 && !subject_prefix.is_empty() && !part.contains('は') {
                    format!("{subject_prefix}{part}")
                } else {
                    part.to_string()
                };
            } else {
                if !cur.is_empty() {
                    cur.push('、');
                }
                cur.push_str(part);
            }
        }
        if !cur.trim().is_empty() {
            refined.push(cur);
        }
    }
    refined
}

fn is_kanji(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn is_katakana(c: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&c)
}

pub fn extract_content_units(text: &str) -> Vec<String> {
    const JA_STOP: &[&str] = &[
        "どこ", "いくら", "いつ", "誰", "だれ", "何", "なに", "なん", "どう", "どの", "なぜ",
        "ある", "いる", "する", "なる", "こと", "もの", "ため", "これ", "それ", "あれ", "私",
        "今日", "昨日", "明日", "動い", "稼働", "設定",
    ];
    const EN_STOP: &[&str] = &[
        "what", "where", "when", "who", "how", "why", "which", "is", "are", "was", "were",
        "the", "a", "an", "in", "on", "at", "to", "for", "of", "do", "does", "did", "can",
        "now", "long", "much", "use", "uses", "used", "using", "run", "runs",
    ];

    let mut units = Vec::new();
    let mut push_u = |u: String| {
        if u.is_empty()
            || JA_STOP.contains(&u.as_str())
            || EN_STOP.contains(&u.as_str())
            || units.contains(&u)
        {
            return;
        }
        units.push(u);
    };

    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphanumeric() {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '-' | '_'))
            {
                i += 1;
            }
            let tok: String = chars[start..i]
                .iter()
                .map(|x| x.to_ascii_lowercase())
                .collect();
            push_u(tok);
        } else if is_kanji(c) {
            let start = i;
            while i < chars.len() && is_kanji(chars[i]) {
                i += 1;
            }
            let run: Vec<char> = chars[start..i].to_vec();
            let full: String = run.iter().collect();
            push_u(full);
            if run.len() >= 3 {
                for w in run.windows(2) {
                    push_u(w.iter().collect());
                }
            } else if run.len() == 1 {
                push_u(run[0].to_string());
            }
        } else if is_katakana(c) {
            let start = i;
            while i < chars.len() && is_katakana(chars[i]) {
                i += 1;
            }
            if i - start >= 2 {
                push_u(chars[start..i].iter().collect());
            }
        } else {
            i += 1;
        }
    }
    units
}

fn lexical_anchor_overlap(q_units: &[String], raw_q: &str, slot_text: &str) -> (f32, bool) {
    let sl_lower = slot_text.to_ascii_lowercase();
    let mut hits = 0usize;
    for u in q_units {
        if slot_text.contains(u.as_str()) || sl_lower.contains(u.as_str()) {
            hits += 1;
        }
    }
    let q_phon = extract_phonetic_tokens(raw_q);
    let s_phon = extract_phonetic_tokens(slot_text);
    let phon_hits = count_cross_script_phonetic_hits(&q_phon, &s_phon);
    let total_hits = (hits + phon_hits).min(q_units.len().max(phon_hits));

    let denom = q_units.len().max(q_phon.len()).max(1);
    let unit_ratio = if q_units.is_empty() && q_phon.is_empty() {
        0.0
    } else {
        (total_hits as f32) / (denom as f32)
    };

    let q_chars: Vec<char> = raw_q
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '？' | '?' | '。' | '、' | '.'))
        .collect();
    let mut bg_hits = 0usize;
    let mut bg_total = 0usize;
    if q_chars.len() >= 2 {
        for w in q_chars.windows(2) {
            let bg: String = w.iter().collect();
            if matches!(
                bg.as_str(),
                "どこ" | "いく" | "くら" | "です" | "ます" | "すか" | "てい" | "いま"
            ) {
                continue;
            }
            bg_total += 1;
            if slot_text.contains(&bg) || sl_lower.contains(&bg.to_ascii_lowercase()) {
                bg_hits += 1;
            }
        }
    }
    let bg_ratio = if bg_total == 0 {
        0.0
    } else {
        (bg_hits as f32) / (bg_total as f32)
    };

    let phon_bonus = if phon_hits > 0 && bg_ratio == 0.0 { 0.22 * (phon_hits.min(2) as f32) } else { 0.0 };
    let score = (0.72 * unit_ratio + 0.28 * bg_ratio + phon_bonus).clamp(0.0, 1.0);
    (score, total_hits > 0)
}

pub fn extract_topic_prefix(query: &str) -> String {
    const Q_WORDS: &[&str] = &[
        "どこ", "いくら", "いくつ", "いつ", "誰", "だれ", "何", "なに", "なん", "どう", "どの",
        "なぜ", "どうして", "どちら",
    ];
    let mut earliest_q = query.len();
    for &qw in Q_WORDS {
        if let Some(pos) = query.find(qw) {
            if pos < earliest_q {
                earliest_q = pos;
            }
        }
    }
    if earliest_q == 0 || earliest_q == query.len() {
        return String::new();
    }
    let head = &query[..earliest_q];
    for p in ["は", "が"] {
        if let Some(p_pos) = head.rfind(p) {
            let candidate = head[..p_pos + p.len()].trim();
            if candidate.chars().count() >= 2 && candidate.chars().count() <= 22 {
                return candidate.to_string();
            }
        }
    }
    String::new()
}

fn extract_must_anchors(slot: &str, query: &str) -> Vec<String> {
    let mut anchors: Vec<String> = extract_content_units(slot)
        .into_iter()
        .filter(|u| {
            !query.contains(u.as_str()) && !query.to_ascii_lowercase().contains(u.as_str())
        })
        .collect();

    for neg in [
        "無料ではない",
        "許可されていない",
        "ではない",
        "ありません",
        "ない",
        "不可",
        "禁止",
        "not",
        "never",
    ] {
        if slot.contains(neg) && !query.contains(neg) {
            anchors.push(neg.to_string());
            break;
        }
    }
    anchors
}

fn anchor_matches_candidate(anchor: &str, candidate: &str, cand_low: &str) -> bool {
    if candidate.contains(anchor) || cand_low.contains(anchor) {
        return true;
    }
    if let Some(stem) = anchor.strip_suffix("ではない") {
        let pol = format!("{stem}ではありません");
        if candidate.contains(&pol) {
            return true;
        }
    }
    if let Some(stem) = anchor.strip_suffix("ていない") {
        let pol = format!("{stem}ていません");
        if candidate.contains(&pol) {
            return true;
        }
    }
    if anchor == "ない" && (candidate.contains("ません") || candidate.contains("ありません")) {
        return true;
    }
    false
}

fn anchor_coverage_ratio(anchors: &[String], candidate: &str) -> f32 {
    if anchors.is_empty() {
        return 1.0;
    }
    let cand_low = candidate.to_ascii_lowercase();
    let hit = anchors
        .iter()
        .filter(|a| anchor_matches_candidate(a.as_str(), candidate, &cand_low))
        .count();
    (hit as f32) / (anchors.len() as f32)
}

fn extract_intention_action(text: &str) -> Option<String> {
    let mut owned = text.trim().trim_end_matches('。').trim().to_string();
    for suffix in [
        "よう気にかけるつもりだ",
        "ように気にかけるつもりだ",
        "よう伝えるつもりだ",
        "よう提案するつもりだ",
        "を提案するつもりだ",
        "ようにするつもりだ",
        "つもりだ",
        "予定だ",
        "ようにする",
    ] {
        if let Some(stripped) = owned.strip_suffix(suffix) {
            let base = stripped.trim();
            owned = if suffix == "を提案するつもりだ" {
                format!("{base}を提案する")
            } else {
                base.to_string()
            };
            break;
        }
    }
    let mut s = owned.as_str();
    for trigger in ["話題が出たら", "聞かれたら", "相談されたら"] {
        if let Some(idx) = s.find(trigger) {
            s = s[idx + trigger.len()..].trim_start_matches('、').trim();
        }
    }
    if s.chars().count() >= 3 {
        Some(s.to_string())
    } else {
        None
    }
}

fn format_action_advice(action: &str, polite: bool) -> String {
    if polite {
        if action.ends_with('る')
            || action.ends_with('く')
            || action.ends_with('ぐ')
            || action.ends_with('す')
            || action.ends_with('つ')
            || action.ends_with('う')
            || action.ends_with('ぶ')
            || action.ends_with('む')
        {
            format!("{action}とよいです。")
        } else {
            format!("{action}のがおすすめです。")
        }
    } else {
        format!("{action}とよい。")
    }
}

fn strip_terminal_period(s: &str) -> &str {
    s.trim().trim_end_matches('。')
}

fn to_polite_japanese(s: &str) -> String {
    let core = s.trim().trim_end_matches('。');
    if let Some(stem) = core.strip_suffix("ていた") {
        format!("{stem}ていました。")
    } else if let Some(stem) = core.strip_suffix("ていない") {
        format!("{stem}ていません。")
    } else if let Some(stem) = core.strip_suffix("ている") {
        format!("{stem}ています。")
    } else if let Some(stem) = core.strip_suffix("でいる") {
        format!("{stem}でいます。")
    } else if let Some(stem) = core.strip_suffix("である") {
        format!("{stem}です。")
    } else if let Some(stem) = core.strip_suffix("ではない") {
        format!("{stem}ではありません。")
    } else if let Some(stem) = core.strip_suffix("だった") {
        format!("{stem}でした。")
    } else if let Some(stem) = core.strip_suffix("ある") {
        format!("{stem}あります。")
    } else {
        s.to_string()
    }
}

fn is_polite_japanese(s: &str) -> bool {
    let core = s.trim().trim_end_matches('。');
    core.ends_with("です")
        || core.ends_with("ます")
        || core.ends_with("でした")
        || core.ends_with("ました")
        || core.ends_with("ません")
}

fn duplicate_phrase_penalty(s: &str) -> f32 {
    let chars: Vec<char> = s.chars().collect();
    for len in 3..=10 {
        if chars.len() >= len * 2 && chars[..len] == chars[len..len * 2] {
            return 1.5;
        }
    }
    0.0
}

fn has_conflicting_digits_or_negation(a: &str, b: &str) -> bool {
    let da: Vec<char> = a.chars().filter(|c| c.is_ascii_digit()).collect();
    let db: Vec<char> = b.chars().filter(|c| c.is_ascii_digit()).collect();
    if !da.is_empty() && !db.is_empty() && da != db {
        return true;
    }
    let na = a.contains("ない") || a.contains("不可") || a.contains("not");
    let nb = b.contains("ない") || b.contains("不可") || b.contains("not");
    na != nb
}

#[inline]
fn dot_256(a: &[f32; E], b: &[f32; E]) -> f32 {
    let mut acc = 0.0f32;
    for d in 0..E {
        acc += a[d] * b[d];
    }
    acc
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

#[inline]
fn l2_distance_256(a: &[f32; E], b: &[f32; E]) -> f32 {
    let mut sq = 0.0f32;
    for d in 0..E {
        let diff = a[d] - b[d];
        sq += diff * diff;
    }
    sq.sqrt()
}

// ---------------------------------------------------------------------------
// Shared deterministic text primitives (L2 `.bshard` builder + L1 four-layer packer)
// ---------------------------------------------------------------------------
//
// `neveremem` keeps its retrieval primitives private (upstream `v0.8.0` boundary);
// the L2 shard builder (`dataset_server`) and the L1 four-layer packer (`l1_cache`)
// need the identical deterministic tokenizer, sentence splitter, BM25 scorer, and
// digit/negation-safe dedup signature. They are defined exactly once, here, next to
// `extract_content_units`, and both modules import them instead of carrying copies.

#[inline]
fn is_hiragana(c: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&c)
}

#[inline]
fn is_jp_stop_bigram(bi: &str) -> bool {
    matches!(bi, "こと" | "もの" | "ため" | "これ" | "それ" | "よう")
}

/// Snake/camel/Pascal boundary split used by [`tokenize_search`].
pub fn split_camel_case(s: &str) -> Vec<&str> {
    let bytes = s.as_bytes();
    if bytes.len() <= 1 {
        return vec![s];
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let curr = bytes[i];
        let next = bytes.get(i + 1).copied();
        let is_boundary = ((prev.is_ascii_lowercase() || prev.is_ascii_digit())
            && curr.is_ascii_uppercase())
            || (prev.is_ascii_uppercase()
                && curr.is_ascii_uppercase()
                && next.is_some_and(|n| n.is_ascii_lowercase()));
        if is_boundary {
            parts.push(&s[start..i]);
            start = i;
        }
    }
    parts.push(&s[start..]);
    parts
}

/// Deterministic suffix stripping for English search terms.
pub fn stem_en_lite(w: &str) -> String {
    if w.len() <= 3 {
        return w.to_string();
    }
    if w.len() > 4 && (w.ends_with("ies") || w.ends_with("ied")) {
        return format!("{}y", &w[..w.len() - 3]);
    }
    for suf in [
        "ingly", "ation", "ment", "ness", "ings", "ing", "ed", "es", "ly", "er", "s",
    ] {
        if w.len() > suf.len() + 2 && w.ends_with(suf) {
            return w[..w.len() - suf.len()].to_string();
        }
    }
    w.to_string()
}

/// Deterministic ASCII + Japanese script tokenizer shared by the shard builder and the
/// four-layer packer: ASCII runs are camel-split and lightly stemmed, CJK runs contribute
/// script-homogeneous bigrams plus single kanji (the same rule `neveremem` retrieval uses).
pub fn tokenize_search(text: &str) -> Vec<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Script {
        Kanji,
        Katakana,
        Hiragana,
    }

    let mut out: Vec<String> = Vec::new();
    let mut ascii_buf = String::new();
    let mut cjk_buf: Vec<char> = Vec::new();
    let mut cjk_script: Option<Script> = None;

    fn flush_ascii(buf: &mut String, out: &mut Vec<String>) {
        if buf.is_empty() {
            return;
        }
        let parts: Vec<&str> = split_camel_case(buf).to_vec();
        if parts.len() > 1 {
            for p in &parts {
                out.push(stem_en_lite(&p.to_ascii_lowercase()));
            }
            out.push(stem_en_lite(&buf.to_ascii_lowercase()));
        } else {
            out.push(stem_en_lite(&buf.to_ascii_lowercase()));
        }
        buf.clear();
    }
    fn flush_cjk(buf: &mut Vec<char>, script: &mut Option<Script>, out: &mut Vec<String>) {
        if buf.len() == 1 {
            out.push(buf[0].to_string());
        } else if buf.len() >= 2 {
            for w in buf.windows(2) {
                let bi: String = w.iter().collect();
                if !is_jp_stop_bigram(&bi) {
                    out.push(bi);
                }
            }
            for &ch in buf.iter() {
                if is_kanji(ch) {
                    out.push(ch.to_string());
                }
            }
        }
        buf.clear();
        *script = None;
    }

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            flush_cjk(&mut cjk_buf, &mut cjk_script, &mut out);
            ascii_buf.push(ch);
            continue;
        }
        let next_script = if is_kanji(ch) {
            Some(Script::Kanji)
        } else if is_katakana(ch) {
            Some(Script::Katakana)
        } else if is_hiragana(ch) {
            Some(Script::Hiragana)
        } else {
            None
        };
        match next_script {
            Some(sc) => {
                flush_ascii(&mut ascii_buf, &mut out);
                if cjk_script.is_some() && cjk_script != Some(sc) {
                    flush_cjk(&mut cjk_buf, &mut cjk_script, &mut out);
                }
                cjk_script = Some(sc);
                cjk_buf.push(ch);
            }
            None => {
                flush_ascii(&mut ascii_buf, &mut out);
                flush_cjk(&mut cjk_buf, &mut cjk_script, &mut out);
            }
        }
    }
    flush_ascii(&mut ascii_buf, &mut out);
    flush_cjk(&mut cjk_buf, &mut cjk_script, &mut out);
    out
}

/// Clauses of a memory body, split on line breaks and terminal punctuation.
pub fn split_clean_sentences(body: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in body.chars() {
        if ch == '\n' {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
            continue;
        }
        cur.push(ch);
        if matches!(ch, '。' | '！' | '？' | '!' | '?') {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Fraction of query terms present in one clause (`1.0` when the query has no terms).
pub fn sentence_overlap_score(sent: &str, q_terms: &[String]) -> f64 {
    if q_terms.is_empty() {
        return 1.0;
    }
    let s_terms: std::collections::HashSet<String> = tokenize_search(sent).into_iter().collect();
    let hits = q_terms.iter().filter(|qt| s_terms.contains(*qt)).count();
    hits as f64 / (q_terms.len() as f64)
}

/// Digit- and negation-safe near-duplicate signature (stems + digit runs + negation marks).
#[derive(Clone, Debug)]
pub struct DedupSignature {
    pub stems: std::collections::BTreeSet<String>,
    pub digits: std::collections::BTreeSet<String>,
    pub negations: std::collections::BTreeSet<String>,
}

impl DedupSignature {
    pub fn from_text(s: &str) -> Self {
        let mut stems: std::collections::BTreeSet<String> =
            tokenize_search(s).into_iter().collect();
        if stems.is_empty() {
            stems.insert(s.trim().to_ascii_lowercase());
        }
        let mut digits = std::collections::BTreeSet::new();
        let mut cur_num = String::new();
        for ch in s.chars() {
            if ch.is_ascii_digit() {
                cur_num.push(ch);
            } else if !cur_num.is_empty() {
                digits.insert(std::mem::take(&mut cur_num));
            }
        }
        if !cur_num.is_empty() {
            digits.insert(cur_num);
        }
        let lower = s.to_ascii_lowercase();
        let mut negations = std::collections::BTreeSet::new();
        for pat in [" not ", " never ", " no ", "ない", "ません", "ず", "未", "非", "不"] {
            if lower.contains(pat) || s.contains(pat) {
                negations.insert(pat.trim().to_string());
            }
        }
        Self {
            stems,
            digits,
            negations,
        }
    }
}

/// Whether `cand` paraphrases something already in `pool` (numeric/negation contrasts never collapse).
pub fn is_near_duplicate(cand: &DedupSignature, pool: &[DedupSignature]) -> bool {
    for prev in pool {
        if !cand.digits.is_empty() && !prev.digits.is_empty() && cand.digits != prev.digits {
            continue;
        }
        if cand.negations != prev.negations {
            continue;
        }
        let inter = cand.stems.intersection(&prev.stems).count();
        let denom = cand.stems.len().min(prev.stems.len()).max(1);
        if (inter as f64) / (denom as f64) >= 0.88 {
            return true;
        }
    }
    false
}

/// BM25 (`k1 = 1.2`, `b = 0.75`) over memory entries with one-hop `related` propagation.
pub fn score_entries_bm25(
    entries: &[&crate::neveremem::MemoryEntry],
    query: &str,
) -> std::collections::HashMap<String, f64> {
    let mut scores = std::collections::HashMap::new();
    let q_terms = tokenize_search(query);
    if entries.is_empty() || q_terms.is_empty() {
        return scores;
    }
    let n_docs = entries.len() as f64;
    let mut doc_tfs: Vec<std::collections::HashMap<String, usize>> =
        Vec::with_capacity(entries.len());
    let mut doc_lens: Vec<usize> = Vec::with_capacity(entries.len());
    let mut df: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

    for e in entries {
        let mut combined = e.body.clone();
        for kw in &e.keywords {
            combined.push(' ');
            combined.push_str(kw);
        }
        if !e.event_date.is_empty() {
            combined.push(' ');
            combined.push_str(&e.event_date);
        }
        let toks = tokenize_search(&combined);
        doc_lens.push(toks.len().max(1));
        let mut tf: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for t in toks {
            *tf.entry(t.clone()).or_insert(0) += 1;
            if seen.insert(t.clone()) {
                *df.entry(t).or_insert(0) += 1;
            }
        }
        doc_tfs.push(tf);
    }

    let avgdl = (doc_lens.iter().sum::<usize>() as f64 / n_docs).max(1.0);
    let k1 = 1.2f64;
    let b = 0.75f64;
    let mut base_scores = vec![0.0f64; entries.len()];
    for (idx, tf_map) in doc_tfs.iter().enumerate() {
        let dl = doc_lens[idx] as f64;
        let mut s = 0.0f64;
        for qt in &q_terms {
            if let Some(&f) = tf_map.get(qt) {
                let doc_freq = df.get(qt).copied().unwrap_or(1) as f64;
                let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
                let num = (f as f64) * (k1 + 1.0);
                let den = (f as f64) + k1 * (1.0 - b + b * dl / avgdl);
                s += idf * (num / den);
            }
        }
        base_scores[idx] = s;
    }

    let id_to_idx: std::collections::HashMap<&str, usize> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();
    let mut final_scores = base_scores.clone();
    for (idx, e) in entries.iter().enumerate() {
        if base_scores[idx] > 0.0 {
            for rel_id in &e.related {
                if let Some(&target_i) = id_to_idx.get(rel_id.as_str()) {
                    final_scores[target_i] += 0.25 * base_scores[idx];
                }
            }
        }
    }
    for (idx, e) in entries.iter().enumerate() {
        if final_scores[idx] > 0.0 {
            scores.insert(e.id.clone(), final_scores[idx]);
        }
    }
    scores
}
