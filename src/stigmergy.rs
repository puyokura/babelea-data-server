//! Persistent Heterogeneous Specialist Swarm (`.bswarm`) & Multi-Wave Stigmergic Activation
//! (`src/stigmergy.rs`, `v0.7.0`).
//!
//! Instead of collapsing all memories/modules into a single `32x32` GLA matrix (which suffers
//! rank-32 key crosstalk) or re-initializing homogeneous noise clones every turn, each Swarm
//! agent $a \in \{0 \dots N-1\}$ maintains a **persistent, domain-differentiated fast-weight
//! state $S^{(a)}$** (`4 KiB` `PNRLM4` + `152 KiB` `GLA+Conv1d`, serialized on disk in compact
//! IEEE-754 FP16 inside `.bswarm` pods):
//! 1. **Autonomous GLA Readout-Energy Self-Routing**: Probes $\|q_t^\top S^{(a)}\|_2$ across
//!    all persistent specialists in parallel without mutating $S^{(a)}$.
//! 2. **Multi-Wave Stigmergic Blackboard Relay (`Wave 1 -> Wave 2 -> Wave 3+`)**: Symbols,
//!    callees, and RHS bridge entities recalled by Wave-1 specialists are posted to a shared
//!    blackboard to wake dormant downstream specialists across files/modules.
//! 3. **Selective Coalition Fast-Weight Superposition**: Synthesizes cross-specialist call chains
//!    and grounded answers from the activated multi-wave specialist coalition.

use crate::exoskeleton::{extract_content_units, MinidoraExoskeleton, MinidoraTuningProfile};
use crate::neveremem::{
    estimate_o200k_tokens, ingest_raw_text_to_repo, load_memory_repo, Depth, EntryType,
    IngestOptions, InjectionPack, MemoryEntry,
};
use crate::pnrlm4::{
    pack_aligned_rgb3, AgentState, GlaAgentState, GlaLayerState, Pnrlm4Model, AF_CONV_HIST, E, HD,
    NH, NL,
};
use crate::reasoning::{count_cross_script_phonetic_hits, extract_phonetic_tokens};
use crate::safetensors::{f16_slice_to_f32, f32_slice_to_f16};
use crate::swarm::{SwarmConfig, SwarmEngine};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

const BSWARM_MAGIC: &[u8; 8] = b"BSWRM01\0";

#[derive(Clone, Debug)]
pub struct SpecialistSlot {
    pub id: String,
    pub text: String,
    pub is_settled: bool,
    pub is_intention: bool,
    pub defined_symbols: Vec<String>,
    pub outgoing_refs: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SpecialistAgent {
    pub agent_id: usize,
    pub domain: String,
    pub state: AgentState,
    pub slots: Vec<SpecialistSlot>,
}

#[derive(Clone, Debug)]
pub struct PersistentSwarmPod {
    pub arch_name: String,
    pub core_fused: String,
    pub specialists: Vec<SpecialistAgent>,
}

#[derive(Clone, Debug)]
pub struct WaveActivation {
    pub agent_id: usize,
    pub domain: String,
    pub wave: usize,
    pub gla_energy: f32,
    pub total_score: f32,
}

#[derive(Clone, Debug)]
pub struct StigmergicOutput {
    pub answer: String,
    pub gated: bool,
    pub waves_fired: usize,
    pub activated_agents: Vec<WaveActivation>,
    pub blackboard_symbols: Vec<String>,
    pub used_tokens: usize,
}

impl PersistentSwarmPod {
    /// Partitions a Neveremem / `ingest --code` repository across up to `target_specialists`
    /// persistent specialist agents and pre-encodes each specialist's private fast-weight state
    /// $S^{(a)}$ in parallel (`std::thread::scope`).
    ///
    /// Setting `target_specialists = 1` produces a single monolithic state (`N = 1` baseline) for
    /// direct controlled ablation against heterogeneous specialist pods (`N = 4..32`).
    pub fn build_from_repo(
        model: &Pnrlm4Model,
        repo_dir: &Path,
        target_specialists: usize,
    ) -> Result<Self, String> {
        let entries = load_memory_repo(repo_dir)?;
        Self::build_from_entries(model, &entries, target_specialists)
    }

    pub fn build_from_entries(
        model: &Pnrlm4Model,
        entries: &[MemoryEntry],
        target_specialists: usize,
    ) -> Result<Self, String> {
        let cap_n = target_specialists.max(1);
        let active: Vec<&MemoryEntry> = entries
            .iter()
            .filter(|e| e.status == "active")
            .collect();

        let mut core_parts = Vec::new();
        let mut buckets: BTreeMap<String, Vec<&MemoryEntry>> = BTreeMap::new();

        for e in active {
            if e.depth == Depth::Core {
                core_parts.push(e.body.trim().to_string());
                continue;
            }
            let domain_key = if cap_n == 1 {
                "monolithic:all".to_string()
            } else if e.etype == EntryType::Intention {
                "role:intention".to_string()
            } else if e.depth == Depth::Settled {
                "temporal:settled".to_string()
            } else if e.subject.starts_with("code:") {
                e.subject.clone()
            } else {
                format!("domain:{}", e.subject)
            };
            buckets.entry(domain_key).or_default().push(e);
        }
        let core_fused = core_parts.join("");

        let mut raw_groups: Vec<(String, Vec<&MemoryEntry>)> = buckets.into_iter().collect();
        raw_groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

        while raw_groups.len() < cap_n {
            if let Some((idx, _)) = raw_groups
                .iter()
                .enumerate()
                .find(|(_, (_, items))| items.len() >= 4)
            {
                let (dom, mut items) = raw_groups.remove(idx);
                let mid = items.len() / 2;
                let right = items.split_off(mid);
                raw_groups.push((format!("{dom}#a"), items));
                raw_groups.push((format!("{dom}#b"), right));
                raw_groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
            } else {
                break;
            }
        }

        while raw_groups.len() > cap_n {
            let (dom_small, mut items_small) = raw_groups.pop().unwrap();
            let last = raw_groups.last_mut().unwrap();
            if !last.0.contains('+') {
                last.0 = format!("{}+{}", last.0, dom_small);
            }
            last.1.append(&mut items_small);
            raw_groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        }

        let id_to_def_syms: BTreeMap<String, Vec<String>> = entries
            .iter()
            .map(|e| (e.id.clone(), extract_defined_symbols(&e.body, &e.keywords)))
            .collect();

        let mut specialists: Vec<SpecialistAgent> = raw_groups
            .into_iter()
            .enumerate()
            .map(|(agent_id, (domain, group_entries))| {
                let mut slots = Vec::with_capacity(group_entries.len());
                for ge in group_entries {
                    let defined_symbols = id_to_def_syms
                        .get(&ge.id)
                        .cloned()
                        .unwrap_or_default();
                    let mut outgoing_refs = extract_outgoing_references(&ge.body);
                    for rel_id in &ge.related {
                        if let Some(target_syms) = id_to_def_syms.get(rel_id) {
                            if let Some(primary) = target_syms.first() {
                                let short = primary.rsplit("::").next().unwrap_or(primary.as_str());
                                if !outgoing_refs.iter().any(|r| r == primary || r == short) {
                                    outgoing_refs.push(primary.clone());
                                }
                            }
                        }
                    }
                    slots.push(SpecialistSlot {
                        id: ge.id.clone(),
                        text: ge.body.clone(),
                        is_settled: ge.depth == Depth::Settled,
                        is_intention: ge.etype == EntryType::Intention,
                        defined_symbols,
                        outgoing_refs,
                    });
                }
                SpecialistAgent {
                    agent_id,
                    domain,
                    state: AgentState::new(),
                    slots,
                }
            })
            .collect();

        // Parallel fast-weight burn-in: each specialist encodes ONLY its own domain corpus
        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(specialists.len().max(1))
            .min(32);

        if specialists.len() <= 1 || hw_threads <= 1 {
            for sp in &mut specialists {
                burn_in_specialist_state(model, sp);
            }
        } else {
            let chunk_sz = (specialists.len() + hw_threads - 1) / hw_threads;
            std::thread::scope(|s| {
                for chunk in specialists.chunks_mut(chunk_sz) {
                    s.spawn(move || {
                        for sp in chunk {
                            burn_in_specialist_state(model, sp);
                        }
                    });
                }
            });
        }

        Ok(Self {
            arch_name: model.arch_name().to_string(),
            core_fused,
            specialists,
        })
    }

    /// Probes every persistent specialist's fast-weight associative readout energy on `query`
    /// without mutating any specialist state.
    pub fn probe_specialist_energies(
        &self,
        model: &Pnrlm4Model,
        query: &str,
    ) -> Vec<(usize, String, f32)> {
        let q_px = pack_aligned_rgb3(query);
        let null_traj = model.compute_null_probe_trajectory(&q_px);
        let mut energies = vec![0.0f32; self.specialists.len()];

        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(self.specialists.len().max(1))
            .min(32);

        if self.specialists.len() <= 1 || hw_threads <= 1 {
            for (i, sp) in self.specialists.iter().enumerate() {
                energies[i] = model
                    .probe_gla_associative_energy_with_null(&q_px, &null_traj, &sp.state)
                    .0;
            }
        } else {
            let chunk_sz = (self.specialists.len() + hw_threads - 1) / hw_threads;
            std::thread::scope(|s| {
                for (sp_chunk, en_chunk) in self
                    .specialists
                    .chunks(chunk_sz)
                    .zip(energies.chunks_mut(chunk_sz))
                {
                    let q_ref = &q_px;
                    let n_ref = &null_traj;
                    s.spawn(move || {
                        for (sp, dst_e) in sp_chunk.iter().zip(en_chunk.iter_mut()) {
                            *dst_e = model
                                .probe_gla_associative_energy_with_null(q_ref, n_ref, &sp.state)
                                .0;
                        }
                    });
                }
            });
        }

        self.specialists
            .iter()
            .zip(energies)
            .map(|(sp, e)| (sp.agent_id, sp.domain.clone(), e))
            .collect()
    }

    /// Appends a new multi-turn user/memory statement incrementally into the pod, updating
    /// **only** the resonant domain specialist's persistent `AgentState` (`O(1)` fast-weight update,
    /// zero homogenization across the remaining $N - 1$ specialists).
    pub fn absorb_incremental_text(
        &mut self,
        model: &Pnrlm4Model,
        repo_dir: &Path,
        raw_text: &str,
        today_iso: &str,
    ) -> Result<usize, String> {
        let opts = IngestOptions {
            today_iso: today_iso.to_string(),
            ..Default::default()
        };
        let rep = ingest_raw_text_to_repo(repo_dir, raw_text, &opts)?;
        if rep.created_ids.is_empty() && rep.superseded_ids.is_empty() {
            return Ok(0);
        }
        let all_entries = load_memory_repo(repo_dir)?;

        for sup_id in &rep.superseded_ids {
            for sp in &mut self.specialists {
                for sl in &mut sp.slots {
                    if &sl.id == sup_id {
                        sl.is_settled = true;
                    }
                }
            }
        }

        let mut updated_agents = 0usize;
        for new_id in &rep.created_ids {
            let Some(e) = all_entries.iter().find(|x| &x.id == new_id) else {
                continue;
            };
            if e.depth == Depth::Core {
                if !self.core_fused.contains(e.body.trim()) {
                    self.core_fused.push_str(e.body.trim());
                }
                continue;
            }
            let target_dom = if e.etype == EntryType::Intention {
                "role:intention".to_string()
            } else {
                format!("domain:{}", e.subject)
            };

            let sp_idx = self
                .specialists
                .iter()
                .position(|sp| sp.domain.contains(&target_dom))
                .or_else(|| {
                    self.specialists
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, sp)| sp.slots.len())
                        .map(|(i, _)| i)
                });

            let slot = SpecialistSlot {
                id: e.id.clone(),
                text: e.body.clone(),
                is_settled: e.depth == Depth::Settled,
                is_intention: e.etype == EntryType::Intention,
                defined_symbols: extract_defined_symbols(&e.body, &e.keywords),
                outgoing_refs: extract_outgoing_references(&e.body),
            };

            if let Some(idx) = sp_idx {
                let px = pack_aligned_rgb3(&format!("\n{}", slot.text));
                model.encode_pixels_unscaled(&px, &mut self.specialists[idx].state, 0.0, 1, idx);
                model.accumulate_virtual_gla_trace(&px, &mut self.specialists[idx].state);
                self.specialists[idx].slots.push(slot);
                updated_agents += 1;
            } else {
                let next_id = self.specialists.len();
                let mut sp = SpecialistAgent {
                    agent_id: next_id,
                    domain: target_dom,
                    state: AgentState::new(),
                    slots: vec![slot],
                };
                burn_in_specialist_state(model, &mut sp);
                self.specialists.push(sp);
                updated_agents += 1;
            }
        }
        Ok(updated_agents)
    }

    /// Executes Multi-Wave Stigmergic Query (`Wave 1 -> Wave 2 -> Wave 3+`):
    /// 1. Probes every specialist's persistent `AgentState` (`probe_specialist_energies`) in parallel.
    /// 2. Wakes Wave-1 specialist(s) & posts their recalled outgoing callees/types/RHS entities to the Blackboard.
    /// 3. Relays Blackboard symbols across up to `max_waves` (`1..=5`) to wake dormant downstream specialists.
    /// 4. Synthesizes grounded answer or exact cross-specialist call path from the activated coalition.
    pub fn query_stigmergic(
        &self,
        engine: &SwarmEngine<'_>,
        profile: &MinidoraTuningProfile,
        query: &str,
        max_waves: usize,
        budget_tokens: usize,
        cfg: &SwarmConfig,
    ) -> StigmergicOutput {
        if self.specialists.is_empty() {
            return StigmergicOutput {
                answer: "根拠情報が不足しているため判定できません。".to_string(),
                gated: true,
                waves_fired: 0,
                activated_agents: Vec::new(),
                blackboard_symbols: Vec::new(),
                used_tokens: 0,
            };
        }

        if violates_code_symbol_u4(query, &self.specialists) {
            return StigmergicOutput {
                answer: if query.is_ascii() {
                    "Insufficient grounded evidence to answer.".to_string()
                } else {
                    "根拠情報が不足しているため判定できません。".to_string()
                },
                gated: true,
                waves_fired: 0,
                activated_agents: Vec::new(),
                blackboard_symbols: Vec::new(),
                used_tokens: 0,
            };
        }

        let probed = self.probe_specialist_energies(engine.model, query);
        let gla_energies: Vec<f32> = probed.iter().map(|x| x.2).collect();
        let max_e = gla_energies.iter().copied().fold(1e-6f32, f32::max);

        let q_idents = extract_code_identifiers_from_query(query);
        let total_waves = max_waves.clamp(1, 8);

        // Mode A: Directed 2-Endpoint Call-Path Relay (`from src_sym to dst_sym`)
        if query_asks_call_chain(query) && q_idents.len() >= 2 {
            let src_sym = &q_idents[0];
            let dst_sym = q_idents.last().unwrap();
            if src_sym != dst_sym {
                if let Some(out) = self.trace_directed_call_chain(
                    src_sym,
                    dst_sym,
                    total_waves,
                    &gla_energies,
                    max_e,
                ) {
                    return out;
                }
            }
        }

        let q_units = extract_content_units(query);
        let q_phon = extract_phonetic_tokens(query);
        let is_code_q = !q_idents.is_empty();

        // Wave 1: Score all specialists & their slots against `Q_0`
        let mut activated_agents: Vec<WaveActivation> = Vec::new();
        let mut selected_slots: Vec<(usize, usize, f32, usize)> = Vec::new();
        let mut seen_slot_ids: BTreeSet<String> = BTreeSet::new();

        for (sp_idx, sp) in self.specialists.iter().enumerate() {
            let norm_gla = (gla_energies[sp_idx] / max_e).clamp(0.0, 1.0);
            for (sl_idx, sl) in sp.slots.iter().enumerate() {
                let lex = score_slot_against_query(sl, query, &q_units, &q_idents, &q_phon);
                if lex > 0.0 {
                    let total = 0.85 * lex + 0.15 * norm_gla;
                    selected_slots.push((sp_idx, sl_idx, total, 1));
                }
            }
        }

        selected_slots.sort_by(|a, b| b.2.total_cmp(&a.2));

        let mut wave1_kept = Vec::new();
        let top_w1 = selected_slots.first().map(|x| x.2).unwrap_or(0.0);
        let w1_cap = if is_code_q { 2 } else { 4 };
        let w1_ratio = if is_code_q { 0.72 } else { 0.55 };

        for &(sp_i, sl_i, sc, wv) in selected_slots.iter().take(w1_cap) {
            if sc >= top_w1 * w1_ratio {
                let sl = &self.specialists[sp_i].slots[sl_i];
                seen_slot_ids.insert(sl.id.clone());
                wave1_kept.push((sp_i, sl_i, sc, wv));
                if !activated_agents.iter().any(|a| a.agent_id == sp_i) {
                    activated_agents.push(WaveActivation {
                        agent_id: sp_i,
                        domain: self.specialists[sp_i].domain.clone(),
                        wave: 1,
                        gla_energy: gla_energies[sp_i],
                        total_score: sc,
                    });
                }
            }
        }

        // For code queries, only expand Wave 2+ if the query asks about callees, dependencies,
        // callers, cross-module execution, or multi-step behavior (keeps single-symbol struct/sig lookups crisp!).
        let allow_code_wave_relay = !is_code_q || query_wants_cross_symbol_context(query);

        let mut blackboard: Vec<String> = Vec::new();
        let mut frontier_slots = wave1_kept.clone();
        let mut all_wave_slots = wave1_kept;
        let mut waves_fired = if all_wave_slots.is_empty() { 0 } else { 1 };

        if allow_code_wave_relay {
            let relay_cap = if is_code_q && query_asks_callee_locations(query) { total_waves.min(2) } else { total_waves };
            for wave in 2..=relay_cap {
                if frontier_slots.is_empty() {
                    break;
                }
                let mut new_symbols = Vec::new();
                for &(sp_i, sl_i, _, _) in &frontier_slots {
                    let sl = &self.specialists[sp_i].slots[sl_i];
                    for out_sym in &sl.outgoing_refs {
                        if !blackboard.contains(out_sym) && !query.contains(out_sym.as_str()) {
                            blackboard.push(out_sym.clone());
                            new_symbols.push(out_sym.clone());
                        }
                    }
                }
                if new_symbols.is_empty() {
                    break;
                }

                let mut next_frontier = Vec::new();
                for (sp_i, sp) in self.specialists.iter().enumerate() {
                    let norm_gla = (gla_energies[sp_i] / max_e).clamp(0.0, 1.0);
                    for (sl_i, sl) in sp.slots.iter().enumerate() {
                        if seen_slot_ids.contains(&sl.id) {
                            continue;
                        }
                        let def_hit = new_symbols
                            .iter()
                            .any(|ns| slot_defines_ident(sl, ns));
                        if def_hit {
                            seen_slot_ids.insert(sl.id.clone());
                            let sc = top_w1 * (0.92f32.powi((wave - 1) as i32)) + 0.10 * norm_gla;
                            next_frontier.push((sp_i, sl_i, sc, wave));
                            if !activated_agents.iter().any(|a| a.agent_id == sp_i) {
                                activated_agents.push(WaveActivation {
                                    agent_id: sp_i,
                                    domain: sp.domain.clone(),
                                    wave,
                                    gla_energy: gla_energies[sp_i],
                                    total_score: sc,
                                });
                            }
                        }
                    }
                }

                if next_frontier.is_empty() {
                    break;
                }
                waves_fired = wave;
                let w1_dom = frontier_slots.first().map(|x| self.specialists[x.0].domain.as_str()).unwrap_or("");
                next_frontier.sort_by(|a, b| {
                    let a_cross = self.specialists[a.0].domain != w1_dom;
                    let b_cross = self.specialists[b.0].domain != w1_dom;
                    let a_fn = self.specialists[a.0].slots[a.1].text.contains(" fn ");
                    let b_fn = self.specialists[b.0].slots[b.1].text.contains(" fn ");
                    (b_cross && b_fn)
                        .cmp(&(a_cross && a_fn))
                        .then_with(|| b_fn.cmp(&a_fn))
                        .then_with(|| b_cross.cmp(&a_cross))
                        .then_with(|| b.2.total_cmp(&a.2))
                });
                next_frontier.truncate(6);
                all_wave_slots.extend_from_slice(&next_frontier);
                frontier_slots = next_frontier;
            }
        }

        // Direct synthesis when asking which modules/files a function's callees live in (requires Wave 2!)
        if is_code_q && query_asks_callee_locations(query) && !all_wave_slots.is_empty() {
            let &(w1_sp, w1_sl, _, _) = &all_wave_slots[0];
            let root_slot = &self.specialists[w1_sp].slots[w1_sl];
            let mut parts = vec![root_slot.text.clone()];
            for &(sp_i, sl_i, _, wv) in all_wave_slots.iter().skip(1) {
                if wv >= 2 {
                    let sl = &self.specialists[sp_i].slots[sl_i];
                    let sym = sl
                        .defined_symbols
                        .first()
                        .cloned()
                        .unwrap_or_else(|| sl.id.clone());
                    let file_tag = sl
                        .text
                        .strip_prefix('[')
                        .and_then(|s| s.split(']').next())
                        .unwrap_or(&self.specialists[sp_i].domain);
                    parts.push(format!("Wave {wv} ({file_tag}): `{sym}`"));
                }
            }
            let ans = parts.join(" | ");
            let used_tok = estimate_o200k_tokens(&ans);
            return StigmergicOutput {
                answer: ans,
                gated: false,
                waves_fired,
                activated_agents,
                blackboard_symbols: blackboard,
                used_tokens: used_tok,
            };
        }

        // For crisp single-symbol code definition / signature / field queries, return the exact
        // defining symbol entry directly without mixing unrelated lines.
        if is_code_q && all_wave_slots.len() == 1 {
            let (sp_i, sl_i, _, _) = all_wave_slots[0];
            let txt = self.specialists[sp_i].slots[sl_i].text.clone();
            let used_tok = estimate_o200k_tokens(&txt);
            return StigmergicOutput {
                answer: txt,
                gated: false,
                waves_fired,
                activated_agents,
                blackboard_symbols: blackboard,
                used_tokens: used_tok,
            };
        }

        let effective_budget = if waves_fired >= 2 || is_code_q {
            budget_tokens.max(180)
        } else {
            budget_tokens
        };
        let mut items = Vec::new();
        let mut typed_items = Vec::new();
        let mut settled_flags = Vec::new();
        let mut selected_ids = Vec::new();
        let mut used_tokens = estimate_o200k_tokens(&self.core_fused);

        for &(sp_i, sl_i, _, _) in &all_wave_slots {
            let sl = &self.specialists[sp_i].slots[sl_i];
            let cost = estimate_o200k_tokens(&sl.text);
            if used_tokens + cost > effective_budget && !items.is_empty() {
                continue;
            }
            used_tokens += cost;
            let et = if sl.is_intention {
                EntryType::Intention
            } else {
                EntryType::Fact
            };
            items.push(sl.text.clone());
            typed_items.push((sl.text.clone(), et));
            settled_flags.push(sl.is_settled);
            selected_ids.push(sl.id.clone());
        }

        let inj = InjectionPack {
            core_fused: self.core_fused.clone(),
            items,
            typed_items,
            settled_flags,
            used_tokens,
            selected_ids,
        };
        let exo = MinidoraExoskeleton::new_hybrid(engine, profile.clone());
        let out = exo.answer_injection(query, &inj, cfg);

        StigmergicOutput {
            answer: out.answer,
            gated: out.gated,
            waves_fired,
            activated_agents,
            blackboard_symbols: blackboard,
            used_tokens: out.used_tokens,
        }
    }

    /// Traces a directed multi-wave call chain from `src_sym` to `dst_sym` across specialist
    /// boundaries, honoring `max_waves` (`Wave 1` = `src_sym` specialist, `Wave 2` = 1st hop, etc.).
    fn trace_directed_call_chain(
        &self,
        src_sym: &str,
        dst_sym: &str,
        max_waves: usize,
        gla_energies: &[f32],
        max_e: f32,
    ) -> Option<StigmergicOutput> {
        let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();
        let mut parent: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
        let mut visited: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut start_nodes: Vec<(usize, usize)> = Vec::new();

        for (sp_i, sp) in self.specialists.iter().enumerate() {
            for (sl_i, sl) in sp.slots.iter().enumerate() {
                if slot_defines_ident(sl, src_sym) {
                    visited.insert((sp_i, sl_i));
                    queue.push_back((sp_i, sl_i, 1));
                    start_nodes.push((sp_i, sl_i));
                }
            }
        }
        if start_nodes.is_empty() {
            return None;
        }

        let mut blackboard: Vec<String> = Vec::new();
        let mut found_target: Option<(usize, usize, usize)> = None;
        let mut deepest_wave = 1usize;

        while let Some((sp_i, sl_i, wave)) = queue.pop_front() {
            deepest_wave = deepest_wave.max(wave);
            let sl = &self.specialists[sp_i].slots[sl_i];
            if wave >= 2 && slot_defines_ident(sl, dst_sym) {
                found_target = Some((sp_i, sl_i, wave));
                break;
            }
            if wave >= max_waves {
                continue;
            }
            for out_sym in &sl.outgoing_refs {
                if !blackboard.contains(out_sym) {
                    blackboard.push(out_sym.clone());
                }
                for (nsp_i, nsp) in self.specialists.iter().enumerate() {
                    for (nsl_i, nsl) in nsp.slots.iter().enumerate() {
                        if visited.contains(&(nsp_i, nsl_i)) {
                            continue;
                        }
                        if slot_defines_ident(nsl, out_sym) {
                            visited.insert((nsp_i, nsl_i));
                            parent.insert((nsp_i, nsl_i), (sp_i, sl_i));
                            let next_w = wave + 1;
                            if slot_defines_ident(nsl, dst_sym) {
                                found_target = Some((nsp_i, nsl_i, next_w));
                                break;
                            }
                            queue.push_back((nsp_i, nsl_i, next_w));
                        }
                    }
                    if found_target.is_some() {
                        break;
                    }
                }
                if found_target.is_some() {
                    break;
                }
            }
            if found_target.is_some() {
                break;
            }
        }

        if let Some((t_sp, t_sl, final_wave)) = found_target {
            let mut path = vec![(t_sp, t_sl)];
            let mut cur = (t_sp, t_sl);
            while let Some(&prev) = parent.get(&cur) {
                path.push(prev);
                cur = prev;
            }
            path.reverse();

            let mut activated_agents = Vec::new();
            let mut chain_steps = Vec::with_capacity(path.len());
            let mut path_blackboard = Vec::new();
            let mut used_tokens = 0usize;

            for (idx, &(sp_i, sl_i)) in path.iter().enumerate() {
                let wv = idx + 1;
                let sp = &self.specialists[sp_i];
                let sl = &sp.slots[sl_i];
                used_tokens += estimate_o200k_tokens(&sl.text);
                let sym = sl
                    .defined_symbols
                    .first()
                    .cloned()
                    .unwrap_or_else(|| sl.id.clone());
                if idx > 0 && !path_blackboard.contains(&sym) {
                    path_blackboard.push(sym.clone());
                }
                let file_tag = sl
                    .text
                    .strip_prefix('[')
                    .and_then(|s| s.split(']').next())
                    .unwrap_or(&sp.domain);
                chain_steps.push(format!("Wave {wv} ({file_tag}) `{sym}`"));
                if !activated_agents.iter().any(|a: &WaveActivation| a.agent_id == sp_i) {
                    let norm_gla = (gla_energies[sp_i] / max_e).clamp(0.0, 1.0);
                    activated_agents.push(WaveActivation {
                        agent_id: sp_i,
                        domain: sp.domain.clone(),
                        wave: wv,
                        gla_energy: gla_energies[sp_i],
                        total_score: 1.0 + 0.15 * norm_gla,
                    });
                }
            }

            let first_sl = &self.specialists[path[0].0].slots[path[0].1];
            let last_sl = &self.specialists[t_sp].slots[t_sl];
            let answer = format!(
                "{}。起点: {} / 終点: {}",
                chain_steps.join(" -> "),
                first_sl.text.trim_end_matches('.'),
                last_sl.text
            );
            return Some(StigmergicOutput {
                answer,
                gated: false,
                waves_fired: final_wave,
                activated_agents,
                blackboard_symbols: path_blackboard,
                used_tokens,
            });
        }

        // Target was NOT reached within `max_waves` (e.g. `--waves 1` on a 2-3 hop chain):
        // report only what the start node knows within `deepest_wave` without hallucinating the path!
        let (s_sp, s_sl) = start_nodes[0];
        let start_slot = &self.specialists[s_sp].slots[s_sl];
        let activated_agents = vec![WaveActivation {
            agent_id: s_sp,
            domain: self.specialists[s_sp].domain.clone(),
            wave: 1,
            gla_energy: gla_energies[s_sp],
            total_score: 1.0,
        }];
        let used_tokens = estimate_o200k_tokens(&start_slot.text);
        Some(StigmergicOutput {
            answer: start_slot.text.clone(),
            gated: false,
            waves_fired: deepest_wave,
            activated_agents,
            blackboard_symbols: blackboard,
            used_tokens,
        })
    }

    /// Saves all `N` differentiated specialist states (`layers` + `conv_hist` + `128 KiB` GLA
    /// matrices) in compact IEEE-754 FP16 binary format (`.bswarm`) with 64-bit FNV-1a checksum.
    pub fn save_bswarm(&self, path: &Path) -> Result<usize, String> {
        let mut buf = Vec::new();
        buf.extend_from_slice(BSWARM_MAGIC);
        write_str(&mut buf, &self.arch_name);
        write_str(&mut buf, &self.core_fused);
        buf.extend_from_slice(&(self.specialists.len() as u32).to_le_bytes());

        for sp in &self.specialists {
            buf.extend_from_slice(&(sp.agent_id as u32).to_le_bytes());
            write_str(&mut buf, &sp.domain);

            let mut flat_base = Vec::with_capacity(NL * E);
            for l in 0..NL {
                flat_base.extend_from_slice(&sp.state.layers[l]);
            }
            write_f16_vec(&mut buf, &flat_base);

            if let Some(ref gla) = sp.state.gla {
                buf.push(1u8);
                buf.extend_from_slice(&(gla.blocks.len() as u32).to_le_bytes());
                for blk in &gla.blocks {
                    let mut flat_conv = Vec::with_capacity(AF_CONV_HIST * E);
                    for lag in 0..AF_CONV_HIST {
                        flat_conv.extend_from_slice(&blk.conv_hist[lag]);
                    }
                    write_f16_vec(&mut buf, &flat_conv);

                    let mut flat_s = Vec::with_capacity(NH * HD * HD);
                    for hd in 0..NH {
                        flat_s.extend_from_slice(&blk.s_mat[hd]);
                    }
                    write_f16_vec(&mut buf, &flat_s);
                }
            } else {
                buf.push(0u8);
            }

            buf.extend_from_slice(&(sp.slots.len() as u32).to_le_bytes());
            for sl in &sp.slots {
                write_str(&mut buf, &sl.id);
                write_str(&mut buf, &sl.text);
                buf.push(if sl.is_settled { 1 } else { 0 });
                buf.push(if sl.is_intention { 1 } else { 0 });
                write_str_vec(&mut buf, &sl.defined_symbols);
                write_str_vec(&mut buf, &sl.outgoing_refs);
            }
        }

        let csum = fnv1a_64(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let total = buf.len();
        fs::write(path, buf).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        Ok(total)
    }

    pub fn load_bswarm(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if raw.len() < 16 || &raw[0..8] != BSWARM_MAGIC {
            return Err("invalid .bswarm magic header".to_string());
        }
        let payload_len = raw.len() - 8;
        let expected_csum = u64::from_le_bytes(raw[payload_len..].try_into().unwrap());
        let actual_csum = fnv1a_64(&raw[..payload_len]);
        if expected_csum != actual_csum {
            return Err(format!(
                ".bswarm checksum mismatch: expected {expected_csum:016x}, got {actual_csum:016x}"
            ));
        }

        let mut cur = 8usize;
        let body = &raw[..payload_len];
        let arch_name = read_str(body, &mut cur)?;
        let core_fused = read_str(body, &mut cur)?;
        let n_sp = read_u32(body, &mut cur)? as usize;

        let mut specialists = Vec::with_capacity(n_sp);
        for _ in 0..n_sp {
            let agent_id = read_u32(body, &mut cur)? as usize;
            let domain = read_str(body, &mut cur)?;

            let flat_base = read_f16_vec(body, &mut cur)?;
            if flat_base.len() != NL * E {
                return Err("corrupt PNRLM4 layer state in .bswarm".into());
            }
            let mut layers = [[0.0f32; E]; NL];
            for l in 0..NL {
                layers[l].copy_from_slice(&flat_base[l * E..(l + 1) * E]);
            }

            let has_gla = read_u8(body, &mut cur)? != 0;
            let gla = if has_gla {
                let n_af = read_u32(body, &mut cur)? as usize;
                let mut blocks = Vec::with_capacity(n_af);
                for _ in 0..n_af {
                    let flat_conv = read_f16_vec(body, &mut cur)?;
                    if flat_conv.len() != AF_CONV_HIST * E {
                        return Err("corrupt GLA conv_hist in .bswarm".into());
                    }
                    let mut conv_hist = [[0.0f32; E]; AF_CONV_HIST];
                    for lag in 0..AF_CONV_HIST {
                        conv_hist[lag].copy_from_slice(&flat_conv[lag * E..(lag + 1) * E]);
                    }
                    let flat_s = read_f16_vec(body, &mut cur)?;
                    if flat_s.len() != NH * HD * HD {
                        return Err("corrupt GLA s_mat in .bswarm".into());
                    }
                    let mut s_mat = [[0.0f32; HD * HD]; NH];
                    for hd in 0..NH {
                        s_mat[hd].copy_from_slice(&flat_s[hd * HD * HD..(hd + 1) * HD * HD]);
                    }
                    blocks.push(GlaLayerState { conv_hist, s_mat });
                }
                Some(Box::new(GlaAgentState { blocks }))
            } else {
                None
            };

            let n_slots = read_u32(body, &mut cur)? as usize;
            let mut slots = Vec::with_capacity(n_slots);
            for _ in 0..n_slots {
                let id = read_str(body, &mut cur)?;
                let text = read_str(body, &mut cur)?;
                let is_settled = read_u8(body, &mut cur)? != 0;
                let is_intention = read_u8(body, &mut cur)? != 0;
                let defined_symbols = read_str_vec(body, &mut cur)?;
                let outgoing_refs = read_str_vec(body, &mut cur)?;
                slots.push(SpecialistSlot {
                    id,
                    text,
                    is_settled,
                    is_intention,
                    defined_symbols,
                    outgoing_refs,
                });
            }

            specialists.push(SpecialistAgent {
                agent_id,
                domain,
                state: AgentState { layers, gla },
                slots,
            });
        }

        Ok(Self {
            arch_name,
            core_fused,
            specialists,
        })
    }
}

fn burn_in_specialist_state(model: &Pnrlm4Model, sp: &mut SpecialistAgent) {
    let mut state = AgentState::new();
    for sl in &sp.slots {
        let px = pack_aligned_rgb3(&format!("\n{}", sl.text));
        model.encode_pixels_unscaled(&px, &mut state, 0.0, 1, sp.agent_id);
        model.accumulate_virtual_gla_trace(&px, &mut state);
    }
    sp.state = state;
}

fn slot_defines_ident(sl: &SpecialistSlot, ident: &str) -> bool {
    let short = ident.rsplit("::").next().unwrap_or(ident);
    let has_qual = ident.contains("::");
    sl.defined_symbols.iter().any(|ds| {
        if has_qual {
            ds == ident
        } else {
            ds == ident || ds.rsplit("::").next().map_or(false, |d_short| d_short == short)
        }
    })
}

fn extract_defined_symbols(body: &str, keywords: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    if body.starts_with('[') {
        if let Some(rb) = body.find(']') {
            let after = body[rb + 1..].trim();
            for kw in ["fn ", "struct ", "enum ", "const ", "class ", "interface ", "type "] {
                if let Some(pos) = after.find(kw) {
                    let rest = &after[pos + kw.len()..];
                    let sym: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '.'))
                        .collect();
                    if !sym.is_empty() {
                        out.push(sym.clone());
                        if let Some(short) = sym.rsplit("::").next() {
                            if short != sym && !out.contains(&short.to_string()) {
                                out.push(short.to_string());
                            }
                        }
                    }
                    break;
                }
            }
        }
        return out;
    }
    for k in keywords.iter().take(2) {
        if !out.contains(k) {
            out.push(k.clone());
        }
    }
    out
}

fn extract_outgoing_references(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    if body.starts_with('[') {
        // Code symbol entry: `[file.rs] <signature> — calls: c1, c2. <doc_summary>`
        // 1. Verified project callees from `— calls: ...`
        if let Some(pos) = body.find("— calls:") {
            let tail = &body[pos + "— calls:".len()..];
            let list = tail.split('.').next().unwrap_or(tail);
            for item in list.split(',') {
                let sym = item.trim();
                if sym.len() >= 2 && !out.contains(&sym.to_string()) {
                    out.push(sym.to_string());
                }
            }
        }
        // 2. Custom CamelCase struct/enum types strictly inside `<signature>` (NEVER doc prose!)
        let after_file = body.find(']').map(|p| &body[p + 1..]).unwrap_or(body);
        let sig_end = after_file
            .find("— calls:")
            .or_else(|| after_file.find(". "))
            .unwrap_or(after_file.len());
        let sig_only = &after_file[..sig_end];
        let def_syms = extract_defined_symbols(body, &[]);

        let chars: Vec<char> = sig_only.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i].is_ascii_uppercase() {
                let st = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let tok: String = chars[st..i].iter().collect();
                if tok.len() >= 4
                    && tok.chars().any(|c| c.is_ascii_lowercase())
                    && !def_syms.iter().any(|d| d == &tok || d.starts_with(&format!("{tok}::")))
                    && !matches!(
                        tok.as_str(),
                        "Result"
                            | "Option"
                            | "String"
                            | "Vec"
                            | "Box"
                            | "Path"
                            | "PathBuf"
                            | "Self"
                            | "HashMap"
                            | "BTreeMap"
                            | "BTreeSet"
                            | "VecDeque"
                    )
                    && !out.contains(&tok)
                {
                    out.push(tok);
                }
            } else {
                i += 1;
            }
        }
        return out;
    }

    // Natural-language RHS entity extraction (`は<RHS>` or English predicate RHS)
    if let Some(wa) = body.find('は') {
        let rhs = &body[wa + 'は'.len_utf8()..];
        for u in extract_content_units(rhs) {
            if u.chars().count() >= 2 && !out.contains(&u) && out.len() < 8 {
                out.push(u);
            }
        }
    }
    out
}

fn extract_code_identifiers_from_query(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    // 1. Backticked identifiers `` `foo_bar` `` or `` `Type::method` ``
    let mut rest = query;
    while let Some(s) = rest.find('`') {
        let after = &rest[s + 1..];
        if let Some(e) = after.find('`') {
            let sym = after[..e].trim().trim_end_matches("()");
            if sym.len() >= 2 && !out.contains(&sym.to_string()) {
                out.push(sym.to_string());
            }
            rest = &after[e + 1..];
        } else {
            break;
        }
    }
    // 2. Bare `snake_case`, `Type::method`, or `CamelCase` code tokens
    let chars: Vec<char> = query.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() || chars[i] == '_' {
            let st = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '_' | ':'))
            {
                i += 1;
            }
            let tok: String = chars[st..i].iter().collect();
            let looks_code = tok.contains('_')
                || tok.contains("::")
                || (tok.chars().any(|c| c.is_ascii_uppercase())
                    && tok.chars().any(|c| c.is_ascii_lowercase())
                    && tok.chars().skip(1).any(|c| c.is_ascii_uppercase()));
            if looks_code
                && !out.iter().any(|existing| {
                    existing == &tok
                        || existing
                            .rsplit("::")
                            .next()
                            .map_or(false, |sh| sh == tok)
                })
            {
                out.push(tok);
            }
        } else {
            i += 1;
        }
    }
    out
}

fn violates_code_symbol_u4(query: &str, specialists: &[SpecialistAgent]) -> bool {
    let idents = extract_code_identifiers_from_query(query);
    if idents.is_empty() {
        return false;
    }
    for id in &idents {
        let short = id.rsplit("::").next().unwrap_or(id.as_str());
        let exists = specialists.iter().any(|sp| {
            sp.slots.iter().any(|sl| {
                sl.text.contains(id.as_str())
                    || sl.text.contains(short)
                    || sl.defined_symbols.iter().any(|d| d == id || d == short)
            })
        });
        if !exists {
            return true;
        }
    }
    false
}

fn score_slot_against_query(
    sl: &SpecialistSlot,
    query: &str,
    q_units: &[String],
    q_idents: &[String],
    q_phon: &[crate::reasoning::PhoneticToken],
) -> f32 {
    let mut score = 0.0f32;
    let sl_low = sl.text.to_ascii_lowercase();

    for qid in q_idents {
        let q_short = qid.rsplit("::").next().unwrap_or(qid.as_str());
        if slot_defines_ident(sl, qid) {
            score += if qid.contains("::") && sl.defined_symbols.iter().any(|d| d == qid) {
                2.80
            } else {
                2.40
            };
        } else if sl.text.contains(qid.as_str()) || sl.text.contains(q_short) {
            score += 0.35;
        }
    }

    let mut unit_hits = 0usize;
    for u in q_units {
        if sl.text.contains(u.as_str()) || sl_low.contains(u.as_str()) {
            unit_hits += 1;
        }
    }
    let s_phon = extract_phonetic_tokens(&sl.text);
    let phon_hits = count_cross_script_phonetic_hits(q_phon, &s_phon);
    let total_hits = unit_hits + phon_hits;
    if total_hits > 0 {
        score += 0.55 * ((total_hits as f32) / (q_units.len().max(1) as f32));
    }

    let _ = query;
    score
}

fn query_asks_call_chain(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    query.contains("呼び出し経路")
        || query.contains("コールグラフ")
        || query.contains("どの関数を経由")
        || query.contains("経路は")
        || (query.contains("から")
            && query.contains("まで")
            && (query.contains("呼び出") || query.contains("経路") || query.contains("到達")))
        || ql.contains("call path")
        || ql.contains("call chain")
        || ql.contains("call graph")
}

fn query_asks_callee_locations(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    (query.contains("呼び出") || ql.contains("callee") || ql.contains("calls"))
        && (query.contains("どのファイル")
            || query.contains("どのモジュール")
            || query.contains("定義先")
            || ql.contains("which file")
            || ql.contains("which module"))
}

fn query_wants_cross_symbol_context(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    query_asks_call_chain(query)
        || query_asks_callee_locations(query)
        || query.contains("依存")
        || query.contains("連携")
        || query.contains("経由")
        || ql.contains("depend")
        || ql.contains("across")
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
    buf.extend_from_slice(b);
}

fn write_str_vec(buf: &mut Vec<u8>, items: &[String]) {
    buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for it in items {
        write_str(buf, it);
    }
}

fn write_f16_vec(buf: &mut Vec<u8>, vals: &[f32]) {
    let f16s = f32_slice_to_f16(vals);
    buf.extend_from_slice(&(f16s.len() as u32).to_le_bytes());
    for u in f16s {
        buf.extend_from_slice(&u.to_le_bytes());
    }
}

fn read_u8(body: &[u8], cur: &mut usize) -> Result<u8, String> {
    if *cur >= body.len() {
        return Err("unexpected EOF in .bswarm".into());
    }
    let v = body[*cur];
    *cur += 1;
    Ok(v)
}

fn read_u32(body: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > body.len() {
        return Err("unexpected EOF reading u32 in .bswarm".into());
    }
    let v = u32::from_le_bytes(body[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_str(body: &[u8], cur: &mut usize) -> Result<String, String> {
    let len = read_u32(body, cur)? as usize;
    if *cur + len > body.len() {
        return Err("unexpected EOF reading string in .bswarm".into());
    }
    let s = std::str::from_utf8(&body[*cur..*cur + len])
        .map_err(|e| e.to_string())?
        .to_string();
    *cur += len;
    Ok(s)
}

fn read_str_vec(body: &[u8], cur: &mut usize) -> Result<Vec<String>, String> {
    let n = read_u32(body, cur)? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_str(body, cur)?);
    }
    Ok(out)
}

fn read_f16_vec(body: &[u8], cur: &mut usize) -> Result<Vec<f32>, String> {
    let n = read_u32(body, cur)? as usize;
    let byte_len = n.checked_mul(2).ok_or("f16 len overflow")?;
    if *cur + byte_len > body.len() {
        return Err("unexpected EOF reading f16 slice in .bswarm".into());
    }
    let u16s: Vec<u16> = body[*cur..*cur + byte_len]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    *cur += byte_len;
    Ok(f16_slice_to_f32(&u16s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code_ast::ingest_codebase_to_repo;
    use crate::pnrlm4::{Pnrlm4Block, WeightBuf, RK, V};

    fn dummy_model() -> Pnrlm4Model {
        let blocks = std::array::from_fn(|l| Pnrlm4Block {
            a: [0.6; E],
            n1: [1.0; E],
            n2: [1.0; E],
            wi: WeightBuf::F32(vec![if l % 2 == 0 { 0.01 } else { -0.01 }; E * E]),
            wo: WeightBuf::F32(vec![0.01; E * E]),
            u_kern: vec![0.02; NH * RK * HD],
            w_kern: vec![0.02; NH * RK * HD],
            wgu: WeightBuf::F32(vec![0.01; 2 * 768 * E]),
            wd: WeightBuf::F32(vec![0.01; E * 768]),
        });
        Pnrlm4Model {
            e0: vec![0.02; V * E],
            e1: vec![0.02; V * E],
            e2: vec![0.02; V * E],
            blocks,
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
    fn test_multi_wave_cross_module_call_chain_and_bswarm_fp16() {
        let tmp = std::env::temp_dir().join(format!("babelea_stigmergy_test_{}", std::process::id()));
        let src_dir = tmp.join("src");
        let mem_dir = tmp.join("mem");
        let pod_path = tmp.join("pod.bswarm");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&src_dir).unwrap();

        fs::write(
            src_dir.join("router.rs"),
            "pub fn dispatch_request(q: &str) -> usize {\n    execute_pipeline(q)\n}\n",
        )
        .unwrap();
        fs::write(
            src_dir.join("pipeline.rs"),
            "pub fn execute_pipeline(q: &str) -> usize {\n    run_simd_kernel(q.len())\n}\n",
        )
        .unwrap();
        fs::write(
            src_dir.join("kernel.rs"),
            "pub fn run_simd_kernel(n: usize) -> usize {\n    n * 2\n}\n",
        )
        .unwrap();

        let rep = ingest_codebase_to_repo(&mem_dir, &src_dir, "2026-12-15").unwrap();
        assert_eq!(rep.files_scanned, 3);
        assert_eq!(rep.symbols_extracted, 3);

        let model = dummy_model();
        let pod = PersistentSwarmPod::build_from_repo(&model, &mem_dir, 3).unwrap();
        assert_eq!(pod.specialists.len(), 3);

        let bytes = pod.save_bswarm(&pod_path).unwrap();
        assert!(bytes > 0);
        let mut loaded = PersistentSwarmPod::load_bswarm(&pod_path).unwrap();
        assert_eq!(loaded.specialists.len(), 3);

        // Tamper checksum check
        let mut raw = fs::read(&pod_path).unwrap();
        raw[16] ^= 0xff;
        let bad_path = tmp.join("bad.bswarm");
        fs::write(&bad_path, raw).unwrap();
        assert!(PersistentSwarmPod::load_bswarm(&bad_path).is_err());

        let engine = SwarmEngine::new(&model, None);
        let prof = MinidoraTuningProfile::default();
        let cfg = SwarmConfig::default();

        // 1-wave cannot reach `run_simd_kernel` (3rd module) from `dispatch_request`
        let w1 = loaded.query_stigmergic(
            &engine,
            &prof,
            "`dispatch_request` から `run_simd_kernel` までの呼び出し経路は？",
            1,
            150,
            &cfg,
        );
        assert_eq!(w1.waves_fired, 1);
        assert!(!w1.answer.contains("run_simd_kernel"));

        // 3-wave stigmergic relay discovers `router.rs -> pipeline.rs -> kernel.rs` across all 3 specialists!
        let w3 = loaded.query_stigmergic(
            &engine,
            &prof,
            "`dispatch_request` から `run_simd_kernel` までの呼び出し経路は？",
            3,
            150,
            &cfg,
        );
        assert_eq!(w3.waves_fired, 3);
        assert_eq!(w3.activated_agents.len(), 3);
        assert!(w3.answer.contains("execute_pipeline"));
        assert!(w3.answer.contains("run_simd_kernel"));

        // Nonexistent symbol U4 abstention
        let u4 = loaded.query_stigmergic(
            &engine,
            &prof,
            "`phantom_cuda_allocator` の実装はどこですか？",
            3,
            150,
            &cfg,
        );
        assert!(u4.gated);

        // Incremental multi-turn `--remember` updates only 1 specialist without wiping the other 2
        let snap_other = loaded.specialists[0].state.layers;
        let updated = loaded
            .absorb_incremental_text(&model, &mem_dir, "デプロイ先は東京リージョンである。", "2026-12-15")
            .unwrap();
        assert_eq!(updated, 1);
        let unchanged_cnt = loaded
            .specialists
            .iter()
            .take(3)
            .filter(|sp| sp.state.layers == snap_other || sp.slots.len() == 1)
            .count();
        assert!(unchanged_cnt >= 2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
