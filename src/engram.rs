//! Attention-Free Cohort-Weighted Byte-RGB Engram Copy-Pointer (`src/engram.rs`).
//!
//! Bridges the in-context entity-copying gap of ultra-small (`3.42M`) attention-free recurrent
//! models without $O(T^2)$ Self-Attention:
//! 1. Scores each non-shared evidence slot by combining `minidora` 256-dim latent feature cosine
//!    resonance with content character n-gram overlap and temporal supersession priority.
//! 2. Uses **MAX-pooled** (never SUM-pooled) sequential 3-byte pixel cursor boosts across
//!    `r -> g -> b` so shared UTF-8 lead bytes (`0xE3` in Japanese kana) never pile up or corrupt
//!    codepoint boundaries.
//! 3. Consumes pixel credits upon emission to prevent repetition loops and supports multi-fact
//!    multi-sentence synthesis whenever 2+ cohorts carry high salience (`weight >= 0.18`).

use crate::pnrlm4::{pack_utf8_to_pixels, AgentState, Pnrlm4Model, E, V};
use std::collections::HashSet;

pub const DEFAULT_COPY_BOOST: f32 = 11.0;
const JP_PERIOD_RGB: [u8; 3] = [0xE3, 0x80, 0x82]; // '。'

/// Pads a UTF-8 string with `0..=2` trailing ASCII spaces so its byte length is an exact multiple
/// of 3 (`0 mod 3`), preventing byte loss or RGB phase shift across non-shared context boundaries.
pub fn pad_str_to_rgb_boundary(s: &str) -> Vec<u8> {
    let mut bytes = s.as_bytes().to_vec();
    let rem = bytes.len() % 3;
    if rem != 0 {
        bytes.resize(bytes.len() + (3 - rem), b' ');
    }
    bytes
}

/// Builds an assistant turn prompt guaranteed to end on an exact `0 mod 3` byte boundary so
/// autoregressive Byte-RGB generation starts cleanly at pixel byte 0 (`e0`).
pub fn escape_json_str_body(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

pub fn build_aligned_assistant_prompt(query: &str) -> String {
    for spaces in ["  ", "   ", " "] {
        let cand = format!("{query}{spaces}\n### アシスタント:\n");
        if cand.len() % 3 == 0 {
            return cand;
        }
    }
    let mut fallback = format!("{query}\n### アシスタント:\n");
    while fallback.len() % 3 != 0 {
        fallback.push(' ');
    }
    fallback
}

pub fn build_aligned_assistant_prompt_for_model(model: &Pnrlm4Model, query: &str) -> String {
    if !model.has_gla_adapter() {
        return build_aligned_assistant_prompt(query);
    }
    let q_esc = escape_json_str_body(query);
    for spaces in [" ", "  ", "   "] {
        let cand = format!("{{\"user\": \"{q_esc}\",{spaces}\"assistant\": \"");
        if cand.len() % 3 == 0 {
            return cand;
        }
    }
    format!("{{\"user\": \"{q_esc}\", \"assistant\": \"")
}

#[derive(Clone, Debug)]
pub struct EvidenceSlot {
    pub text: String,
    pub pixels: Vec<[u8; 3]>,
    pub credits: Vec<f32>,
    pub weight: f32,
    /// `false` for Neveremem `intention` entries (which steer recurrent state `hs` without
    /// being copied verbatim as external factual output).
    pub copy_eligible: bool,
}

#[derive(Clone, Debug)]
pub struct ByteEngramCursor {
    pub slots: Vec<EvidenceSlot>,
    pub active_cursor: Option<(usize, usize)>, // (slot_idx, pixel_idx)
    pub copy_boost: f32,
}

impl ByteEngramCursor {
    /// Scores non-shared slots using `minidora`'s 256-dim latent feature extractor + lexical
    /// n-gram resonance + temporal priority (`[CURRENT]` vs superseded `旧` facts).
    pub fn build(
        model: &Pnrlm4Model,
        query: &str,
        raw_slots: &[(String, bool)], // (unlabeled_text, copy_eligible)
        rl_slot_biases: Option<&[f32]>,
        copy_boost: f32,
    ) -> Self {
        if raw_slots.is_empty() {
            return Self {
                slots: Vec::new(),
                active_cursor: None,
                copy_boost,
            };
        }

        // Encode query feature vector via minidora
        let q_padded = pad_str_to_rgb_boundary(query);
        let (q_px, _) = pack_utf8_to_pixels(&q_padded);
        let mut q_state = AgentState::new();
        let v_q = if !q_px.is_empty() {
            model.encode_pixels_unscaled(&q_px, &mut q_state, 0.0, 1, 0)
        } else {
            [0.0f32; E]
        };
        let v_q_unit = normalize_256(&v_q);
        let q_grams = content_char_ngrams(query);

        let mut raw_scores = Vec::with_capacity(raw_slots.len());
        let mut built_slots = Vec::with_capacity(raw_slots.len());

        for (idx, (text, copy_eligible)) in raw_slots.iter().enumerate() {
            let trimmed = text.trim();
            let padded = pad_str_to_rgb_boundary(trimmed);
            let (pixels, _) = pack_utf8_to_pixels(&padded);

            let mut s_state = AgentState::new();
            let v_s = if !pixels.is_empty() {
                model.encode_pixels_unscaled(&pixels, &mut s_state, 0.0, 1, idx)
            } else {
                [0.0f32; E]
            };
            let v_s_unit = normalize_256(&v_s);
            let lat_cos = dot_256(&v_s_unit, &v_q_unit);

            let s_grams = content_char_ngrams(trimmed);
            let inter = q_grams.intersection(&s_grams).count();
            let lex_ov = (inter as f32) / (q_grams.len().max(1) as f32);

            let rank_bonus = 0.12 / (1.0 + idx as f32);
            let past_pen = if trimmed.contains('旧') && !query.contains('旧') {
                -0.45
            } else {
                0.0
            };
            let rl_bias = rl_slot_biases
                .and_then(|b| b.get(idx).copied())
                .unwrap_or(0.0);

            let score = 5.0 * lex_ov + 1.0 * lat_cos + rank_bonus + past_pen + rl_bias;
            raw_scores.push(score);

            let credits = vec![if *copy_eligible { 1.0 } else { 0.0 }; pixels.len()];
            built_slots.push(EvidenceSlot {
                text: trimmed.to_string(),
                pixels,
                credits,
                weight: 0.0,
                copy_eligible: *copy_eligible,
            });
        }

        // Softmax over copy-eligible slots (intentions keep moderate state prior without stealing copy mass)
        let mut max_sc = f32::NEG_INFINITY;
        for (i, &sc) in raw_scores.iter().enumerate() {
            if built_slots[i].copy_eligible && sc > max_sc {
                max_sc = sc;
            }
        }
        if max_sc.is_finite() {
            let mut sum = 0.0f32;
            for (i, slot) in built_slots.iter_mut().enumerate() {
                if slot.copy_eligible {
                    slot.weight = (6.0 * (raw_scores[i] - max_sc)).exp();
                    sum += slot.weight;
                } else {
                    slot.weight = 0.05;
                }
            }
            let inv = 1.0 / sum.max(1e-6);
            for slot in &mut built_slots {
                if slot.copy_eligible {
                    slot.weight *= inv;
                }
            }
        }

        Self {
            slots: built_slots,
            active_cursor: None,
            copy_boost,
        }
    }

    pub fn slot_weights(&self) -> Vec<f32> {
        self.slots.iter().map(|s| s.weight).collect()
    }

    /// Computes MAX-pooled logit boosts for byte `r`, and returns candidate tuples for `g` and `b`.
    pub fn compute_r_boosts(&self, out_boost_r: &mut [f32; V]) -> Vec<(f32, u8, u8, u8)> {
        *out_boost_r = [0.0f32; V];
        if self.copy_boost <= 0.0 || self.slots.is_empty() {
            return Vec::new();
        }

        let mut cands = Vec::new();
        for (s_idx, slot) in self.slots.iter().enumerate() {
            if !slot.copy_eligible || slot.weight < 0.08 {
                continue;
            }
            for (k, &px) in slot.pixels.iter().enumerate() {
                let cr = slot.credits[k];
                if cr <= 0.01 {
                    continue;
                }
                let b_val = if self.active_cursor == Some((s_idx, k.wrapping_sub(1))) && k > 0 {
                    self.copy_boost * 2.5 * slot.weight * cr
                } else if self.active_cursor.is_none() && k == 0 {
                    self.copy_boost * 1.8 * slot.weight * cr
                } else {
                    self.copy_boost * 0.45 * slot.weight * cr / (1.0 + 0.05 * (k as f32))
                };
                let pr = px[0] as usize;
                if b_val > out_boost_r[pr] {
                    out_boost_r[pr] = b_val;
                }
                cands.push((b_val, px[0], px[1], px[2]));
            }
        }
        cands
    }

    pub fn compute_g_boosts(cands: &[(f32, u8, u8, u8)], chosen_r: u8, out_boost_g: &mut [f32; V]) {
        *out_boost_g = [0.0f32; V];
        for &(b_val, pr, pg, _) in cands {
            if pr == chosen_r && b_val > out_boost_g[pg as usize] {
                out_boost_g[pg as usize] = b_val;
            }
        }
    }

    pub fn compute_b_boosts(
        cands: &[(f32, u8, u8, u8)],
        chosen_r: u8,
        chosen_g: u8,
        out_boost_b: &mut [f32; V],
    ) {
        *out_boost_b = [0.0f32; V];
        for &(b_val, pr, pg, pb) in cands {
            if pr == chosen_r && pg == chosen_g && b_val > out_boost_b[pb as usize] {
                out_boost_b[pb as usize] = b_val;
            }
        }
    }

    /// Consumes credit for the emitted pixel `rgb`, updates the sequential cursor, and returns
    /// `true` if all high-salience evidence sentences (`weight >= 0.18`) have completed at `'。'`.
    pub fn observe_emitted(&mut self, rgb: [u8; 3], gen_bytes: &[u8], step: usize) -> bool {
        if self.copy_boost <= 0.0 || self.slots.is_empty() {
            return false;
        }

        let mut next_cursor = None;
        if let Some((cs, ck)) = self.active_cursor {
            if ck + 1 < self.slots[cs].pixels.len() && self.slots[cs].pixels[ck + 1] == rgb {
                self.slots[cs].credits[ck + 1] = 0.0;
                next_cursor = Some((cs, ck + 1));
            }
        }
        if next_cursor.is_none() {
            let mut best_w = -1.0f32;
            for (s_idx, slot) in self.slots.iter_mut().enumerate() {
                if !slot.copy_eligible || slot.weight < best_w {
                    continue;
                }
                for (k, &px) in slot.pixels.iter().enumerate() {
                    if slot.credits[k] > 0.0 && px == rgb {
                        slot.credits[k] = 0.0;
                        next_cursor = Some((s_idx, k));
                        best_w = slot.weight;
                        break;
                    }
                }
            }
        }
        self.active_cursor = next_cursor;

        let recent_window = &gen_bytes[gen_bytes.len().saturating_sub(6)..];
        let saw_jp_period =
            rgb == JP_PERIOD_RGB || recent_window.windows(3).any(|w| w == JP_PERIOD_RGB);
        let saw_en_period = recent_window.windows(2).any(|w| {
            w[0] == b'.' && (w[1] == b' ' || w[1] == b'\n' || w[1] >= 0x80)
        }) || (gen_bytes.ends_with(b".")
            && gen_bytes.len() >= 12
            && self.active_cursor.is_none());
        let saw_period = saw_jp_period || saw_en_period;
        if step >= 3 && saw_period {
            // Check whether any high-salience slot (`weight >= 0.18`) still has >40% unread pixels
            let any_major_unread = self.slots.iter().any(|s| {
                if !s.copy_eligible || s.weight < 0.18 || s.pixels.is_empty() {
                    return false;
                }
                let rem: f32 = s.credits.iter().sum();
                rem > 0.40 * (s.pixels.len() as f32)
            });
            if !any_major_unread {
                return true;
            }
            // Release cursor at sentence boundary so the next high-salience cohort can start at k=0
            self.active_cursor = None;
        }
        false
    }
}

fn content_char_ngrams(s: &str) -> HashSet<String> {
    let filtered: Vec<char> = s
        .chars()
        .filter(|c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '？' | '?'
                        | '。'
                        | '、'
                        | '！'
                        | '!'
                        | '「'
                        | '」'
                        | 'は'
                        | 'が'
                        | 'を'
                        | 'に'
                        | 'で'
                        | 'と'
                        | 'の'
                        | 'も'
                        | 'へ'
                        | 'や'
                )
        })
        .collect();
    let mut set = HashSet::with_capacity(filtered.len() * 2);
    for &c in &filtered {
        set.insert(c.to_string());
    }
    for w in filtered.windows(2) {
        let mut bi = String::with_capacity(6);
        bi.push(w[0]);
        bi.push(w[1]);
        set.insert(bi);
    }
    set
}

fn normalize_256(v: &[f32; E]) -> [f32; E] {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    let inv = 1.0 / (sq.sqrt() + 1e-6);
    let mut out = [0.0f32; E];
    for d in 0..E {
        out[d] = v[d] * inv;
    }
    out
}

fn dot_256(a: &[f32; E], b: &[f32; E]) -> f32 {
    let mut s = 0.0f32;
    for d in 0..E {
        s += a[d] * b[d];
    }
    s
}

/// Extracts coarse L1 (`crate::l1_cache`) trigger ids for the pixel `rgb` that was just emitted
/// plus every content unit newly formed on the valid UTF-8 tail of `gen_bytes` (last `<= 48`
/// bytes). `out` is cleared first, `out[0]` is always `from_rgb(rgb)`, and at most 8 ids are
/// produced, so callers can reuse a single `Vec` across decode steps with zero allocation.
pub fn extract_emitted_trigger_ids(
    rgb: [u8; 3],
    gen_bytes: &[u8],
    out: &mut Vec<crate::net_proto::VocabTriggerId>,
) {
    out.clear();
    out.push(crate::net_proto::VocabTriggerId::from_rgb(rgb));

    let start = gen_bytes.len().saturating_sub(48);
    let tail = crate::pnrlm4::decode_valid_utf8_prefix(&gen_bytes[start..]);
    if tail.trim().is_empty() {
        return;
    }

    for unit in crate::exoskeleton::extract_content_units(&tail) {
        if out.len() >= 8 {
            break;
        }
        let trimmed = unit.trim();
        if trimmed.is_empty() {
            continue;
        }
        let id = crate::net_proto::VocabTriggerId::from_content_unit(trimmed);
        if out.iter().any(|t| t.0 == id.0) {
            continue;
        }
        out.push(id);
    }
    out.truncate(8);
}

impl ByteEngramCursor {
    /// Injects one freshly recalled L1 fact into the live cursor without rebuilding the engram.
    ///
    /// The initial weight is proportional to `(score_q16 as f32 / 65535.0).max(0.25)` and the
    /// remaining copy-eligible mass is rescaled so `sum(copy_eligible) == 1.0`; a fact recalled
    /// mid-sentence therefore competes immediately at the next `'。'` boundary
    /// (`JP_PERIOD_RGB`) or when `active_cursor.is_none()`. Empty pixel vectors and duplicate
    /// texts are rejected. When the cursor already holds 16 slots, a fully exhausted slot
    /// (`credits.iter().all(|&c| c <= 0.01)`) is reclaimed in place, keeping slot indices stable.
    pub fn inject_hot_slot(
        &mut self,
        text: String,
        aligned_pixels: Vec<[u8; 3]>,
        score_q16: u16,
        copy_eligible: bool,
    ) -> bool {
        if aligned_pixels.is_empty() {
            return false;
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        if self.slots.iter().any(|s| s.text.trim() == trimmed) {
            return false;
        }

        let base = (f32::from(score_q16) / 65535.0).max(0.25);

        // Bounded cursor: reclaim an exhausted slot instead of growing without bound.
        let mut target: Option<usize> = None;
        if self.slots.len() >= 16 {
            target = self
                .slots
                .iter()
                .position(|s| s.credits.iter().all(|&c| c <= 0.01));
            match target {
                Some(idx) => {
                    if let Some((cs, _)) = self.active_cursor {
                        if cs == idx {
                            self.active_cursor = None;
                        }
                    }
                    self.slots[idx].weight = 0.0;
                }
                None => return false,
            }
        }

        let mut eligible_mass = 0.0f32;
        for s in &self.slots {
            if s.copy_eligible {
                eligible_mass += s.weight.max(0.0);
            }
        }

        let w_new = if copy_eligible {
            base / (eligible_mass * 0.8 + base).max(1e-6)
        } else {
            0.05
        };

        if copy_eligible && eligible_mass > 0.0 {
            let scale = ((1.0 - w_new) / eligible_mass).max(0.0);
            for s in self.slots.iter_mut() {
                if s.copy_eligible {
                    s.weight *= scale;
                }
            }
        }

        let credits = vec![if copy_eligible { 1.0 } else { 0.0 }; aligned_pixels.len()];
        let slot = EvidenceSlot {
            text: trimmed.to_string(),
            pixels: aligned_pixels,
            credits,
            weight: w_new,
            copy_eligible,
        };
        match target {
            Some(idx) => self.slots[idx] = slot,
            None => self.slots.push(slot),
        }
        true
    }
}
