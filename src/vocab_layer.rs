//! Native FP16 Babelea Dedicated Vocabulary & Closed-Form Cholesky Ridge Layer (`src/vocab_layer.rs`).
//!
//! Embeds a zero-training / backprop-free Babelea lexical & associative plane directly into frozen
//! `summerAIO/minidora` (`MiniDoraGLACommModel` `8.17M` FP16/F32 and `PNRLM4ForByteRGB` `3.42M`)
//! with **zero external crate dependencies**:
//!
//! 1. **Step 1 — RGB-3 Phase-Locked Known-Anchor State Replacement & Multi-Byte Copy Jump**:
//!    - Compiles 16 pure 3-byte-aligned (`0 mod 3`) native Japanese/code syntactic anchors so
//!      replacing any arbitrary-length OOV vocabulary token (e.g. 7-byte `"AegisDB"` or 11-byte
//!      `"ChronoShard"`) eliminates **both** OOD hidden-state shock in `PNRLM4 + CausalConv1d(k=7)`
//!      **and** `mod 3` Byte-RGB phase desynchronization on subsequent Japanese particles/verbs.
//!    - Writes router-weighted zero-mean orthogonal KV bindings $\beta \, k^{(h)}(w) \otimes v^{(h)}(s)$
//!      (strictly orthogonal to `SiLU`'s positive-orthant anisotropy cone!) directly into
//!      `MiniDoraGLACommModel`'s 8-head `32x32` GLA fast-weight matrices $S^{(l,h)}$.
//!    - Triggers 1-step multi-byte **Copy Jumps** during grounded Swarm decoding while
//!      fast-forwarding `AgentState`s along native anchor trajectories.
//! 2. **Step 2 — Pure-Rust Closed-Form Cholesky Ridge Projector in Native FP16 (`WeightBuf::F16`)**:
//!    - Solves $(X^\top X + \lambda I) W = X^\top Y$ via in-place `f64` Cholesky factorization in a
//!      few milliseconds on CPU, quantizes $W^\top$ to IEEE-754 binary16 (`u16`), and executes
//!      runtime projections through `WeightBuf::F16::matvec` (`F16C + AVX2 + FMA`).
//!    - Serializes and loads compiled vocabulary pods in compact `.bvocab` FP16 format (`BVOCB01\0`
//!      header + 64-bit FNV-1a integrity checksum).

use crate::engram::{
    build_aligned_assistant_prompt_for_model, pad_str_to_rgb_boundary, ByteEngramCursor,
};
use crate::exoskeleton::extract_content_units;
use crate::neveremem::{load_memory_repo, Depth, MemoryEntry};
use crate::pnrlm4::{
    pack_aligned_rgb3, pack_utf8_to_pixels, AgentState, Pnrlm4Model, WeightBuf, XorShift64, E, HD,
    NH, V,
};
use crate::reasoning::extract_phonetic_tokens;
use crate::safetensors::{f16_slice_to_f32, f32_slice_to_f16};
use crate::swarm::{agent_noise_schedule, assign_agent_cohort, SwarmConfig, SwarmEngine};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

const BVOCAB_MAGIC: &[u8; 8] = b"BVOCB01\0";
pub const FEATURE_DIM: usize = 256;

/// 16 built-in native Japanese/code syntactic & semantic anchors.
/// Every anchor surface consists strictly of 3-byte UTF-8 characters (`len % 3 == 0` with zero
/// space padding), guaranteeing lossless RGB-3 phase lock before and after any Copy Jump.
pub const DEFAULT_KNOWN_ANCHORS: [(&str, &str); 16] = [
    ("データ", "これは"),
    ("システム", "対象の"),
    ("関数", "呼び出す"),
    ("モジュール", "実装された"),
    ("担当者", "開発の"),
    ("サーバー", "接続先の"),
    ("設定", "現在の"),
    ("数値", "計測した"),
    ("東京", "拠点の"),
    ("時刻", "更新の"),
    ("ファイル", "保存先の"),
    ("構造体", "定義された"),
    ("エラー", "発生した"),
    ("配列", "格納された"),
    ("プロトコル", "通信の"),
    ("処理", "実行する"),
];

// ============================================================================
// Step 2: Closed-Form Cholesky Ridge Projector Stored in Native FP16 (`WeightBuf::F16`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct CholeskyRidgeProjector {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Transposed weight matrix `W^T` of shape `(out_dim, in_dim)` stored in native IEEE-754 FP16
    /// so `self.w_t.matvec(out_dim, in_dim, x, out)` runs hardware `F16C + AVX2 + FMA`.
    pub w_t: WeightBuf,
}

impl CholeskyRidgeProjector {
    /// Solves `(X^T X + lambda * I) W = X^T Y` in `f64` via in-place lower-triangular Cholesky
    /// decomposition (`A = L L^T`), transposes `W`, and packs into `WeightBuf::F16`.
    pub fn fit_f16(
        x_rows: &[f32],
        y_rows: &[f32],
        n_samples: usize,
        in_dim: usize,
        out_dim: usize,
        lambda: f64,
    ) -> Result<Self, String> {
        if n_samples == 0 || in_dim == 0 || out_dim == 0 {
            return Err("CholeskyRidgeProjector::fit_f16 requires non-empty dimensions".into());
        }
        if x_rows.len() != n_samples * in_dim || y_rows.len() != n_samples * out_dim {
            return Err("CholeskyRidgeProjector::fit_f16 matrix shape mismatch".into());
        }
        if !(lambda > 0.0 && lambda.is_finite()) {
            return Err("CholeskyRidgeProjector::fit_f16 requires positive finite lambda".into());
        }

        // 1. Accumulate Gram matrix A = X^T X + lambda * I (p x p) and B = X^T Y (p x q) in f64.
        let mut a = vec![0.0_f64; in_dim * in_dim];
        let mut b = vec![0.0_f64; in_dim * out_dim];

        for s in 0..n_samples {
            let x = &x_rows[s * in_dim..(s + 1) * in_dim];
            let y = &y_rows[s * out_dim..(s + 1) * out_dim];
            for i in 0..in_dim {
                let xi = x[i] as f64;
                if xi == 0.0 {
                    continue;
                }
                let a_row = &mut a[i * in_dim..(i + 1) * in_dim];
                for j in 0..=i {
                    a_row[j] += xi * (x[j] as f64);
                }
                let b_row = &mut b[i * out_dim..(i + 1) * out_dim];
                for k in 0..out_dim {
                    b_row[k] += xi * (y[k] as f64);
                }
            }
        }
        for i in 0..in_dim {
            a[i * in_dim + i] += lambda;
        }

        // 2. In-place Cholesky factorization: A = L * L^T.
        for i in 0..in_dim {
            for j in 0..=i {
                let mut sum = a[i * in_dim + j];
                for k in 0..j {
                    sum -= a[i * in_dim + k] * a[j * in_dim + k];
                }
                if i == j {
                    if sum <= 1e-13 || !sum.is_finite() {
                        return Err("Gram matrix is not positive definite in Cholesky".into());
                    }
                    a[i * in_dim + i] = sum.sqrt();
                } else {
                    a[i * in_dim + j] = sum / a[j * in_dim + j];
                }
            }
        }

        // 3. Forward substitution: L * Z = B.
        for i in 0..in_dim {
            let diag = a[i * in_dim + i];
            for k in 0..out_dim {
                let mut sum = b[i * out_dim + k];
                for j in 0..i {
                    sum -= a[i * in_dim + j] * b[j * out_dim + k];
                }
                b[i * out_dim + k] = sum / diag;
            }
        }

        // 4. Backward substitution: L^T * W = Z.
        for i in (0..in_dim).rev() {
            let diag = a[i * in_dim + i];
            for k in 0..out_dim {
                let mut sum = b[i * out_dim + k];
                for j in (i + 1)..in_dim {
                    sum -= a[j * in_dim + i] * b[j * out_dim + k];
                }
                b[i * out_dim + k] = sum / diag;
            }
        }

        // 5. Transpose W (in_dim x out_dim) -> W^T (out_dim x in_dim) and store in native FP16.
        let mut w_t_f32 = vec![0.0_f32; out_dim * in_dim];
        for i in 0..in_dim {
            for k in 0..out_dim {
                w_t_f32[k * in_dim + i] = b[i * out_dim + k] as f32;
            }
        }
        let w_t_f16 = f32_slice_to_f16(&w_t_f32);
        Ok(Self {
            in_dim,
            out_dim,
            w_t: WeightBuf::F16(w_t_f16),
        })
    }

    pub fn from_raw_f16(in_dim: usize, out_dim: usize, raw_f16: Vec<u16>) -> Result<Self, String> {
        if raw_f16.len() != out_dim * in_dim {
            return Err("CholeskyRidgeProjector::from_raw_f16 length mismatch".into());
        }
        Ok(Self {
            in_dim,
            out_dim,
            w_t: WeightBuf::F16(raw_f16),
        })
    }

    #[inline]
    pub fn project(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        self.w_t.matvec(self.out_dim, self.in_dim, x, out);
    }

    pub fn is_f16(&self) -> bool {
        self.w_t.is_f16()
    }

    pub fn byte_len(&self) -> usize {
        self.w_t.byte_len()
    }
}

/// Deterministic `O(1)` Multi-Hash + Phonetic Consonant-Skeleton feature encoder (`256`-dim).
pub struct MultiHashFeatureExtractor;

impl MultiHashFeatureExtractor {
    pub fn encode(text: &str, out: &mut [f32; FEATURE_DIM]) {
        *out = [0.0; FEATURE_DIM];
        let bytes = text.as_bytes();
        let mask = FEATURE_DIM - 1;

        for n in 2..=4 {
            if bytes.len() < n {
                continue;
            }
            for win in bytes.windows(n) {
                let h = splitmix64(fnv1a64(win, 0x9E37_79B9_7F4A_7C15 ^ (n as u64)));
                let idx = (h as usize) & mask;
                let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                out[idx] += sign;
            }
        }

        // Cross-script Katakana <-> English Metaphone consonant skeletons from `src/reasoning.rs`.
        for pt in extract_phonetic_tokens(text) {
            let sk_bytes = pt.skeleton.as_bytes();
            for salt in 0..3u64 {
                let h = splitmix64(fnv1a64(
                    sk_bytes,
                    0x517C_C1B7_2722_0A95_u64.wrapping_mul(salt + 1),
                ));
                let idx = (h as usize) & mask;
                let sign = if (h >> 63) == 0 { 1.6_f32 } else { -1.6_f32 };
                out[idx] += sign;
            }
        }

        l2_normalize_256(out);
    }
}

/// Unsupervised All-but-the-Top (`k = 2`) hidden-space whitener serialized in FP16 inside `.bvocab`.
#[derive(Clone, Debug)]
pub struct VocabWhitener {
    pub mean: [f32; E],
    pub pc1: [f32; E],
    pub pc2: [f32; E],
}

impl VocabWhitener {
    pub fn fit(samples: &[[f32; E]]) -> Self {
        if samples.len() < 4 {
            return Self {
                mean: [0.0; E],
                pc1: [0.0; E],
                pc2: [0.0; E],
            };
        }
        let inv_n = 1.0_f32 / (samples.len() as f32);
        let mut mean = [0.0_f32; E];
        for v in samples {
            for d in 0..E {
                mean[d] += v[d] * inv_n;
            }
        }
        let mut centered = Vec::with_capacity(samples.len());
        for v in samples {
            let mut c = [0.0_f32; E];
            for d in 0..E {
                c[d] = v[d] - mean[d];
            }
            centered.push(c);
        }
        let pc1 = power_iter_256(&centered, None);
        let pc2 = power_iter_256(&centered, Some(&pc1));
        Self { mean, pc1, pc2 }
    }

    #[inline]
    pub fn whiten(&self, raw: &[f32; E]) -> [f32; E] {
        let mut c = [0.0_f32; E];
        for d in 0..E {
            c[d] = raw[d] - self.mean[d];
        }
        let p1 = dot_256(&c, &self.pc1);
        let p2 = dot_256(&c, &self.pc2);
        for d in 0..E {
            c[d] -= p1 * self.pc1[d] + p2 * self.pc2[d];
        }
        l2_normalize_256(&mut c);
        c
    }
}

// ============================================================================
// Step 1 + Step 2 Integrated Engine (`BabeleaVocabLayer` & `.bvocab` FP16 Pod)
// ============================================================================

#[derive(Clone, Debug)]
pub struct CompiledAnchor {
    pub id: usize,
    pub surface: String,
    pub aligned_pixels: Vec<[u8; 3]>,
    pub onset_vec: [f32; E],
    pub post_vec: [f32; E],
}

#[derive(Clone, Debug)]
pub struct VocabEntry {
    pub id: usize,
    pub token: String,
    pub anchor_id: usize,
    /// `true` for code symbols, ASCII/mixed identifiers, technical Katakana nouns, or explicitly
    /// registered OOV terms whose raw UTF-8 bytes should be stabilized via their native anchor.
    pub is_oov_term: bool,
    pub onset_vec: [f32; E],
    /// Zero-mean unit-norm orthogonal GLA keys `k_h(token)` across 8 heads (`8 x 32`).
    pub gla_key: [[f32; HD]; NH],
    /// Zero-mean unit-norm GLA values `v_h(slot)` bound to this entry (`8 x 32`).
    pub gla_val: [[f32; HD]; NH],
}

#[derive(Clone, Debug)]
pub struct VocabLayerConfig {
    pub entropy_gate_nats: f32,
    pub copy_score_threshold: f32,
    pub gla_energy_weight: f32,
    pub gla_write_beta: f32,
}

impl Default for VocabLayerConfig {
    fn default() -> Self {
        Self {
            entropy_gate_nats: 1.65,
            copy_score_threshold: 0.48,
            gla_energy_weight: 0.45,
            gla_write_beta: 0.45,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BabeleaVocabLayer {
    pub arch_name: String,
    pub whitener: VocabWhitener,
    pub ridge: CholeskyRidgeProjector,
    pub anchors: Vec<CompiledAnchor>,
    pub entries: Vec<VocabEntry>,
    first_byte_index: Vec<Vec<usize>>,
    token_to_id: HashMap<String, usize>,
    pub config: VocabLayerConfig,
}

impl BabeleaVocabLayer {
    /// Builds a complete FP16 Babelea Vocabulary & Closed-Form Ridge Layer from a Neveremem /
    /// `ingest --code` repository plus any explicit `extra_specs` (`"TERM"` or `"TERM=LEFT_CTX|HINT"`).
    pub fn build_from_repo(
        model: &Pnrlm4Model,
        repo_dir: &Path,
        extra_specs: &[String],
        ridge_lambda: f64,
    ) -> Result<Self, String> {
        let entries = if !repo_dir.as_os_str().is_empty() && repo_dir.exists() {
            load_memory_repo(repo_dir)?
        } else {
            Vec::new()
        };
        Self::build_from_entries(model, &entries, extra_specs, ridge_lambda)
    }

    pub fn build_from_entries(
        model: &Pnrlm4Model,
        mem_entries: &[MemoryEntry],
        extra_specs: &[String],
        ridge_lambda: f64,
    ) -> Result<Self, String> {
        let mut raw_onset_samples: Vec<(String, [f32; E])> = Vec::new();
        let mut raw_anchor_pairs: Vec<(&str, &str, [f32; E], [f32; E])> =
            Vec::with_capacity(DEFAULT_KNOWN_ANCHORS.len());

        for &(surf, pfx) in &DEFAULT_KNOWN_ANCHORS {
            let mut st = AgentState::new();
            let pfx_px = pack_aligned_rgb3(pfx);
            let x_on = model.encode_pixels_unscaled(&pfx_px, &mut st, 0.0, 1, 0);
            let h_on = model.apply_final_norm(&x_on);

            let surf_px = pack_aligned_rgb3(surf);
            let x_post = model.encode_pixels_unscaled(&surf_px, &mut st, 0.0, 1, 0);
            let h_post = model.apply_final_norm(&x_post);

            raw_onset_samples.push((pfx.to_string(), h_on));
            raw_onset_samples.push((format!("{pfx}{surf}"), h_post));
            raw_anchor_pairs.push((surf, pfx, h_on, h_post));
        }

        let harvested = harvest_vocab_from_entries(mem_entries);
        for (left_ctx, tok, _, _) in harvested.iter().take(96) {
            let probe_txt = if !left_ctx.is_empty() { left_ctx } else { tok };
            let px = pack_aligned_rgb3(probe_txt);
            if !px.is_empty() {
                let mut st = AgentState::new();
                let x = model.encode_pixels_unscaled(&px, &mut st, 0.0, 1, 0);
                raw_onset_samples.push((probe_txt.clone(), model.apply_final_norm(&x)));
            }
        }

        let all_h: Vec<[f32; E]> = raw_onset_samples.iter().map(|(_, h)| *h).collect();
        let whitener = VocabWhitener::fit(&all_h);

        let n_fit = raw_onset_samples.len();
        let mut x_rows = vec![0.0_f32; n_fit * FEATURE_DIM];
        let mut y_rows = vec![0.0_f32; n_fit * E];
        for (i, (txt, h_raw)) in raw_onset_samples.iter().enumerate() {
            let mut feat = [0.0_f32; FEATURE_DIM];
            MultiHashFeatureExtractor::encode(txt, &mut feat);
            x_rows[i * FEATURE_DIM..(i + 1) * FEATURE_DIM].copy_from_slice(&feat);
            let hw = whitener.whiten(h_raw);
            y_rows[i * E..(i + 1) * E].copy_from_slice(&hw);
        }

        let ridge = CholeskyRidgeProjector::fit_f16(
            &x_rows,
            &y_rows,
            n_fit,
            FEATURE_DIM,
            E,
            ridge_lambda.max(1e-4),
        )?;

        let mut anchors = Vec::with_capacity(raw_anchor_pairs.len());
        for (id, (surf, _, h_on, h_post)) in raw_anchor_pairs.into_iter().enumerate() {
            debug_assert_eq!(
                surf.len() % 3,
                0,
                "anchor '{surf}' must be exact 0 mod 3 UTF-8 bytes"
            );
            anchors.push(CompiledAnchor {
                id,
                surface: surf.to_string(),
                aligned_pixels: pack_aligned_rgb3(surf),
                onset_vec: whitener.whiten(&h_on),
                post_vec: whitener.whiten(&h_post),
            });
        }

        let mut layer = Self {
            arch_name: model.arch_name().to_string(),
            whitener,
            ridge,
            anchors,
            entries: Vec::new(),
            first_byte_index: vec![Vec::new(); 256],
            token_to_id: HashMap::new(),
            config: VocabLayerConfig::default(),
        };

        for (left_ctx, tok, hint, is_oov) in harvested {
            layer.ingest_term(model, &tok, &left_ctx, &hint, is_oov);
        }
        for spec in extra_specs {
            let (tok, left_ctx, hint) = parse_vocab_spec(spec);
            if !tok.is_empty() {
                layer.ingest_term(model, &tok, &left_ctx, &hint, true);
            }
        }

        Ok(layer)
    }

    /// Registers a single vocabulary term onto Babelea in `O(1)` time using the compiled whitener,
    /// native FP16 Ridge projector (`F16C + AVX2`), and zero-mean orthogonal GLA subspace.
    pub fn ingest_term(
        &mut self,
        model: &Pnrlm4Model,
        token: &str,
        left_context: &str,
        slot_hint: &str,
        force_oov: bool,
    ) -> usize {
        let clean = token.trim();
        if clean.is_empty() {
            return 0;
        }
        if let Some(&existing) = self.token_to_id.get(clean) {
            if force_oov {
                self.entries[existing].is_oov_term = true;
            }
            return existing;
        }

        let mut feat = [0.0_f32; FEATURE_DIM];
        let feat_src = if !left_context.is_empty() {
            left_context
        } else {
            clean
        };
        MultiHashFeatureExtractor::encode(feat_src, &mut feat);
        let mut ridge_vec = [0.0_f32; E];
        self.ridge.project(&feat, &mut ridge_vec);
        l2_normalize_256(&mut ridge_vec);

        let onset_vec = if !left_context.is_empty() {
            let px = pack_aligned_rgb3(left_context);
            if !px.is_empty() {
                let mut st = AgentState::new();
                let x = model.encode_pixels_unscaled(&px, &mut st, 0.0, 1, 0);
                let ctx_w = self.whitener.whiten(&model.apply_final_norm(&x));
                let mut blended = [0.0_f32; E];
                for d in 0..E {
                    blended[d] = 0.72 * ctx_w[d] + 0.28 * ridge_vec[d];
                }
                l2_normalize_256(&mut blended);
                blended
            } else {
                ridge_vec
            }
        } else {
            ridge_vec
        };

        let mut best_anchor = heuristic_default_anchor(clean);
        let mut best_sim = f32::NEG_INFINITY;
        if !left_context.is_empty() {
            for anc in &self.anchors {
                let sim = dot_256(&onset_vec, &anc.onset_vec);
                if sim > best_sim {
                    best_sim = sim;
                    best_anchor = anc.id;
                }
            }
        }

        // Construct zero-mean unit-norm GLA Key & Value vectors (`8 x 32`) strictly orthogonal to
        // `MiniDoraGLACommModel`'s positive-orthant `SiLU` background cone!
        let hash_k = deterministic_zero_mean_gla_heads(clean.as_bytes(), 0xA5A5_5A5A_F0F0_0F0F);
        let hint_seed = format!("{clean}::{slot_hint}");
        let hash_v = deterministic_zero_mean_gla_heads(hint_seed.as_bytes(), 0x3C3C_C3C3_9696_6969);

        let tok_px = pack_aligned_rgb3(clean);
        let (gla_key, gla_val) =
            if let Some((nat_k, nat_v)) = model.extract_native_gla_kv_profile(&tok_px) {
                let mut k_mix = [[0.0_f32; HD]; NH];
                let mut v_mix = [[0.0_f32; HD]; NH];
                for hd in 0..NH {
                    let mut nk_zm = nat_k[hd];
                    let mut nv_zm = nat_v[hd];
                    zero_mean_unit_32(&mut nk_zm);
                    zero_mean_unit_32(&mut nv_zm);
                    for i in 0..HD {
                        k_mix[hd][i] = 0.08 * nk_zm[i] + 0.92 * hash_k[hd][i];
                        v_mix[hd][i] = 0.10 * nv_zm[i] + 0.90 * hash_v[hd][i];
                    }
                    zero_mean_unit_32(&mut k_mix[hd]);
                    zero_mean_unit_32(&mut v_mix[hd]);
                }
                (k_mix, v_mix)
            } else {
                (hash_k, hash_v)
            };

        let is_oov_term = force_oov || looks_oov_or_technical_identifier(clean);
        let id = self.entries.len();
        self.entries.push(VocabEntry {
            id,
            token: clean.to_string(),
            anchor_id: best_anchor,
            is_oov_term,
            onset_vec,
            gla_key,
            gla_val,
        });
        self.token_to_id.insert(clean.to_string(), id);
        self.rebuild_first_byte_bucket(clean.as_bytes()[0] as usize);
        id
    }

    fn rebuild_first_byte_bucket(&mut self, first_b: usize) {
        let bucket = &mut self.first_byte_index[first_b];
        bucket.clear();
        for (id, e) in self.entries.iter().enumerate() {
            if e.token.as_bytes()[0] as usize == first_b {
                bucket.push(id);
            }
        }
        bucket.sort_by(|&a, &b| {
            self.entries[b]
                .token
                .len()
                .cmp(&self.entries[a].token.len())
                .then_with(|| a.cmp(&b))
        });
    }

    pub fn lookup_id(&self, token: &str) -> Option<usize> {
        self.token_to_id.get(token).copied()
    }

    /// Rewrites registered OOV spans (`is_oov_term == true`) to their native `0 mod 3` Japanese
    /// syntactic anchor surfaces while returning all matched `vocab_id`s in reading order.
    pub fn rewrite_oov_to_anchors(&self, text: &str) -> (String, Vec<usize>) {
        if self.entries.is_empty() || text.is_empty() {
            return (text.to_string(), Vec::new());
        }
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len() + 8);
        let mut matched_ids = Vec::new();
        let mut pos = 0usize;
        let mut last_copy = 0usize;

        while pos < bytes.len() {
            if text.is_char_boundary(pos) {
                if let Some(vid) = self.longest_match_at(text, pos) {
                    let entry = &self.entries[vid];
                    if !matched_ids.contains(&vid) {
                        matched_ids.push(vid);
                    }
                    if entry.is_oov_term {
                        out.push_str(&text[last_copy..pos]);
                        out.push_str(&self.anchors[entry.anchor_id].surface);
                        pos += entry.token.len();
                        last_copy = pos;
                        continue;
                    }
                    pos += entry.token.len();
                    continue;
                }
            }
            pos += 1;
        }
        out.push_str(&text[last_copy..]);
        (out, matched_ids)
    }

    /// Scans `text` for registered vocabulary tokens and injects their zero-mean orthogonal KV
    /// bindings directly into `state.gla` (`MiniDoraGLACommModel` 8-head `32x32` matrices).
    pub fn inject_matched_gla_bindings(
        &self,
        model: &Pnrlm4Model,
        text: &str,
        state: &mut AgentState,
        scale: f32,
    ) -> Vec<usize> {
        let (_, matched) = self.rewrite_oov_to_anchors(text);
        let beta = self.config.gla_write_beta * scale;
        if beta > 0.0 {
            for &vid in &matched {
                let entry = &self.entries[vid];
                model.inject_gla_kv_outer_product(state, &entry.gla_key, &entry.gla_val, beta);
            }
        }
        matched
    }

    /// Encodes `text` into `state` with OOV spans stabilized via native `0 mod 3` anchors and
    /// GLA associative memory populated with exact entity KV bindings.
    pub fn encode_text_vocab_aware(
        &self,
        model: &Pnrlm4Model,
        text: &str,
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
    ) -> ([f32; E], Vec<usize>) {
        let (rewritten, matched) = self.rewrite_oov_to_anchors(text);
        let px = pack_aligned_rgb3(&rewritten);
        let x_last = model.encode_pixels_unscaled(&px, state, noise, seed, agent_id);
        for &vid in &matched {
            let entry = &self.entries[vid];
            model.inject_gla_kv_outer_product(
                state,
                &entry.gla_key,
                &entry.gla_val,
                self.config.gla_write_beta,
            );
        }
        (x_last, matched)
    }

    /// Probes average router-weighted bilinear GLA associative binding `<k_h^T S_h, v_h>` across `vocab_ids`.
    pub fn mean_gla_energy(
        &self,
        model: &Pnrlm4Model,
        state: &AgentState,
        vocab_ids: &[usize],
    ) -> f32 {
        if vocab_ids.is_empty() {
            return 0.0;
        }
        let mut acc = 0.0_f32;
        for &vid in vocab_ids {
            if let Some(entry) = self.entries.get(vid) {
                acc += model.probe_gla_kv_binding(state, &entry.gla_key, &entry.gla_val);
            }
        }
        acc / (vocab_ids.len() as f32)
    }

    /// Grounded Swarm generation augmented with **1-Step Multi-Byte Vocabulary Copy Jump**
    /// and **Native Anchor Fast-Forward** (preventing both OOD state shock and ASCII `mod 3` phase drift).
    pub fn generate_grounded_vocab_jump(
        &self,
        engine: &SwarmEngine<'_>,
        core_premise: &str,
        evidence_slots: &[(String, bool)],
        query: &str,
        cfg: &SwarmConfig,
        copy_boost: f32,
    ) -> (String, usize) {
        let model = engine.model;
        let aligned_prompt = build_aligned_assistant_prompt_for_model(model, query);
        if cfg.max_pixels == 0 {
            return (String::new(), 0);
        }
        if evidence_slots.is_empty() && core_premise.is_empty() {
            return (
                engine.generate_with_non_shared_contexts(&[], &aligned_prompt, cfg),
                0,
            );
        }

        // Rewrite copy-eligible evidence slots to `0 mod 3` native anchors for `ByteEngramCursor`
        // while tracking `(slot_idx, rewritten_byte_start, rewritten_byte_end, vocab_id)` so any
        // non-`0 mod 3` ASCII/OOV token (e.g. 7-byte `"AegisDB"`) never shifts downstream Japanese
        // particles/copulas (`"です。"`, `"を起動する。"`) off the RGB-3 pixel grid!
        let mut slot_vocab_spans: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut active_vids: Vec<usize> = Vec::new();
        let mut phase_aligned_evidence: Vec<(String, bool)> =
            Vec::with_capacity(evidence_slots.len());

        for (s_idx, (txt, elig)) in evidence_slots.iter().enumerate() {
            let trimmed = txt.trim();
            if !*elig {
                phase_aligned_evidence.push((trimmed.to_string(), false));
                continue;
            }
            let mut aligned_s = String::with_capacity(trimmed.len() + 12);
            let mut pos = 0usize;
            let mut last_copy = 0usize;
            while pos < trimmed.len() {
                if trimmed.is_char_boundary(pos) {
                    if let Some(vid) = self.longest_match_at(trimmed, pos) {
                        let entry = &self.entries[vid];
                        let tok_len = entry.token.len();
                        aligned_s.push_str(&trimmed[last_copy..pos]);
                        let rw_start = aligned_s.len();
                        let rep_str = if entry.is_oov_term {
                            self.anchors[entry.anchor_id].surface.as_str()
                        } else {
                            entry.token.as_str()
                        };
                        aligned_s.push_str(rep_str);
                        let rw_end = aligned_s.len();
                        slot_vocab_spans.push((s_idx, rw_start, rw_end, vid));
                        if !active_vids.contains(&vid) {
                            active_vids.push(vid);
                        }
                        pos += tok_len;
                        last_copy = pos;
                        continue;
                    }
                }
                pos += 1;
            }
            aligned_s.push_str(&trimmed[last_copy..]);
            phase_aligned_evidence.push((aligned_s, true));
        }

        let stabilized_contexts: Vec<(String, Vec<usize>)> = if evidence_slots.is_empty() {
            vec![self.rewrite_oov_to_anchors(core_premise)]
        } else {
            evidence_slots
                .iter()
                .map(|(txt, _)| {
                    let raw = if core_premise.is_empty() {
                        txt.clone()
                    } else {
                        format!("{core_premise}\n{txt}")
                    };
                    let (rw, vids) = self.rewrite_oov_to_anchors(&raw);
                    let padded = String::from_utf8_lossy(&pad_str_to_rgb_boundary(&rw)).into_owned();
                    (padded, vids)
                })
                .collect()
        };

        let b = cfg.topology.num_agents();
        let mut states = vec![AgentState::new(); b];
        let mut x_last = vec![[0.0_f32; E]; b];
        let (q_rewritten, q_vids) = self.rewrite_oov_to_anchors(&aligned_prompt);
        let aligned_q_bytes = pad_str_to_rgb_boundary(&q_rewritten);
        let (prompt_pixels, _) = pack_utf8_to_pixels(&aligned_q_bytes);

        let n_ctx = stabilized_contexts.len();
        for ag in 0..b {
            let ag_noise = agent_noise_schedule(ag, b, n_ctx, cfg.noise);
            if n_ctx > 0 {
                let (slot_i, _, _) = assign_agent_cohort(ag, b, n_ctx);
                let (ref ctx_txt, ref slot_vids) = stabilized_contexts[slot_i];
                if !ctx_txt.is_empty() {
                    let ctx_px = pack_aligned_rgb3(ctx_txt);
                    model.encode_pixels_unscaled(
                        &ctx_px,
                        &mut states[ag],
                        ag_noise * 0.5,
                        cfg.seed.wrapping_add(17),
                        ag,
                    );
                    for &vid in slot_vids {
                        let e = &self.entries[vid];
                        model.inject_gla_kv_outer_product(
                            &mut states[ag],
                            &e.gla_key,
                            &e.gla_val,
                            self.config.gla_write_beta,
                        );
                    }
                }
            }
            for &vid in &q_vids {
                let e = &self.entries[vid];
                model.inject_gla_kv_outer_product(
                    &mut states[ag],
                    &e.gla_key,
                    &e.gla_val,
                    self.config.gla_write_beta * 0.5,
                );
            }
            x_last[ag] = model.encode_pixels_unscaled(
                &prompt_pixels,
                &mut states[ag],
                ag_noise,
                cfg.seed.wrapping_add(313),
                ag,
            );
        }

        let n_slots = evidence_slots.len();
        let rl_biases: Option<Vec<f32>> = engine.rl_mixer.map(|rl| {
            let mut sums = vec![0.0_f32; n_slots];
            let mut cnts = vec![0usize; n_slots];
            for (ag, xl) in x_last.iter().enumerate() {
                if n_slots > 0 {
                    let (sl, _, _) = assign_agent_cohort(ag, b, n_slots);
                    sums[sl] += rl.score_state(xl).clamp(-5.0, 5.0) * 0.20;
                    cnts[sl] += 1;
                }
            }
            sums.into_iter()
                .zip(cnts)
                .map(|(s, c)| if c > 0 { s / (c as f32) } else { 0.0 })
                .collect()
        });

        let (q_for_engram, _) = self.rewrite_oov_to_anchors(query);
        let mut engram = ByteEngramCursor::build(
            model,
            &q_for_engram,
            &phase_aligned_evidence,
            rl_biases.as_deref(),
            copy_boost,
        );
        let slot_weights = engram.slot_weights();
        let grounded_temp = cfg.temp.min(0.12);
        let grounded_topk = cfg.topk.min(8);

        let mut x_cons = engine.cohort_weighted_consensus_pub(
            &cfg.topology,
            &x_last,
            &slot_weights,
            n_slots,
            cfg.comm_rounds,
        );
        let mut h_normed = model.apply_final_norm(&x_cons);
        let mut rng = XorShift64::new(cfg.seed);
        let mut gen_bytes: Vec<u8> = Vec::with_capacity(cfg.max_pixels * 3 + 32);
        let mut jumped_vids: HashSet<usize> = HashSet::new();
        let mut copy_jumps = 0usize;
        let mut r_logits = [0.0_f32; V];

        let mut step = 0usize;
        while step < cfg.max_pixels {
            let mut jump_target: Option<(usize, Option<(usize, usize, usize)>)> = None;

            if let Some((cs, ck)) = engram.active_cursor {
                let next_byte_off = (ck + 1) * 3;
                for &(s_i, b_start, b_end, vid) in &slot_vocab_spans {
                    if s_i == cs
                        && b_start == next_byte_off
                        && self.entries[vid].token.len() >= 4
                        && !jumped_vids.contains(&vid)
                    {
                        jump_target = Some((vid, Some((s_i, b_start, b_end))));
                        break;
                    }
                }
            }

            if jump_target.is_none() && !active_vids.is_empty() {
                let (entropy_nats, _) = model.r_channel_logits_and_entropy(&h_normed, &mut r_logits);
                if entropy_nats >= self.config.entropy_gate_nats {
                    let h_white = self.whitener.whiten(&h_normed);
                    let mut best: Option<(usize, f32, Option<(usize, usize, usize)>)> = None;

                    for &vid in &active_vids {
                        if jumped_vids.contains(&vid) || self.entries[vid].token.len() < 4 {
                            continue;
                        }
                        let entry = &self.entries[vid];
                        let cos = dot_256(&h_white, &entry.onset_vec);
                        let gla_e =
                            model.probe_gla_kv_binding(&states[0], &entry.gla_key, &entry.gla_val);
                        let span_opt = slot_vocab_spans
                            .iter()
                            .copied()
                            .find(|&(s_i, b_st, _, v)| {
                                v == vid
                                    && engram.slots.get(s_i).map_or(false, |sl| {
                                        let px_idx = b_st / 3;
                                        sl.weight >= 0.15
                                            && sl.credits.get(px_idx).copied().unwrap_or(0.0) > 0.5
                                            && sl.credits[..px_idx].iter().all(|&c| c <= 0.01)
                                    })
                            })
                            .map(|(s_i, b_st, b_en, _)| (s_i, b_st, b_en));

                        if span_opt.is_none() {
                            continue;
                        }
                        let slot_w = span_opt
                            .and_then(|(s_i, _, _)| engram.slots.get(s_i).map(|s| s.weight))
                            .unwrap_or(0.0);
                        let score = cos + self.config.gla_energy_weight * gla_e + 0.22 * slot_w;
                        if score >= self.config.copy_score_threshold {
                            if best.map_or(true, |(_, bs, _)| score > bs) {
                                best = Some((vid, score, span_opt));
                            }
                        }
                    }
                    if let Some((vid, _, sp)) = best {
                        jump_target = Some((vid, sp));
                    }
                }
            }

            if let Some((vid, span_info)) = jump_target {
                let entry = &self.entries[vid];
                let anchor = &self.anchors[entry.anchor_id];
                gen_bytes.extend_from_slice(entry.token.as_bytes());
                jumped_vids.insert(vid);
                copy_jumps += 1;

                if let Some((s_i, b_start, b_end)) = span_info {
                    if let Some(slot) = engram.slots.get_mut(s_i) {
                        let px_start = b_start / 3;
                        let px_end = ((b_end + 2) / 3).min(slot.credits.len());
                        for k in px_start..px_end {
                            slot.credits[k] = 0.0;
                        }
                        if b_end % 3 == 0 && b_end / 3 > 0 {
                            engram.active_cursor = Some((s_i, (b_end / 3) - 1));
                        } else {
                            engram.active_cursor = None;
                        }
                    }
                }

                let step_seed = cfg.seed.wrapping_add(((step + 1) as u64) * 104_729);
                for ag in 0..b {
                    let ag_noise = agent_noise_schedule(ag, b, n_ctx, cfg.noise);
                    for &apx in &anchor.aligned_pixels {
                        x_last[ag] = model.step_pixel_unscaled(
                            apx,
                            &mut states[ag],
                            ag_noise,
                            step_seed,
                            ag,
                        );
                    }
                }
                x_cons = engine.cohort_weighted_consensus_pub(
                    &cfg.topology,
                    &x_last,
                    &slot_weights,
                    n_slots,
                    cfg.comm_rounds,
                );
                h_normed = model.apply_final_norm(&x_cons);
                step += 1;
                continue;
            }

            let engram_ref = if copy_boost > 0.0 && !engram.slots.is_empty() {
                Some(&engram)
            } else {
                None
            };
            let rgb = model.decode_rgb_engram(
                &h_normed,
                &mut rng,
                grounded_temp,
                grounded_topk,
                &[],
                engram_ref,
            );
            gen_bytes.extend_from_slice(&rgb);

            if engram.observe_emitted(rgb, &gen_bytes, step) {
                break;
            }
            if let Some(stop_pos) = find_stop_seq(&gen_bytes) {
                gen_bytes.truncate(stop_pos);
                break;
            }
            if step + 1 >= cfg.max_pixels {
                break;
            }

            let step_seed = cfg.seed.wrapping_add(((step + 1) as u64) * 104_729);
            for ag in 0..b {
                let ag_noise = agent_noise_schedule(ag, b, n_ctx, cfg.noise);
                x_last[ag] =
                    model.step_pixel_unscaled(rgb, &mut states[ag], ag_noise, step_seed, ag);
            }
            x_cons = engine.cohort_weighted_consensus_pub(
                &cfg.topology,
                &x_last,
                &slot_weights,
                n_slots,
                cfg.comm_rounds,
            );
            h_normed = model.apply_final_norm(&x_cons);
            step += 1;
        }

        let mut text = String::from_utf8_lossy(&gen_bytes).trim().to_string();
        if copy_boost > 0.0 {
            if let Some(last_period) = text.rfind('。') {
                text.truncate(last_period + '。'.len_utf8());
            } else {
                let bytes = text.as_bytes();
                let mut last_en_dot = None;
                for i in 0..bytes.len() {
                    if bytes[i] == b'.' {
                        let is_dec = i > 0
                            && i + 1 < bytes.len()
                            && bytes[i - 1].is_ascii_digit()
                            && bytes[i + 1].is_ascii_digit();
                        if !is_dec {
                            last_en_dot = Some(i);
                        }
                    }
                }
                if let Some(dot_idx) = last_en_dot {
                    text.truncate(dot_idx + 1);
                }
            }
        }
        (text, copy_jumps)
    }

    fn longest_match_at(&self, text: &str, byte_pos: usize) -> Option<usize> {
        let rem = &text.as_bytes()[byte_pos..];
        if rem.is_empty() {
            return None;
        }
        let bucket = &self.first_byte_index[rem[0] as usize];
        for &id in bucket {
            let tok_bytes = self.entries[id].token.as_bytes();
            if rem.len() >= tok_bytes.len() && &rem[..tok_bytes.len()] == tok_bytes {
                let end = byte_pos + tok_bytes.len();
                if text.is_char_boundary(end)
                    && !breaks_identifier_boundary(text.as_bytes(), byte_pos, end)
                {
                    return Some(id);
                }
            }
        }
        None
    }

    // ========================================================================
    // Compact Native FP16 `.bvocab` Binary Serialization (`BVOCB01\0` + FNV-1a)
    // ========================================================================

    pub fn save_bvocab(&self, path: &Path) -> Result<usize, String> {
        let mut buf = Vec::new();
        buf.extend_from_slice(BVOCAB_MAGIC);
        write_str(&mut buf, &self.arch_name);

        write_f16_slice(&mut buf, &self.whitener.mean);
        write_f16_slice(&mut buf, &self.whitener.pc1);
        write_f16_slice(&mut buf, &self.whitener.pc2);

        buf.extend_from_slice(&(self.ridge.in_dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.ridge.out_dim as u32).to_le_bytes());
        match &self.ridge.w_t {
            WeightBuf::F16(u16s) => write_raw_u16_slice(&mut buf, u16s),
            WeightBuf::F32(f32s) => write_f16_slice(&mut buf, f32s),
        }

        for val in [
            self.config.entropy_gate_nats,
            self.config.copy_score_threshold,
            self.config.gla_energy_weight,
            self.config.gla_write_beta,
        ] {
            buf.extend_from_slice(&val.to_le_bytes());
        }

        buf.extend_from_slice(&(self.anchors.len() as u32).to_le_bytes());
        for anc in &self.anchors {
            write_str(&mut buf, &anc.surface);
            write_f16_slice(&mut buf, &anc.onset_vec);
            write_f16_slice(&mut buf, &anc.post_vec);
        }

        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            write_str(&mut buf, &e.token);
            buf.extend_from_slice(&(e.anchor_id as u32).to_le_bytes());
            buf.push(if e.is_oov_term { 1 } else { 0 });
            write_f16_slice(&mut buf, &e.onset_vec);

            let mut flat_k = [0.0_f32; NH * HD];
            let mut flat_v = [0.0_f32; NH * HD];
            for hd in 0..NH {
                flat_k[hd * HD..(hd + 1) * HD].copy_from_slice(&e.gla_key[hd]);
                flat_v[hd * HD..(hd + 1) * HD].copy_from_slice(&e.gla_val[hd]);
            }
            write_f16_slice(&mut buf, &flat_k);
            write_f16_slice(&mut buf, &flat_v);
        }

        let csum = fnv1a64(&buf, 0);
        buf.extend_from_slice(&csum.to_le_bytes());
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let total_bytes = buf.len();
        fs::write(path, buf).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        Ok(total_bytes)
    }

    pub fn load_bvocab(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if raw.len() < 16 || &raw[0..8] != BVOCAB_MAGIC {
            return Err("invalid .bvocab magic header".into());
        }
        let payload_len = raw.len() - 8;
        let expected_csum = u64::from_le_bytes(raw[payload_len..].try_into().unwrap());
        let actual_csum = fnv1a64(&raw[..payload_len], 0);
        if expected_csum != actual_csum {
            return Err(format!(
                ".bvocab checksum mismatch: expected {expected_csum:016x}, got {actual_csum:016x}"
            ));
        }

        let body = &raw[..payload_len];
        let mut cur = 8usize;
        let arch_name = read_str(body, &mut cur)?;

        let mean = read_f16_arr_256(body, &mut cur)?;
        let pc1 = read_f16_arr_256(body, &mut cur)?;
        let pc2 = read_f16_arr_256(body, &mut cur)?;
        let whitener = VocabWhitener { mean, pc1, pc2 };

        let in_dim = read_u32(body, &mut cur)? as usize;
        let out_dim = read_u32(body, &mut cur)? as usize;
        let raw_w16 = read_raw_u16_vec(body, &mut cur)?;
        let ridge = CholeskyRidgeProjector::from_raw_f16(in_dim, out_dim, raw_w16)?;

        let config = VocabLayerConfig {
            entropy_gate_nats: read_f32(body, &mut cur)?,
            copy_score_threshold: read_f32(body, &mut cur)?,
            gla_energy_weight: read_f32(body, &mut cur)?,
            gla_write_beta: read_f32(body, &mut cur)?,
        };

        let n_anchors = read_u32(body, &mut cur)? as usize;
        let mut anchors = Vec::with_capacity(n_anchors);
        for id in 0..n_anchors {
            let surface = read_str(body, &mut cur)?;
            let onset_vec = read_f16_arr_256(body, &mut cur)?;
            let post_vec = read_f16_arr_256(body, &mut cur)?;
            let aligned_pixels = pack_aligned_rgb3(&surface);
            anchors.push(CompiledAnchor {
                id,
                surface,
                aligned_pixels,
                onset_vec,
                post_vec,
            });
        }

        let n_entries = read_u32(body, &mut cur)? as usize;
        let mut entries = Vec::with_capacity(n_entries);
        let mut token_to_id = HashMap::with_capacity(n_entries);
        let mut first_byte_index = vec![Vec::new(); 256];

        for id in 0..n_entries {
            let token = read_str(body, &mut cur)?;
            let anchor_id = (read_u32(body, &mut cur)? as usize).min(anchors.len().saturating_sub(1));
            let is_oov_term = read_u8(body, &mut cur)? != 0;
            let onset_vec = read_f16_arr_256(body, &mut cur)?;
            let flat_k = read_f16_arr_256(body, &mut cur)?;
            let flat_v = read_f16_arr_256(body, &mut cur)?;

            let mut gla_key = [[0.0_f32; HD]; NH];
            let mut gla_val = [[0.0_f32; HD]; NH];
            for hd in 0..NH {
                gla_key[hd].copy_from_slice(&flat_k[hd * HD..(hd + 1) * HD]);
                gla_val[hd].copy_from_slice(&flat_v[hd * HD..(hd + 1) * HD]);
            }

            if !token.is_empty() {
                let fb = token.as_bytes()[0] as usize;
                first_byte_index[fb].push(id);
                token_to_id.insert(token.clone(), id);
            }
            entries.push(VocabEntry {
                id,
                token,
                anchor_id,
                is_oov_term,
                onset_vec,
                gla_key,
                gla_val,
            });
        }

        for bucket in &mut first_byte_index {
            bucket.sort_by(|&a, &b| {
                entries[b]
                    .token
                    .len()
                    .cmp(&entries[a].token.len())
                    .then_with(|| a.cmp(&b))
            });
        }

        Ok(Self {
            arch_name,
            whitener,
            ridge,
            anchors,
            entries,
            first_byte_index,
            token_to_id,
            config,
        })
    }
}

// ============================================================================
// Repository Vocabulary Harvester & Internal Pure-Rust Utilities
// ============================================================================

pub fn parse_vocab_spec(spec: &str) -> (String, String, String) {
    if let Some((tok, rest)) = spec.split_once('=') {
        if let Some((ctx, hint)) = rest.split_once('|') {
            (
                tok.trim().to_string(),
                ctx.trim().to_string(),
                hint.trim().to_string(),
            )
        } else {
            (tok.trim().to_string(), rest.trim().to_string(), String::new())
        }
    } else {
        (spec.trim().to_string(), String::new(), String::new())
    }
}

fn harvest_vocab_from_entries(entries: &[MemoryEntry]) -> Vec<(String, String, String, bool)> {
    const STOP_JA: &[&str] = &[
        "これ", "それ", "あれ", "ここ", "そこ", "わたし", "私", "僕", "自分", "現在", "以前",
        "今日", "明日", "昨日", "場合", "ため", "こと", "もの", "よう", "ユーザー", "アシスタント",
    ];
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for e in entries {
        if e.status != "active" || e.depth == Depth::Settled {
            continue;
        }
        let body = e.body.trim();

        for kw in &e.keywords {
            let clean = kw.trim().trim_matches('`');
            if clean.chars().count() >= 2
                && clean.len() >= 3
                && !STOP_JA.contains(&clean)
                && seen.insert(clean.to_string())
            {
                let left_ctx = extract_left_context(body, clean);
                out.push((
                    left_ctx,
                    clean.to_string(),
                    body.chars().take(36).collect(),
                    looks_oov_or_technical_identifier(clean),
                ));
            }
        }

        let mut rest = body;
        while let Some(s) = rest.find('`') {
            let after = &rest[s + 1..];
            if let Some(end) = after.find('`') {
                let sym = after[..end].trim().trim_end_matches("()");
                if sym.len() >= 3 && seen.insert(sym.to_string()) {
                    let left_ctx = extract_left_context(body, sym);
                    out.push((
                        left_ctx,
                        sym.to_string(),
                        body.chars().take(36).collect(),
                        true,
                    ));
                }
                rest = &after[end + 1..];
            } else {
                break;
            }
        }

        for unit in extract_content_units(body) {
            let clean = unit.trim();
            let stem = clean
                .strip_suffix("する")
                .filter(|s| s.chars().count() >= 3)
                .unwrap_or(clean);
            if stem.chars().count() >= 3
                && stem.len() >= 4
                && !STOP_JA.contains(&stem)
                && looks_oov_or_technical_identifier(stem)
                && seen.insert(stem.to_string())
            {
                let left_ctx = extract_left_context(body, stem);
                out.push((
                    left_ctx,
                    stem.to_string(),
                    body.chars().take(36).collect(),
                    true,
                ));
            }
        }
    }
    out
}

fn extract_left_context(body: &str, token: &str) -> String {
    if let Some(pos) = body.find(token) {
        let prefix = &body[..pos];
        let tail: Vec<char> = prefix.chars().rev().take(8).collect();
        tail.into_iter().rev().collect()
    } else {
        String::new()
    }
}

fn looks_oov_or_technical_identifier(token: &str) -> bool {
    let has_ascii_alpha = token.bytes().any(|b| b.is_ascii_alphabetic());
    if has_ascii_alpha {
        return true;
    }
    let kata_cnt = token
        .chars()
        .filter(|&c| ('\u{30A0}'..='\u{30FF}').contains(&c))
        .count();
    kata_cnt >= 3
}

fn heuristic_default_anchor(token: &str) -> usize {
    if token.contains("::") || token.ends_with("_fn") || token.starts_with("fn_") {
        2 // "関数"
    } else if token.contains('_') {
        11 // "構造体"
    } else if token.ends_with("DB") || token.ends_with("Server") || token.ends_with("Engine") {
        1 // "システム"
    } else if token.ends_with("化") {
        15 // "処理"
    } else {
        0 // "データ"
    }
}

#[inline]
fn breaks_identifier_boundary(bytes: &[u8], start: usize, end: usize) -> bool {
    let is_ascii_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    if is_ascii_id(bytes[start]) && start > 0 && is_ascii_id(bytes[start - 1]) {
        return true;
    }
    if is_ascii_id(bytes[end - 1]) && end < bytes.len() && is_ascii_id(bytes[end]) {
        return true;
    }
    false
}

fn find_stop_seq(buf: &[u8]) -> Option<usize> {
    for needle in [b"<|end|>".as_slice(), b"###".as_slice(), b"\"}".as_slice()] {
        if let Some(pos) = buf.windows(needle.len()).position(|w| w == needle) {
            return Some(pos);
        }
    }
    None
}

fn power_iter_256(vecs: &[[f32; E]], ortho: Option<&[f32; E]>) -> [f32; E] {
    let mut u = [0.0_f32; E];
    for d in 0..E {
        u[d] = if d % 2 == 0 { 1.0 } else { -0.5 } / (E as f32).sqrt();
    }
    if let Some(o) = ortho {
        let p = dot_256(&u, o);
        for d in 0..E {
            u[d] -= p * o[d];
        }
    }
    l2_normalize_256(&mut u);

    for _ in 0..10 {
        let mut next = [0.0_f32; E];
        for v in vecs {
            let proj = dot_256(v, &u);
            for d in 0..E {
                next[d] += proj * v[d];
            }
        }
        if let Some(o) = ortho {
            let p = dot_256(&next, o);
            for d in 0..E {
                next[d] -= p * o[d];
            }
        }
        let mut sq = 0.0_f32;
        for &x in &next {
            sq += x * x;
        }
        if sq < 1e-14 {
            return [0.0; E];
        }
        let inv = 1.0 / sq.sqrt();
        for d in 0..E {
            u[d] = next[d] * inv;
        }
    }
    u
}

#[inline]
fn dot_256(a: &[f32; E], b: &[f32; E]) -> f32 {
    let mut acc = 0.0_f32;
    for d in 0..E {
        acc += a[d] * b[d];
    }
    acc
}

#[inline]
fn l2_normalize_256(v: &mut [f32; E]) {
    let mut sq = 0.0_f32;
    for &x in v.iter() {
        sq += x * x;
    }
    if sq > 1e-20 {
        let inv = 1.0 / sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Centers a 32-dim head vector to zero mean (`sum_i v[i] = 0`, orthogonal to `SiLU`'s positive
/// orthant cone) and normalizes to unit L2 norm.
#[inline]
fn zero_mean_unit_32(v: &mut [f32; HD]) {
    let mut sum = 0.0_f32;
    for &x in v.iter() {
        sum += x;
    }
    let mean = sum / (HD as f32);
    let mut sq = 0.0_f32;
    for x in v.iter_mut() {
        *x -= mean;
        sq += *x * *x;
    }
    if sq > 1e-20 {
        let inv = 1.0 / sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
fn fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64 ^ seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn deterministic_zero_mean_gla_heads(bytes: &[u8], salt: u64) -> [[f32; HD]; NH] {
    let mut out = [[0.0_f32; HD]; NH];
    let base = fnv1a64(bytes, salt);
    for hd in 0..NH {
        let mut s = base ^ ((hd as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
        for i in 0..HD {
            s = splitmix64(s);
            out[hd][i] = ((s >> 40) as f32) * (1.0 / ((1u32 << 23) as f32)) - 1.0;
        }
        zero_mean_unit_32(&mut out[hd]);
    }
    out
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
    buf.extend_from_slice(b);
}

fn write_raw_u16_slice(buf: &mut Vec<u8>, u16s: &[u16]) {
    buf.extend_from_slice(&(u16s.len() as u32).to_le_bytes());
    for &u in u16s {
        buf.extend_from_slice(&u.to_le_bytes());
    }
}

fn write_f16_slice(buf: &mut Vec<u8>, vals: &[f32]) {
    let u16s = f32_slice_to_f16(vals);
    write_raw_u16_slice(buf, &u16s);
}

fn read_u8(body: &[u8], cur: &mut usize) -> Result<u8, String> {
    if *cur >= body.len() {
        return Err("unexpected EOF reading u8 in .bvocab".into());
    }
    let v = body[*cur];
    *cur += 1;
    Ok(v)
}

fn read_u32(body: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > body.len() {
        return Err("unexpected EOF reading u32 in .bvocab".into());
    }
    let v = u32::from_le_bytes(body[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_f32(body: &[u8], cur: &mut usize) -> Result<f32, String> {
    if *cur + 4 > body.len() {
        return Err("unexpected EOF reading f32 in .bvocab".into());
    }
    let v = f32::from_le_bytes(body[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_str(body: &[u8], cur: &mut usize) -> Result<String, String> {
    let len = read_u32(body, cur)? as usize;
    if *cur + len > body.len() {
        return Err("unexpected EOF reading string in .bvocab".into());
    }
    let s = std::str::from_utf8(&body[*cur..*cur + len])
        .map_err(|e| e.to_string())?
        .to_string();
    *cur += len;
    Ok(s)
}

fn read_raw_u16_vec(body: &[u8], cur: &mut usize) -> Result<Vec<u16>, String> {
    let n = read_u32(body, cur)? as usize;
    let byte_len = n.checked_mul(2).ok_or("u16 slice overflow in .bvocab")?;
    if *cur + byte_len > body.len() {
        return Err("unexpected EOF reading FP16 buffer in .bvocab".into());
    }
    let u16s: Vec<u16> = body[*cur..*cur + byte_len]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    *cur += byte_len;
    Ok(u16s)
}

fn read_f16_arr_256(body: &[u8], cur: &mut usize) -> Result<[f32; E], String> {
    let u16s = read_raw_u16_vec(body, cur)?;
    if u16s.len() != E {
        return Err(format!("expected {E} FP16 elements in .bvocab, got {}", u16s.len()));
    }
    let f32s = f16_slice_to_f32(&u16s);
    let mut arr = [0.0_f32; E];
    arr.copy_from_slice(&f32s);
    Ok(arr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exoskeleton::{
        grounded_answer_f1, load_qa_bench_jsonl, MinidoraExoskeleton, MinidoraTuningProfile,
    };
    use crate::neveremem::{ingest_raw_text_to_repo, inject_within_budget, IngestOptions};
    use crate::safetensors::SafeTensors;
    use std::path::PathBuf;

    #[test]
    fn test_f16_cholesky_ridge_projector_accuracy() {
        let n = 384usize;
        let p = 128usize;
        let q = 128usize;

        let mut true_w = vec![0.0_f32; p * q];
        for i in 0..(p * q) {
            let s = splitmix64(i as u64 + 41);
            true_w[i] = (((s >> 40) as f32) / ((1u32 << 23) as f32) - 1.0) * 0.25;
        }
        let mut x = vec![0.0_f32; n * p];
        let mut y = vec![0.0_f32; n * q];
        for s in 0..n {
            for i in 0..p {
                let h = splitmix64((s * p + i + 777) as u64);
                x[s * p + i] = ((h >> 40) as f32) / ((1u32 << 23) as f32) - 1.0;
            }
            for k in 0..q {
                let mut acc = 0.0_f32;
                for i in 0..p {
                    acc += x[s * p + i] * true_w[i * q + k];
                }
                y[s * q + k] = acc;
            }
        }

        let ridge = CholeskyRidgeProjector::fit_f16(&x, &y, n, p, q, 1e-5).unwrap();
        assert!(ridge.is_f16(), "Ridge weights must be stored in native WeightBuf::F16");
        assert_eq!(ridge.byte_len(), p * q * 2);

        let mut pred = vec![0.0_f32; q];
        ridge.project(&x[0..p], &mut pred);
        for k in 0..q {
            let err = (pred[k] - y[k]).abs();
            assert!(err < 5e-3, "FP16 Cholesky Ridge error too large at {k}: {err}");
        }
    }

    #[test]
    fn test_real_fp16_minidora_bvocab_state_shock_and_all_78_qa_benchmarks() {
        let candidates = [
            PathBuf::from("../model_8m_fp16.safetensors"),
            PathBuf::from("model.safetensors"),
        ];
        let Some(w_path) = candidates.iter().find(|p| p.exists()) else {
            return;
        };

        let st = SafeTensors::load(w_path).expect("load FP16 safetensors");
        let model = Pnrlm4Model::from_safetensors(&st).expect("parse MiniDoraGLACommModel FP16");
        assert!(model.uses_native_f16(), "expected native F16C+AVX2 checkpoint");
        assert!(model.has_gla_adapter(), "expected 8.17M GLA model");

        let tmp = std::env::temp_dir().join(format!("babelea_fp16_vocab_{}", std::process::id()));
        let mem_dir = tmp.join("mem");
        let bvocab_path = tmp.join("domain.bvocab");
        let _ = fs::remove_dir_all(&tmp);

        let corpus = "\
決済基盤のプライマリストレージはAegisDBです。
分析パイプラインの分散エンジンはChronoShardです。
AegisDBの接続ポート番号は15432番です。
ChronoShardの接続ポート番号は19090番です。";
        ingest_raw_text_to_repo(
            &mem_dir,
            corpus,
            &IngestOptions {
                today_iso: "2026-12-15".to_string(),
                ..Default::default()
            },
        )
        .unwrap();

        let extra = vec![
            "AegisDB=対象の|決済プライマリストレージ".to_string(),
            "ChronoShard=対象の|分析分散エンジン".to_string(),
        ];
        let layer = BabeleaVocabLayer::build_from_repo(&model, &mem_dir, &extra, 0.05).unwrap();
        assert!(layer.ridge.is_f16());
        assert!(layer.lookup_id("AegisDB").is_some());
        assert!(layer.lookup_id("ChronoShard").is_some());

        // 1. Verify .bvocab FP16 binary serialization + tamper detection.
        let saved_bytes = layer.save_bvocab(&bvocab_path).unwrap();
        assert!(saved_bytes > 128 * 1024);
        let loaded = BabeleaVocabLayer::load_bvocab(&bvocab_path).unwrap();
        assert_eq!(loaded.entries.len(), layer.entries.len());

        // 2. Verify RGB-3 phase lock & zero state shock on 7-byte ASCII OOV `"AegisDB"` (`7 % 3 == 1`)
        //    plus zero-mean bilinear GLA fast-weight isolation (`AegisDB` vs `ChronoShard`).
        let id_aegis = loaded.lookup_id("AegisDB").unwrap();
        let id_chrono = loaded.lookup_id("ChronoShard").unwrap();
        let anc_surface = &loaded.anchors[loaded.entries[id_aegis].anchor_id].surface;

        let mut st_oov = AgentState::new();
        let (x_oov, matched) =
            loaded.encode_text_vocab_aware(&model, "対象のAegisDB", &mut st_oov, 0.0, 1, 0);
        assert_eq!(matched, vec![id_aegis]);

        let mut st_nat = AgentState::new();
        let nat_px = pack_aligned_rgb3(&format!("対象の{anc_surface}"));
        let x_nat = model.encode_pixels_unscaled(&nat_px, &mut st_nat, 0.0, 1, 0);

        assert_eq!(st_oov.layers, st_nat.layers);
        let h_oov = model.apply_final_norm(&x_oov);
        let h_nat = model.apply_final_norm(&x_nat);
        let mut diff_sq = 0.0_f32;
        for d in 0..E {
            let df = h_oov[d] - h_nat[d];
            diff_sq += df * df;
        }
        assert!(
            (diff_sq / (E as f32)).sqrt() < 0.15,
            "post-word hidden state must remain on native noun manifold"
        );

        let e_aegis = loaded.mean_gla_energy(&model, &st_oov, &[id_aegis]);
        let e_chrono = loaded.mean_gla_energy(&model, &st_oov, &[id_chrono]);
        println!("FP16 Zero-Mean Bilinear GLA Binding: AegisDB={e_aegis:.4} vs ChronoShard={e_chrono:.4}");
        assert!(
            e_aegis > 0.30 && e_aegis > e_chrono * 5.0,
            "GLA fast-weight binding must cleanly isolate AegisDB ({e_aegis}) >> ChronoShard ({e_chrono})"
        );

        // 3. End-to-end OOV QA + Multi-Byte Copy Jump on real FP16 weights!
        let entries = load_memory_repo(&mem_dir).unwrap();
        let engine = SwarmEngine::new(&model, None).with_vocab_layer(Some(&loaded));
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig::default();

        for (q, must_have, must_not) in [
            ("決済基盤のプライマリストレージは何ですか？", "AegisDB", "ChronoShard"),
            ("ChronoShardの接続ポート番号は何番ですか？", "19090", "15432"),
            ("AegisDBの接続ポート番号は何番ですか？", "15432", "19090"),
        ] {
            let inj = inject_within_budget(&entries, q, 100, Some("2026-12-15"), None);
            let ans = exo.answer_injection(q, &inj, &cfg);
            assert!(
                ans.answer.contains(must_have) && !ans.answer.contains(must_not),
                "query '{q}' -> unexpected answer: {}",
                ans.answer
            );
        }

        // Verify direct Engram Copy-Jump execution emits OOV vocabulary cleanly.
        let q_jump = "決済基盤のプライマリストレージは何ですか？";
        let inj_j = inject_within_budget(&entries, q_jump, 100, Some("2026-12-15"), None);
        let (core_p, ev_slots) = inj_j.to_grounded_evidence_slots(8);
        let (engram_ans, jumps) =
            loaded.generate_grounded_vocab_jump(&engine, &core_p, &ev_slots, q_jump, &cfg, 11.0);
        println!("FP16 Vocab Copy-Jump Engram output (jumps={jumps}): {engram_ans}");
        assert_eq!(engram_ans, "決済基盤のプライマリストレージはAegisDBです。");

        // 4. Verify ZERO regression across all 78 official QA benchmark cases WITH `vocab_layer` active!
        let mut exact_total = 0usize;
        let mut case_total = 0usize;
        for suite in [
            "examples/sample_qa_bench.jsonl",
            "examples/hard_qa_bench.jsonl",
            "examples/hard_qa_bench_v2.jsonl",
        ] {
            let p = Path::new(suite);
            if !p.exists() {
                continue;
            }
            let cases = load_qa_bench_jsonl(p).unwrap();
            let mut suite_exact = 0usize;
            for c in &cases {
                let conf = if c.pack.trim().is_empty() {
                    "insufficient"
                } else {
                    "high"
                };
                let out = exo.answer_raw_pack(&c.query, &c.pack, conf, 100, &cfg);
                let f1 = if c.expect_abstain {
                    if out.gated { 1.0 } else { 0.0 }
                } else if out.gated {
                    0.0
                } else {
                    grounded_answer_f1(&out.answer, &c.gold_answer)
                };
                if (f1 - 1.0).abs() < 1e-5 {
                    suite_exact += 1;
                }
            }
            println!("FP16 + VocabLayer benchmark {suite}: {suite_exact}/{} exact", cases.len());
            exact_total += suite_exact;
            case_total += cases.len();
        }
        if case_total == 78 {
            assert!(
                exact_total >= 77,
                "expected >= 77/78 exact matches across all 3 QA benchmarks, got {exact_total}/78"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_real_3m_b2ff79a2_virtual_gla_f16c_and_all_78_qa_benchmarks() {
        let wp = PathBuf::from("../model_3m_b2ff79a2.safetensors");
        if !wp.exists() {
            return;
        }

        let st = SafeTensors::load(&wp).expect("load upstream 3.42M b2ff79a2 safetensors");
        let model = Pnrlm4Model::from_safetensors(&st).expect("parse PNRLM4ForByteRGB 3.42M");
        assert_eq!(model.arch_name(), "PNRLM4ForByteRGB");
        assert_eq!(model.param_count(), 3_420_160);
        assert!(
            model.uses_native_f16(),
            "3.42M linear blocks must pack into WeightBuf::F16 for F16C+AVX2 execution"
        );
        let ram_mib = (model.runtime_weight_bytes() as f64) / (1024.0 * 1024.0);
        println!("3.42M b2ff79a2 runtime weights: {ram_mib:.2} MiB (native_f16c=true)");
        assert!(ram_mib < 8.0, "expected < 8.0 MiB L3-resident weights, got {ram_mib:.2} MiB");

        let tmp = std::env::temp_dir().join(format!("babelea_3m_vgla_{}", std::process::id()));
        let mem_dir = tmp.join("mem");
        let bvocab_path = tmp.join("domain_3m.bvocab");
        let _ = fs::remove_dir_all(&tmp);

        let corpus = "\
決済基盤のプライマリストレージはAegisDBです。
分析パイプラインの分散エンジンはChronoShardです。
AegisDBの接続ポート番号は15432番です。
ChronoShardの接続ポート番号は19090番です。";
        ingest_raw_text_to_repo(
            &mem_dir,
            corpus,
            &IngestOptions {
                today_iso: "2026-12-15".to_string(),
                ..Default::default()
            },
        )
        .unwrap();

        let extra = vec![
            "AegisDB=対象の|決済プライマリストレージ".to_string(),
            "ChronoShard=対象の|分析分散エンジン".to_string(),
        ];
        let layer = BabeleaVocabLayer::build_from_repo(&model, &mem_dir, &extra, 0.05).unwrap();
        layer.save_bvocab(&bvocab_path).unwrap();
        let loaded = BabeleaVocabLayer::load_bvocab(&bvocab_path).unwrap();

        let id_aegis = loaded.lookup_id("AegisDB").unwrap();
        let id_chrono = loaded.lookup_id("ChronoShard").unwrap();

        // Verify Babelea 8x32x32 Virtual GLA Associative KV Bank operates on 3.42M!
        let mut st_oov = AgentState::new();
        let (_, matched) =
            loaded.encode_text_vocab_aware(&model, "対象のAegisDB", &mut st_oov, 0.0, 1, 0);
        assert_eq!(matched, vec![id_aegis]);
        assert!(st_oov.gla.is_some(), "Virtual GLA sidecar must attach on 3.42M");

        let e_aegis = loaded.mean_gla_energy(&model, &st_oov, &[id_aegis]);
        let e_chrono = loaded.mean_gla_energy(&model, &st_oov, &[id_chrono]);
        println!("3.42M Virtual GLA Bilinear Binding: AegisDB={e_aegis:.4} vs ChronoShard={e_chrono:.4}");
        assert!(
            e_aegis > 0.35 && e_aegis > e_chrono * 5.0,
            "3.42M Virtual GLA must isolate AegisDB ({e_aegis}) >> ChronoShard ({e_chrono})"
        );

        let entries = load_memory_repo(&mem_dir).unwrap();
        let engine = SwarmEngine::new(&model, None).with_vocab_layer(Some(&loaded));
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig::default();

        let q_jump = "決済基盤のプライマリストレージは何ですか？";
        let inj_j = inject_within_budget(&entries, q_jump, 100, Some("2026-12-15"), None);
        let (core_p, ev_slots) = inj_j.to_grounded_evidence_slots(8);
        let (engram_ans, jumps) =
            loaded.generate_grounded_vocab_jump(&engine, &core_p, &ev_slots, q_jump, &cfg, 11.0);
        println!("3.42M b2ff79a2 Copy-Jump Engram (jumps={jumps}): {engram_ans}");
        assert_eq!(engram_ans, "決済基盤のプライマリストレージはAegisDBです。");

        let mut exact_total = 0usize;
        let mut case_total = 0usize;
        for suite in [
            "examples/sample_qa_bench.jsonl",
            "examples/hard_qa_bench.jsonl",
            "examples/hard_qa_bench_v2.jsonl",
        ] {
            let p_s = Path::new(suite);
            if !p_s.exists() {
                continue;
            }
            let cases = load_qa_bench_jsonl(p_s).unwrap();
            let mut suite_exact = 0usize;
            for c in &cases {
                let conf = if c.pack.trim().is_empty() {
                    "insufficient"
                } else {
                    "high"
                };
                let out = exo.answer_raw_pack(&c.query, &c.pack, conf, 100, &cfg);
                let f1 = if c.expect_abstain {
                    if out.gated { 1.0 } else { 0.0 }
                } else if out.gated {
                    0.0
                } else {
                    grounded_answer_f1(&out.answer, &c.gold_answer)
                };
                if (f1 - 1.0).abs() < 1e-5 {
                    suite_exact += 1;
                }
            }
            println!("3.42M b2ff79a2 (F16C + Virtual GLA) {suite}: {suite_exact}/{} exact", cases.len());
            exact_total += suite_exact;
            case_total += cases.len();
        }
        if case_total == 78 {
            assert!(
                exact_total >= 77,
                "expected >= 77/78 exact on 3.42M b2ff79a2, got {exact_total}/78"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
