//! Arbitrary-$N$ shared-weight Swarm execution (`N = 1 ..= ∞`) with linear-time $O(N \cdot E)$
//! attention-free mutual communication, balanced ragged tree reduction, explicit $D$-tier
//! hierarchies, `std::thread::scope` multi-threading, and size-invariant `RlConsensusMixer`.

use crate::engram::{build_aligned_assistant_prompt_for_model, pad_str_to_rgb_boundary, ByteEngramCursor};
use crate::pnrlm4::{
    decode_valid_utf8_prefix, pack_aligned_rgb3, pack_utf8_to_pixels, sigmoid, AgentState,
    Pnrlm4Model, XorShift64, E,
};
use crate::safetensors::SafeTensors;

pub const DEFAULT_TREE_FANOUT: usize = 8;

/// Defines how `N` shared-weight `minidora` instances organize and communicate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwarmTopology {
    /// Any integer `agents >= 1` reduced via a balanced multi-tier consensus tree of max `fanout`
    /// (`fanout == 0` runs single-tier flat `N`-way mutual communication).
    /// Even prime agent counts (e.g. `N = 17`, `N = 97`, `N = 100`) partition into balanced clusters
    /// (`17 -> [6, 6, 5] -> 3 -> 1`) with zero 1-agent orphans.
    AutoTree { agents: usize, fanout: usize },
    /// Explicit multi-tier hierarchy `[f_1, f_2, ..., f_D]` where total agents `N = Π f_k`
    /// (e.g. `[12, 5]` = 12 clusters of 5 agents = 60 agents; `[8, 8, 4]` = 256 agents).
    ExplicitTiers(Vec<usize>),
}

impl Default for SwarmTopology {
    fn default() -> Self {
        Self::AutoTree {
            agents: 8,
            fanout: DEFAULT_TREE_FANOUT,
        }
    }
}

impl SwarmTopology {
    /// Parses flexible topology descriptors:
    /// - `"single"` or `"1"` -> 1 agent
    /// - Any integer `"N"` (e.g. `"5"`, `"17"`, `"100"`, `"512"`) -> `AutoTree { agents: N, fanout: 8 }`
    /// - `"flat:N"` (e.g. `"flat:50"`) -> single-tier flat `N` agents (`fanout: 0`)
    /// - `"auto:N"` or `"auto:N:F"` (e.g. `"auto:100:10"`) -> `AutoTree { agents: N, fanout: F }`
    /// - Legacy aliases `"3/8"`, `"3x8"`, `"swarm-8"` -> 8 agents; `"3/8/8"`, `"3x8x8"`, `"swarm-64"` -> `[8, 8]`
    /// - Arbitrary explicit tiers `"AxB..."` or `"tiers:A/B/..."` (e.g. `"12x5"`, `"4x4x4"`, `"tiers:10/6"`)
    pub fn parse(spec: &str) -> Result<Self, String> {
        let s = spec.trim();
        if s.is_empty() {
            return Err("empty swarm topology spec".into());
        }
        match s {
            "single" => {
                return Ok(Self::AutoTree {
                    agents: 1,
                    fanout: DEFAULT_TREE_FANOUT,
                })
            }
            "3/8" | "3x8" | "swarm-8" => {
                return Ok(Self::AutoTree {
                    agents: 8,
                    fanout: DEFAULT_TREE_FANOUT,
                })
            }
            "3/8/8" | "3x8x8" | "swarm-64" => return Ok(Self::ExplicitTiers(vec![8, 8])),
            _ => {}
        }

        if let Some(rest) = s.strip_prefix("flat:") {
            let n = parse_pos_usize(rest, "flat agent count")?;
            return Ok(Self::AutoTree {
                agents: n,
                fanout: 0,
            });
        }

        if let Some(rest) = s.strip_prefix("auto:") {
            if let Some((n_str, f_str)) = rest.split_once(':') {
                let n = parse_pos_usize(n_str, "auto agent count")?;
                let f = f_str
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid fanout '{f_str}'"))?;
                return Ok(Self::AutoTree {
                    agents: n,
                    fanout: f,
                });
            }
            let n = parse_pos_usize(rest, "auto agent count")?;
            return Ok(Self::AutoTree {
                agents: n,
                fanout: DEFAULT_TREE_FANOUT,
            });
        }

        // Plain integer `N` -> arbitrary N-agent AutoTree
        if s.bytes().all(|b| b.is_ascii_digit()) {
            let n = parse_pos_usize(s, "agent count")?;
            return Ok(Self::AutoTree {
                agents: n,
                fanout: DEFAULT_TREE_FANOUT,
            });
        }

        // Explicit `tiers:A/B/C` or `3/A/B/...` or `AxBxC`
        let tier_body = if let Some(rest) = s.strip_prefix("tiers:") {
            rest
        } else if let Some(rest) = s.strip_prefix("3/") {
            rest
        } else {
            s
        };

        let sep = if tier_body.contains('x') {
            'x'
        } else if tier_body.contains('/') {
            '/'
        } else {
            return Err(format!(
                "unrecognized swarm spec '{s}' (use an integer N, flat:N, auto:N:F, AxBxC, or tiers:A/B)"
            ));
        };

        let mut factors = Vec::new();
        for part in tier_body.split(sep) {
            factors.push(parse_pos_usize(part, "tier factor")?);
        }
        if factors.is_empty() {
            return Err(format!("no tier factors in '{s}'"));
        }
        if factors.len() == 1 {
            return Ok(Self::AutoTree {
                agents: factors[0],
                fanout: DEFAULT_TREE_FANOUT,
            });
        }
        Ok(Self::ExplicitTiers(factors))
    }

    pub fn with_agents_and_fanout(agents: usize, fanout: usize) -> Result<Self, String> {
        if agents == 0 {
            return Err("agent count must be >= 1".into());
        }
        Ok(Self::AutoTree { agents, fanout })
    }

    pub fn num_agents(&self) -> usize {
        match self {
            Self::AutoTree { agents, .. } => (*agents).max(1),
            Self::ExplicitTiers(f) => f.iter().copied().product::<usize>().max(1),
        }
    }

    /// Number of top-level epistemic cohorts for distributing non-shared memory slots.
    /// - For `ExplicitTiers([c_top, ...])`, assigns 1 memory slot per top-level cluster `c_top`
    ///   (or across all `N` agents if there are more facts than clusters).
    /// - For `AutoTree { agents, .. }`, scales up to `agents` distinct non-shared slots!
    pub fn max_non_shared_slots(&self) -> usize {
        self.num_agents()
    }

    pub fn label(&self) -> String {
        match self {
            Self::AutoTree { agents: 1, .. } => "single(1)".to_string(),
            Self::AutoTree { agents, fanout: 0 } => format!("flat({agents})"),
            Self::AutoTree { agents, fanout } => format!("auto({agents},fanout={fanout})"),
            Self::ExplicitTiers(f) => {
                let joined = f.iter().map(usize::to_string).collect::<Vec<_>>().join("x");
                format!("tiers({joined}={})", self.num_agents())
            }
        }
    }
}

fn parse_pos_usize(s: &str, what: &str) -> Result<usize, String> {
    let v = s
        .trim()
        .parse::<usize>()
        .map_err(|_| format!("invalid {what} '{s}'"))?;
    if v == 0 {
        return Err(format!("{what} must be >= 1"));
    }
    Ok(v)
}

#[derive(Clone, Debug)]
pub struct SwarmConfig {
    pub topology: SwarmTopology,
    pub max_pixels: usize,
    pub temp: f32,
    pub topk: usize,
    /// Nucleus (top-p) mass; `1.0` disables the filter, matching upstream `summerAIO/minidora`
    /// (`b2ff79a`) `top_p`.
    pub top_p: f32,
    /// Repetition penalty over the last 24 generated bytes; `1.0` disables it.
    pub rep_penalty: f32,
    pub noise: f32,
    pub comm_rounds: usize,
    pub seed: u64,
    /// Worker-thread cap for swarm fan-out (`0` = one per available core).
    pub max_threads: usize,
}

impl Default for SwarmConfig {
    fn default() -> Self {
        Self {
            topology: SwarmTopology::default(),
            max_pixels: 64,
            temp: 0.30,
            topk: 20,
            top_p: 1.0,
            rep_penalty: 1.0,
            noise: 0.035,
            comm_rounds: 2,
            seed: 42,
            max_threads: 0,
        }
    }
}

impl SwarmConfig {
    /// `true` when the upstream `b2ff79a` nucleus/repetition sampler must drive decoding.
    #[inline]
    pub fn uses_nucleus_sampling(&self) -> bool {
        self.top_p < 1.0 || (self.rep_penalty - 1.0).abs() > 1e-4
    }

    /// Effective worker-thread count for `n_agents` agents: available cores capped by
    /// [`Self::max_threads`] (`0` = one per core, the default) and by the agent count itself.
    #[inline]
    pub fn thread_cap(&self, n_agents: usize) -> usize {
        let hw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let cap = if self.max_threads == 0 {
            32
        } else {
            self.max_threads.clamp(1, 32)
        };
        hw.min(n_agents.max(1)).min(cap).max(1)
    }
}

/// Size-invariant trainable RL / MARL consensus policy (`131,328` params).
/// Because parameters (`w_score`, `w_gate`, `w_msg`) operate per-vector against the group mean
/// field, a single trained mixer generalizes across **any** group size `M >= 1` and any tree depth.
#[derive(Clone, Debug)]
pub struct RlConsensusMixer {
    pub w_score: Vec<f32>, // (256,)
    pub w_gate: Vec<f32>,  // (256, 256)
    pub w_msg: Vec<f32>,   // (256, 256)
    pub temperature: f32,
}

impl RlConsensusMixer {
    #[inline]
    pub fn score_state(&self, x: &[f32; E]) -> f32 {
        let mut s = 0.0f32;
        for (w, v) in self.w_score.iter().zip(x.iter()) {
            s += w * v;
        }
        s
    }

    pub fn from_safetensors(st: &SafeTensors) -> Result<Self, String> {
        Ok(Self {
            w_score: st.require("w_score", &[E])?.to_vec(),
            w_gate: st.require("w_gate", &[E, E])?.to_vec(),
            w_msg: st.require("w_msg", &[E, E])?.to_vec(),
            temperature: 4.0,
        })
    }

    /// Fuses an arbitrary-length slice of agent hidden states (`M >= 1`) in $O(M \cdot E^2)$ time.
    pub fn fuse_slice(&self, group: &[[f32; E]], rounds: usize) -> [f32; E] {
        let m = group.len();
        if m == 0 {
            return [0.0; E];
        }
        if m == 1 {
            return group[0];
        }

        let mut cur: Vec<[f32; E]> = group.to_vec();
        let mut weights = vec![1.0f32 / (m as f32); m];
        let mut cent = vec![0.0f32; m];
        let mut raw_s = vec![0.0f32; m];

        for _ in 0..rounds.max(1) {
            linear_time_cosine_centrality(&cur, &mut cent);
            let mut max_s = f32::NEG_INFINITY;
            for i in 0..m {
                let mut pol_dot = 0.0f32;
                for (w, v) in self.w_score.iter().zip(cur[i].iter()) {
                    pol_dot += w * v;
                }
                raw_s[i] = self.temperature * cent[i] + pol_dot;
                if raw_s[i] > max_s {
                    max_s = raw_s[i];
                }
            }
            let mut w_sum = 0.0f32;
            for i in 0..m {
                weights[i] = (raw_s[i] - max_s).exp();
                w_sum += weights[i];
            }
            let inv_sum = 1.0 / w_sum.max(1e-6);
            for w in &mut weights {
                *w *= inv_sum;
            }

            let mut mean_field = [0.0f32; E];
            for i in 0..m {
                let wi = weights[i];
                for d in 0..E {
                    mean_field[d] += wi * cur[i][d];
                }
            }

            let mut msg_proj = [0.0f32; E];
            for (r, slot) in msg_proj.iter_mut().enumerate() {
                let row = &self.w_msg[r * E..(r + 1) * E];
                let mut acc = 0.0f32;
                for (rv, mv) in row.iter().zip(mean_field.iter()) {
                    acc += rv * mv;
                }
                *slot = acc.tanh();
            }

            for item in cur.iter_mut() {
                let mut diff = [0.0f32; E];
                for d in 0..E {
                    diff[d] = mean_field[d] - item[d];
                }
                for r in 0..E {
                    let row = &self.w_gate[r * E..(r + 1) * E];
                    let mut g_acc = 0.0f32;
                    for c in 0..E {
                        g_acc += row[c] * diff[c];
                    }
                    let gate = sigmoid(g_acc);
                    item[r] += 0.35 * gate * msg_proj[r];
                }
            }
        }

        let mut out = [0.0f32; E];
        for i in 0..m {
            let wi = weights[i];
            for d in 0..E {
                out[d] += wi * cur[i][d];
            }
        }
        out
    }
}

/// Zero-shot attention-free mutual communication for **any** slice length `M >= 1` in strictly
/// linear $O(M \cdot E)$ time per round.
pub fn zero_shot_fuse_slice(group: &[[f32; E]], rounds: usize) -> [f32; E] {
    let m = group.len();
    if m == 0 {
        return [0.0; E];
    }
    if m == 1 {
        return group[0];
    }

    let mut cur: Vec<[f32; E]> = group.to_vec();
    let mut weights = vec![1.0f32 / (m as f32); m];
    let mut cent = vec![0.0f32; m];

    for _ in 0..rounds.max(1) {
        linear_time_cosine_centrality(&cur, &mut cent);
        let mut max_c = f32::NEG_INFINITY;
        for &c in &cent {
            if c > max_c {
                max_c = c;
            }
        }
        let mut sum = 0.0f32;
        for i in 0..m {
            weights[i] = (4.0 * (cent[i] - max_c)).exp();
            sum += weights[i];
        }
        let inv_sum = 1.0 / sum.max(1e-6);
        for w in &mut weights {
            *w *= inv_sum;
        }

        let mut field = [0.0f32; E];
        for i in 0..m {
            let wi = weights[i];
            for d in 0..E {
                field[d] += wi * cur[i][d];
            }
        }
        for item in cur.iter_mut() {
            for d in 0..E {
                item[d] = 0.65 * item[d] + 0.35 * field[d];
            }
        }
    }

    let mut out = [0.0f32; E];
    for i in 0..m {
        let wi = weights[i];
        for d in 0..E {
            out[d] += wi * cur[i][d];
        }
    }
    out
}

/// Computes exact average pairwise cosine similarity $\frac{1}{M}\sum_{j=0}^{M-1} \langle u_i, u_j \rangle$
/// in $O(M \cdot E)$ linear time using the algebraic identity $\langle u_i, \frac{1}{M}\sum_j u_j \rangle$.
/// Fuses intra-cohort sibling `AgentState`s (`M` agents sharing the SAME fact slot under
/// distinct Xorshift32 noise trajectories) into a single denoised cohort `AgentState` and `x_last`.
pub fn fuse_cohort_states_and_hidden(
    x_slice: &[[f32; E]],
    state_slice: &[AgentState],
    rounds: usize,
    rl_mixer: Option<&RlConsensusMixer>,
) -> ([f32; E], AgentState) {
    let m = x_slice.len();
    if m == 0 {
        return ([0.0; E], AgentState::new());
    }
    if m == 1 {
        return (x_slice[0], state_slice[0].clone());
    }

    let fused_x = if let Some(rl) = rl_mixer {
        rl.fuse_slice(x_slice, rounds)
    } else {
        zero_shot_fuse_slice(x_slice, rounds)
    };

    let mut cent = vec![0.0f32; m];
    linear_time_cosine_centrality(x_slice, &mut cent);
    let mut max_c = f32::NEG_INFINITY;
    for &c in &cent {
        if c > max_c {
            max_c = c;
        }
    }
    let mut weights = vec![0.0f32; m];
    let mut sum = 0.0f32;
    for i in 0..m {
        weights[i] = (4.0 * (cent[i] - max_c)).exp();
        sum += weights[i];
    }
    let inv_sum = 1.0 / sum.max(1e-6);

    let mut fused_state = AgentState::new();
    for (i, st) in state_slice.iter().enumerate() {
        let w = weights[i] * inv_sum;
        fused_state.add_scaled(w, st);
    }
    (fused_x, fused_state)
}

pub fn linear_time_cosine_centrality(vecs: &[[f32; E]], out_cent: &mut [f32]) {
    let m = vecs.len();
    debug_assert_eq!(out_cent.len(), m);
    if m == 0 {
        return;
    }
    let inv_m = 1.0f32 / (m as f32);
    let mut mean_unit = [0.0f32; E];
    let mut inv_norms = vec![0.0f32; m];

    for (i, v) in vecs.iter().enumerate() {
        let mut norm_sq = 0.0f32;
        for &x in v.iter() {
            norm_sq += x * x;
        }
        let inv = 1.0 / (norm_sq.sqrt() + 1e-6);
        inv_norms[i] = inv;
        let scaled = inv * inv_m;
        for d in 0..E {
            mean_unit[d] += v[d] * scaled;
        }
    }

    for (i, v) in vecs.iter().enumerate() {
        let inv = inv_norms[i];
        let mut dot = 0.0f32;
        for d in 0..E {
            dot += (v[d] * inv) * mean_unit[d];
        }
        out_cent[i] = dot;
    }
}

/// Computes balanced contiguous cluster ranges `(start, end)` when reducing `n` items with max
/// group size `fanout`. E.g. `n = 17, fanout = 8` -> `[(0, 6), (6, 12), (12, 17)]` (sizes 6, 6, 5).
pub fn balanced_cluster_ranges(n: usize, fanout: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    if fanout == 0 || n <= fanout {
        return vec![(0, n)];
    }
    let num_groups = n.div_ceil(fanout);
    (0..num_groups)
        .map(|g| {
            let start = (g * n) / num_groups;
            let end = ((g + 1) * n) / num_groups;
            (start, end)
        })
        .collect()
}

pub struct SwarmEngine<'a> {
    pub model: &'a Pnrlm4Model,
    pub rl_mixer: Option<&'a RlConsensusMixer>,
    pub vocab_layer: Option<&'a crate::vocab_layer::BabeleaVocabLayer>,
}

impl<'a> SwarmEngine<'a> {
    pub fn new(model: &'a Pnrlm4Model, rl_mixer: Option<&'a RlConsensusMixer>) -> Self {
        Self {
            model,
            rl_mixer,
            vocab_layer: None,
        }
    }

    pub fn with_vocab_layer(
        mut self,
        vocab_layer: Option<&'a crate::vocab_layer::BabeleaVocabLayer>,
    ) -> Self {
        self.vocab_layer = vocab_layer;
        self
    }

    #[inline]
    pub fn fuse_slice(&self, group: &[[f32; E]], rounds: usize) -> [f32; E] {
        if let Some(rl) = self.rl_mixer {
            rl.fuse_slice(group, rounds)
        } else {
            zero_shot_fuse_slice(group, rounds)
        }
    }

    /// Reduces an arbitrary number of agent states `x_agents` (`N >= 1`) into a single consensus
    /// vector according to `topology`.
    pub fn consensus(
        &self,
        topology: &SwarmTopology,
        x_agents: &[[f32; E]],
        rounds: usize,
    ) -> [f32; E] {
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        self.consensus_into(topology, x_agents, rounds, &mut buf_a, &mut buf_b)
    }

    /// Reduces `x_agents` into a single consensus vector, reusing `buf_a` and `buf_b` as
    /// ping-pong scratch buffers to avoid per-step heap allocations.
    fn consensus_into(
        &self,
        topology: &SwarmTopology,
        x_agents: &[[f32; E]],
        rounds: usize,
        buf_a: &mut Vec<[f32; E]>,
        buf_b: &mut Vec<[f32; E]>,
    ) -> [f32; E] {
        if x_agents.is_empty() {
            return [0.0; E];
        }
        if x_agents.len() == 1 {
            return x_agents[0];
        }

        match topology {
            SwarmTopology::AutoTree { fanout, .. } => {
                if *fanout == 0 || x_agents.len() <= *fanout {
                    return self.fuse_slice(x_agents, rounds);
                }
                buf_a.clear();
                buf_a.extend_from_slice(x_agents);
                while buf_a.len() > 1 {
                    let ranges = balanced_cluster_ranges(buf_a.len(), *fanout);
                    if ranges.len() == 1 {
                        return self.fuse_slice(buf_a, rounds);
                    }
                    buf_b.clear();
                    for (start, end) in ranges {
                        buf_b.push(self.fuse_slice(&buf_a[start..end], rounds));
                    }
                    std::mem::swap(buf_a, buf_b);
                }
                buf_a[0]
            }
            SwarmTopology::ExplicitTiers(factors) => {
                // Bottom-up reduction from last factor to first factor:
                // e.g. factors = [12, 5] (60 agents): first fuse 12 groups of 5 -> 12 reps, then fuse 12 -> 1.
                buf_a.clear();
                buf_a.extend_from_slice(x_agents);
                for &group_size in factors.iter().rev() {
                    if buf_a.len() <= 1 {
                        break;
                    }
                    let gs = group_size.max(1);
                    if gs == 1 {
                        continue;
                    }
                    buf_b.clear();
                    for chunk in buf_a.chunks(gs) {
                        buf_b.push(self.fuse_slice(chunk, rounds));
                    }
                    std::mem::swap(buf_a, buf_b);
                }
                if buf_a.len() > 1 {
                    self.fuse_slice(buf_a, rounds)
                } else {
                    buf_a[0]
                }
            }
        }
    }

    /// Generates a response using **any** number of agents `N >= 1` (`cfg.topology.num_agents()`).
    /// Non-shared `private_contexts` are evenly partitioned across all `N` agents into balanced
    /// cohorts, with 1 deterministic anchor agent (`noise = 0.0`) per cohort and scaled stochastic
    /// exploration across sibling agents.
    ///
    /// Grounded QA generation combining arbitrary-N non-shared Swarm states with
    /// Cohort-Weighted Byte-RGB Engram Copy-Pointer (`copy_boost`) and numerically stable Softmax.
    pub fn generate_grounded(
        &self,
        core_premise: &str,
        evidence_slots: &[(String, bool)],
        query: &str,
        cfg: &SwarmConfig,
        copy_boost: f32,
    ) -> String {
        if let Some(vl) = self.vocab_layer {
            return vl
                .generate_grounded_vocab_jump(
                    self,
                    core_premise,
                    evidence_slots,
                    query,
                    cfg,
                    copy_boost,
                )
                .0;
        }
        let aligned_prompt = build_aligned_assistant_prompt_for_model(self.model, query);
        if cfg.max_pixels == 0 {
            return String::new();
        }
        if evidence_slots.is_empty() && core_premise.is_empty() {
            return self.generate_with_non_shared_contexts(&[], &aligned_prompt, cfg);
        }

        let private_contexts: Vec<String> = if evidence_slots.is_empty() {
            vec![core_premise.to_string()]
        } else {
            evidence_slots
                .iter()
                .map(|(txt, _)| {
                    let raw = if core_premise.is_empty() {
                        txt.clone()
                    } else {
                        format!("{core_premise}\n{txt}")
                    };
                    String::from_utf8_lossy(&pad_str_to_rgb_boundary(&raw)).into_owned()
                })
                .collect()
        };

        let b = cfg.topology.num_agents();
        let mut states = vec![AgentState::new(); b];
        let mut x_last = vec![[0.0f32; E]; b];
        let (prompt_pixels, _) = pack_utf8_to_pixels(aligned_prompt.as_bytes());
        let hw_threads = cfg.thread_cap(b);

        if b == 1 || hw_threads <= 1 {
            for ag in 0..b {
                init_single_agent(
                    self.model,
                    ag,
                    b,
                    &mut states[ag],
                    &private_contexts,
                    &prompt_pixels,
                    cfg.noise,
                    cfg.seed,
                    &mut x_last[ag],
                );
            }
        } else {
            let chunk_size = b.div_ceil(hw_threads);
            std::thread::scope(|s| {
                for (chunk_idx, (st_chunk, xl_chunk)) in states
                    .chunks_mut(chunk_size)
                    .zip(x_last.chunks_mut(chunk_size))
                    .enumerate()
                {
                    let base_ag = chunk_idx * chunk_size;
                    let model = self.model;
                    let p_px = &prompt_pixels;
                    let p_ctx = private_contexts.as_slice();
                    s.spawn(move || {
                        for (local_i, (st, xl)) in
                            st_chunk.iter_mut().zip(xl_chunk.iter_mut()).enumerate()
                        {
                            init_single_agent(
                                model,
                                base_ag + local_i,
                                b,
                                st,
                                p_ctx,
                                p_px,
                                cfg.noise,
                                cfg.seed,
                                xl,
                            );
                        }
                    });
                }
            });
        }

        let n_slots = evidence_slots.len();
        let rl_biases: Option<Vec<f32>> = self.rl_mixer.map(|rl| {
            let mut sums = vec![0.0f32; n_slots];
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

        let mut engram = ByteEngramCursor::build(
            self.model,
            query,
            evidence_slots,
            rl_biases.as_deref(),
            copy_boost,
        );
        let slot_weights = engram.slot_weights();
        let grounded_temp = cfg.temp.min(0.12);
        let grounded_topk = cfg.topk.min(8);

        let mut x_cons = self.cohort_weighted_consensus(
            &cfg.topology,
            &x_last,
            &slot_weights,
            n_slots,
            cfg.comm_rounds,
        );
        let mut h_normed = self.model.apply_final_norm(&x_cons);
        let mut rng = XorShift64::new(cfg.seed);
        let mut gen_bytes = Vec::with_capacity(cfg.max_pixels * 3);

        for step in 0..cfg.max_pixels {
            let engram_ref = if copy_boost > 0.0 && !engram.slots.is_empty() {
                Some(&engram)
            } else {
                None
            };
            let rgb = self.model.decode_rgb_engram(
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
            if let Some(stop_pos) = find_stop_sequence(&gen_bytes) {
                gen_bytes.truncate(stop_pos);
                break;
            }
            if step + 1 == cfg.max_pixels {
                break;
            }

            let step_seed = cfg.seed.wrapping_add(((step + 1) as u64) * 104_729);
            let n_ctx = private_contexts.len();
            if b == 1 || hw_threads <= 1 {
                for ag in 0..b {
                    let ag_noise = agent_noise_schedule(ag, b, n_ctx, cfg.noise);
                    x_last[ag] = self.model.step_pixel_unscaled(
                        rgb,
                        &mut states[ag],
                        ag_noise,
                        step_seed,
                        ag,
                    );
                }
            } else {
                let chunk_size = b.div_ceil(hw_threads);
                std::thread::scope(|s| {
                    for (chunk_idx, (st_chunk, xl_chunk)) in states
                        .chunks_mut(chunk_size)
                        .zip(x_last.chunks_mut(chunk_size))
                        .enumerate()
                    {
                        let base_ag = chunk_idx * chunk_size;
                        let model = self.model;
                        let base_noise = cfg.noise;
                        s.spawn(move || {
                            for (local_i, (st, xl)) in
                                st_chunk.iter_mut().zip(xl_chunk.iter_mut()).enumerate()
                            {
                                let ag = base_ag + local_i;
                                let ag_noise = agent_noise_schedule(ag, b, n_ctx, base_noise);
                                *xl = model.step_pixel_unscaled(rgb, st, ag_noise, step_seed, ag);
                            }
                        });
                    }
                });
            }

            x_cons = self.cohort_weighted_consensus(
                &cfg.topology,
                &x_last,
                &slot_weights,
                n_slots,
                cfg.comm_rounds,
            );
            h_normed = self.model.apply_final_norm(&x_cons);
        }

        finish_grounded_text(&gen_bytes, copy_boost)
    }

    /// Grounded QA generation with on-the-fly L1 (`crate::l1_cache`) recall injection.
    ///
    /// Mirrors [`Self::generate_grounded`], but keeps the Byte-RGB engram cursor live while
    /// decoding: after each emitted pixel it extracts `VocabTriggerId`s for the fresh pixel plus
    /// the UTF-8 tail, reads the current `L1CacheSnapshot` wait-free (no network round trip), and
    /// injects every hit straight into the cursor via `inject_hot_slot`, so recalled facts take
    /// part from the next sentence boundary on. A miss only queues a non-blocking
    /// `try_trigger_async`, so the decode loop never waits on the network.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_grounded_with_l1(
        &self,
        core_premise: &str,
        evidence_slots: &[(String, bool)],
        query: &str,
        cfg: &SwarmConfig,
        copy_boost: f32,
        source: Option<&dyn crate::receiver::KnowledgeSource>,
        active_domain: u16,
    ) -> String {
        let aligned_prompt = build_aligned_assistant_prompt_for_model(self.model, query);
        if cfg.max_pixels == 0 {
            return String::new();
        }
        if evidence_slots.is_empty() && core_premise.is_empty() && source.is_none() {
            return self.generate_with_non_shared_contexts(&[], &aligned_prompt, cfg);
        }

        let private_contexts: Vec<String> = if evidence_slots.is_empty() {
            if core_premise.is_empty() {
                Vec::new()
            } else {
                vec![core_premise.to_string()]
            }
        } else {
            evidence_slots
                .iter()
                .map(|(txt, _)| {
                    let raw = if core_premise.is_empty() {
                        txt.clone()
                    } else {
                        format!("{core_premise}\n{txt}")
                    };
                    String::from_utf8_lossy(&pad_str_to_rgb_boundary(&raw)).into_owned()
                })
                .collect()
        };

        let b = cfg.topology.num_agents();
        let mut states = vec![AgentState::new(); b];
        let mut x_last = vec![[0.0f32; E]; b];
        let (prompt_pixels, _) = pack_utf8_to_pixels(aligned_prompt.as_bytes());
        let hw_threads = cfg.thread_cap(b);

        if b == 1 || hw_threads <= 1 {
            for ag in 0..b {
                init_single_agent(
                    self.model,
                    ag,
                    b,
                    &mut states[ag],
                    &private_contexts,
                    &prompt_pixels,
                    cfg.noise,
                    cfg.seed,
                    &mut x_last[ag],
                );
            }
        } else {
            let chunk_size = b.div_ceil(hw_threads);
            std::thread::scope(|s| {
                for (chunk_idx, (st_chunk, xl_chunk)) in states
                    .chunks_mut(chunk_size)
                    .zip(x_last.chunks_mut(chunk_size))
                    .enumerate()
                {
                    let base_ag = chunk_idx * chunk_size;
                    let model = self.model;
                    let p_px = &prompt_pixels;
                    let p_ctx = private_contexts.as_slice();
                    s.spawn(move || {
                        for (local_i, (st, xl)) in
                            st_chunk.iter_mut().zip(xl_chunk.iter_mut()).enumerate()
                        {
                            init_single_agent(
                                model,
                                base_ag + local_i,
                                b,
                                st,
                                p_ctx,
                                p_px,
                                cfg.noise,
                                cfg.seed,
                                xl,
                            );
                        }
                    });
                }
            });
        }

        let n_slots = evidence_slots.len();
        let rl_biases: Option<Vec<f32>> = self.rl_mixer.map(|rl| {
            let mut sums = vec![0.0f32; n_slots];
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

        let mut engram = ByteEngramCursor::build(
            self.model,
            query,
            evidence_slots,
            rl_biases.as_deref(),
            copy_boost,
        );
        let grounded_temp = cfg.temp.min(0.12);
        let grounded_topk = cfg.topk.min(8);

        let mut x_cons = self.cohort_weighted_consensus(
            &cfg.topology,
            &x_last,
            &engram.slot_weights(),
            n_slots,
            cfg.comm_rounds,
        );
        let mut h_normed = self.model.apply_final_norm(&x_cons);
        let mut rng = XorShift64::new(cfg.seed);
        let mut gen_bytes = Vec::with_capacity(cfg.max_pixels * 3);

        // On-the-fly L1 recall state, reused across every decode step (zero allocation per step).
        let mut local_snap: Option<std::sync::Arc<crate::l1_cache::L1CacheSnapshot>> = None;
        let mut trig_buf: Vec<crate::net_proto::VocabTriggerId> = Vec::with_capacity(10);
        let mut hit_buf: Vec<usize> = Vec::with_capacity(8);
        let mut injected_texts: Vec<String> = Vec::with_capacity(16);

        for step in 0..cfg.max_pixels {
            let engram_ref = if copy_boost > 0.0 && !engram.slots.is_empty() {
                Some(&engram)
            } else {
                None
            };
            let rgb = self.model.decode_rgb_engram(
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

            // Hot-slot injection: wait-free L1 lookup, zero network RTT inside the decode loop.
            if let Some(src) = source {
                let mut cache = match local_snap.take() {
                    Some(arc) => arc,
                    None => src.current_snapshot(),
                };
                let snap = src.read_snapshot_wait_free(&mut cache);
                local_snap = Some(cache);
                crate::engram::extract_emitted_trigger_ids(rgb, &gen_bytes, &mut trig_buf);
                hit_buf.clear();
                snap.lookup_triggers(&trig_buf, Some(active_domain), &mut hit_buf);
                if hit_buf.is_empty() {
                    // Miss: queue the vocabulary trigger asynchronously and keep decoding.
                    src.try_trigger_async(&trig_buf, active_domain);
                } else {
                    let max_hits = hit_buf.len().min(4);
                    for (rank, &chunk_idx) in hit_buf.iter().take(max_hits).enumerate() {
                        let Some(meta) = snap.chunks.get(chunk_idx) else {
                            continue;
                        };
                        let text = snap.chunk_text(meta);
                        if text.trim().is_empty() || injected_texts.iter().any(|t| t == &text) {
                            continue;
                        }
                        let pixels: Vec<[u8; 3]> = snap.chunk_pixels(meta).to_vec();
                        if pixels.is_empty() {
                            continue;
                        }
                        let score_q16 = 65_535u32.saturating_sub((rank as u32) * 8_192) as u16;
                        if engram.inject_hot_slot(text.clone(), pixels, score_q16, true) {
                            injected_texts.push(text);
                        }
                    }
                }
            }

            if let Some(stop_pos) = find_stop_sequence(&gen_bytes) {
                gen_bytes.truncate(stop_pos);
                break;
            }
            if step + 1 == cfg.max_pixels {
                break;
            }

            let step_seed = cfg.seed.wrapping_add(((step + 1) as u64) * 104_729);
            let n_ctx = private_contexts.len();
            if b == 1 || hw_threads <= 1 {
                for ag in 0..b {
                    let ag_noise = agent_noise_schedule(ag, b, n_ctx, cfg.noise);
                    x_last[ag] = self.model.step_pixel_unscaled(
                        rgb,
                        &mut states[ag],
                        ag_noise,
                        step_seed,
                        ag,
                    );
                }
            } else {
                let chunk_size = b.div_ceil(hw_threads);
                std::thread::scope(|s| {
                    for (chunk_idx, (st_chunk, xl_chunk)) in states
                        .chunks_mut(chunk_size)
                        .zip(x_last.chunks_mut(chunk_size))
                        .enumerate()
                    {
                        let base_ag = chunk_idx * chunk_size;
                        let model = self.model;
                        let base_noise = cfg.noise;
                        s.spawn(move || {
                            for (local_i, (st, xl)) in
                                st_chunk.iter_mut().zip(xl_chunk.iter_mut()).enumerate()
                            {
                                let ag = base_ag + local_i;
                                let ag_noise = agent_noise_schedule(ag, b, n_ctx, base_noise);
                                *xl = model.step_pixel_unscaled(rgb, st, ag_noise, step_seed, ag);
                            }
                        });
                    }
                });
            }

            // Recompute slot priors so freshly injected L1 facts bias the next consensus step.
            x_cons = self.cohort_weighted_consensus(
                &cfg.topology,
                &x_last,
                &engram.slot_weights(),
                n_slots,
                cfg.comm_rounds,
            );
            h_normed = self.model.apply_final_norm(&x_cons);
        }

        finish_grounded_text(&gen_bytes, copy_boost)
    }

    pub(crate) fn cohort_weighted_consensus_pub(
        &self,
        topology: &SwarmTopology,
        x_agents: &[[f32; E]],
        slot_weights: &[f32],
        n_slots: usize,
        rounds: usize,
    ) -> [f32; E] {
        self.cohort_weighted_consensus(topology, x_agents, slot_weights, n_slots, rounds)
    }

    fn cohort_weighted_consensus(
        &self,
        topology: &SwarmTopology,
        x_agents: &[[f32; E]],
        slot_weights: &[f32],
        n_slots: usize,
        rounds: usize,
    ) -> [f32; E] {
        if slot_weights.is_empty() || n_slots == 0 || x_agents.len() <= 1 {
            return self.consensus(topology, x_agents, rounds);
        }
        let b = x_agents.len();
        let mut cent = vec![0.0f32; b];
        linear_time_cosine_centrality(x_agents, &mut cent);
        let mut raw_logits = vec![0.0f32; b];
        let mut max_logit = f32::NEG_INFINITY;
        for ag in 0..b {
            let rl_bonus = self
                .rl_mixer
                .map(|rl| rl.score_state(&x_agents[ag]).clamp(-10.0, 10.0) * 0.25)
                .unwrap_or(0.0);
            let lg = 3.0 * cent[ag] + rl_bonus;
            raw_logits[ag] = lg;
            if lg > max_logit {
                max_logit = lg;
            }
        }
        let mut w_sum = 0.0f32;
        let mut weights = vec![0.0f32; b];
        for ag in 0..b {
            let (sl, _, _) = assign_agent_cohort(ag, b, n_slots);
            let prior = slot_weights
                .get(sl)
                .copied()
                .unwrap_or(1.0 / (n_slots as f32));
            let w = (raw_logits[ag] - max_logit).exp() * (prior + 1e-3);
            weights[ag] = w;
            w_sum += w;
        }
        let inv = 1.0 / w_sum.max(1e-6);
        let mut out = [0.0f32; E];
        for ag in 0..b {
            let wi = weights[ag] * inv;
            for d in 0..E {
                out[d] += wi * x_agents[ag][d];
            }
        }
        out
    }

    pub fn generate_with_non_shared_contexts(
        &self,
        private_contexts: &[String],
        shared_prompt: &str,
        cfg: &SwarmConfig,
    ) -> String {
        if cfg.max_pixels == 0 {
            return String::new();
        }
        let b = cfg.topology.num_agents();
        let mut states = vec![AgentState::new(); b];
        let mut x_last = vec![[0.0f32; E]; b];

        let (prompt_pixels, remainder) = pack_utf8_to_pixels(shared_prompt.as_bytes());
        let hw_threads = cfg.thread_cap(b);

        let mut rng = XorShift64::new(cfg.seed);
        let mut gen_bytes = Vec::with_capacity(cfg.max_pixels * 3);
        let n_slots = private_contexts.len();
        let mut cons_buf_a = Vec::new();
        let mut cons_buf_b = Vec::new();
        let nucleus = cfg.uses_nucleus_sampling();

        if b == 1 || hw_threads <= 1 {
            for ag in 0..b {
                init_single_agent(
                    self.model,
                    ag,
                    b,
                    &mut states[ag],
                    private_contexts,
                    &prompt_pixels,
                    cfg.noise,
                    cfg.seed,
                    &mut x_last[ag],
                );
            }

            let mut x_cons = self.consensus_into(
                &cfg.topology,
                &x_last,
                cfg.comm_rounds,
                &mut cons_buf_a,
                &mut cons_buf_b,
            );
            let mut h_normed = self.model.apply_final_norm(&x_cons);

            for step in 0..cfg.max_pixels {
                let forced = if step == 0 { remainder } else { &[] };
                let recent_start = remainder.len().min(gen_bytes.len());
                let rgb = if nucleus {
                    self.model.decode_rgb_nucleus(
                        &h_normed,
                        &mut rng,
                        cfg.temp,
                        cfg.topk,
                        cfg.top_p,
                        cfg.rep_penalty,
                        forced,
                        &gen_bytes[recent_start..],
                    )
                } else {
                    self.model
                        .decode_rgb(&h_normed, &mut rng, cfg.temp, cfg.topk, forced)
                };
                gen_bytes.extend_from_slice(&rgb);

                if let Some(stop_pos) = find_stop_sequence(&gen_bytes[remainder.len()..]) {
                    gen_bytes.truncate(remainder.len() + stop_pos);
                    break;
                }
                if step + 1 == cfg.max_pixels {
                    break;
                }

                let step_seed = cfg.seed.wrapping_add(((step + 1) as u64) * 104_729);
                for ag in 0..b {
                    let ag_noise = agent_noise_schedule(ag, b, n_slots, cfg.noise);
                    x_last[ag] = self.model.step_pixel_unscaled(
                        rgb,
                        &mut states[ag],
                        ag_noise,
                        step_seed,
                        ag,
                    );
                }

                x_cons = self.consensus_into(
                    &cfg.topology,
                    &x_last,
                    cfg.comm_rounds,
                    &mut cons_buf_a,
                    &mut cons_buf_b,
                );
                h_normed = self.model.apply_final_norm(&x_cons);
            }
        } else {
            use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
            use std::sync::Barrier;

            struct SendMutPtr<T>(*mut T);
            // SAFETY: Workers only write to disjoint index offsets `base_ag..base_ag+len`
            // between `start_barrier` and `end_barrier`; the main thread only reads
            // `x_last` between `end_barrier` and `start_barrier`.
            unsafe impl<T> Sync for SendMutPtr<T> {}
            unsafe impl<T> Send for SendMutPtr<T> {}

            let chunk_size = b.div_ceil(hw_threads);
            let num_workers = b.div_ceil(chunk_size);
            let x_last_ptr = SendMutPtr(x_last.as_mut_ptr());
            let start_barrier = Barrier::new(num_workers + 1);
            let end_barrier = Barrier::new(num_workers + 1);
            let done = AtomicBool::new(false);
            let packed_rgb = AtomicU32::new(0);
            let step_seed_atomic = AtomicU64::new(0);

            std::thread::scope(|s| {
                for (chunk_idx, st_chunk) in states.chunks_mut(chunk_size).enumerate() {
                    let base_ag = chunk_idx * chunk_size;
                    let model = self.model;
                    let p_px = &prompt_pixels;
                    let base_noise = cfg.noise;
                    let seed = cfg.seed;
                    let xl_ptr = &x_last_ptr;
                    let start_b = &start_barrier;
                    let end_b = &end_barrier;
                    let done_flag = &done;
                    let rgb_atom = &packed_rgb;
                    let seed_atom = &step_seed_atomic;

                    s.spawn(move || {
                        // Phase 1: Initialize each agent in this chunk.
                        for (local_i, st) in st_chunk.iter_mut().enumerate() {
                            let ag = base_ag + local_i;
                            // SAFETY: `ag < b` is unique to this worker; main thread is blocked at `end_b`.
                            let xl_slot = unsafe { &mut *xl_ptr.0.add(ag) };
                            init_single_agent(
                                model,
                                ag,
                                b,
                                st,
                                private_contexts,
                                p_px,
                                base_noise,
                                seed,
                                xl_slot,
                            );
                        }
                        end_b.wait();

                        // Phase 2: Reusable worker loop for all pixel steps.
                        loop {
                            start_b.wait();
                            if done_flag.load(Ordering::Acquire) {
                                break;
                            }
                            let p = rgb_atom.load(Ordering::Acquire);
                            let rgb = [p as u8, (p >> 8) as u8, (p >> 16) as u8];
                            let step_seed = seed_atom.load(Ordering::Acquire);

                            for (local_i, st) in st_chunk.iter_mut().enumerate() {
                                let ag = base_ag + local_i;
                                let ag_noise = agent_noise_schedule(ag, b, n_slots, base_noise);
                                let out =
                                    model.step_pixel_unscaled(rgb, st, ag_noise, step_seed, ag);
                                // SAFETY: `ag < b` is unique to this worker; main thread is blocked at `end_b`.
                                unsafe {
                                    *xl_ptr.0.add(ag) = out;
                                }
                            }
                            end_b.wait();
                        }
                    });
                }

                // Wait for Phase 1 initialization to complete.
                end_barrier.wait();

                // SAFETY: All workers are blocked at `start_barrier`.
                let xl_slice = unsafe { std::slice::from_raw_parts(x_last_ptr.0, b) };
                let mut x_cons = self.consensus_into(
                    &cfg.topology,
                    xl_slice,
                    cfg.comm_rounds,
                    &mut cons_buf_a,
                    &mut cons_buf_b,
                );
                let mut h_normed = self.model.apply_final_norm(&x_cons);

                for step in 0..cfg.max_pixels {
                    let forced = if step == 0 { remainder } else { &[] };
                    let recent_start = remainder.len().min(gen_bytes.len());
                    let rgb = if nucleus {
                        self.model.decode_rgb_nucleus(
                            &h_normed,
                            &mut rng,
                            cfg.temp,
                            cfg.topk,
                            cfg.top_p,
                            cfg.rep_penalty,
                            forced,
                            &gen_bytes[recent_start..],
                        )
                    } else {
                        self.model
                            .decode_rgb(&h_normed, &mut rng, cfg.temp, cfg.topk, forced)
                    };
                    gen_bytes.extend_from_slice(&rgb);

                    if let Some(stop_pos) = find_stop_sequence(&gen_bytes[remainder.len()..]) {
                        gen_bytes.truncate(remainder.len() + stop_pos);
                        break;
                    }

                    let step_seed = cfg.seed.wrapping_add(((step + 1) as u64) * 104_729);
                    let p = (rgb[0] as u32) | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16);
                    packed_rgb.store(p, Ordering::Release);
                    step_seed_atomic.store(step_seed, Ordering::Release);

                    start_barrier.wait();
                    end_barrier.wait();

                    // SAFETY: All workers are blocked at `start_barrier`.
                    let xl_slice = unsafe { std::slice::from_raw_parts(x_last_ptr.0, b) };
                    x_cons = self.consensus_into(
                        &cfg.topology,
                        xl_slice,
                        cfg.comm_rounds,
                        &mut cons_buf_a,
                        &mut cons_buf_b,
                    );
                    h_normed = self.model.apply_final_norm(&x_cons);
                }

                done.store(true, Ordering::Release);
                start_barrier.wait();
            });
        }

        decode_valid_utf8_prefix(&gen_bytes[remainder.len()..])
            .trim()
            .to_string()
    }
}

/// Assigns agent `ag` in a swarm of size `total_agents` to a balanced non-shared slot index
/// `0..n_slots` plus its intra-cohort rank `rank_in_cohort`.
#[inline]
pub fn assign_agent_cohort(
    ag: usize,
    total_agents: usize,
    n_slots: usize,
) -> (usize, usize, usize) {
    if n_slots == 0 || total_agents == 0 {
        return (0, ag, total_agents.max(1));
    }
    if total_agents <= n_slots {
        // Each agent holds a distinct slot (slots were pre-merged down to `total_agents` buckets)
        return (ag % n_slots, 0, 1);
    }
    // Contiguous balanced cohort mapping so spatially adjacent agents belong to the same memory
    // cohort (aligning naturally with bottom-up tree reduction!)
    let slot = (ag * n_slots) / total_agents;
    let cohort_start = (slot * total_agents).div_ceil(n_slots);
    let next_start = ((slot + 1) * total_agents).div_ceil(n_slots).max(cohort_start + 1);
    let rank = ag.saturating_sub(cohort_start);
    let cohort_len = next_start - cohort_start;
    (slot, rank, cohort_len)
}

/// Schedules exploration noise across arbitrary `total_agents`:
/// - Single agent (`total_agents == 1`): `0.0`
/// - Multi-agent: rank 0 of each cohort runs `0.0` (deterministic anchor) when `cohort_len >= 2`,
///   while sibling ranks sweep smoothly from `0.6 * base_noise` to `1.4 * base_noise`.
#[inline]
pub fn agent_noise_schedule(
    ag: usize,
    total_agents: usize,
    n_slots: usize,
    base_noise: f32,
) -> f32 {
    if total_agents <= 1 || base_noise <= 0.0 {
        return 0.0;
    }
    let (_, rank, cohort_len) = assign_agent_cohort(ag, total_agents, n_slots.max(1));
    if cohort_len <= 1 {
        return base_noise;
    }
    if rank == 0 {
        return 0.0;
    }
    if cohort_len == 2 {
        return base_noise;
    }
    let frac = ((rank - 1) as f32) / ((cohort_len - 2) as f32);
    base_noise * (0.6 + 0.8 * frac)
}

#[allow(clippy::too_many_arguments)]
fn init_single_agent(
    model: &Pnrlm4Model,
    ag: usize,
    total_agents: usize,
    state: &mut AgentState,
    private_contexts: &[String],
    prompt_pixels: &[[u8; 3]],
    base_noise: f32,
    seed: u64,
    out_x_last: &mut [f32; E],
) {
    let n_slots = private_contexts.len();
    let ag_noise = agent_noise_schedule(ag, total_agents, n_slots, base_noise);

    if n_slots > 0 {
        let (slot, _, _) = assign_agent_cohort(ag, total_agents, n_slots);
        if !private_contexts[slot].is_empty() {
            let ctx_px = pack_aligned_rgb3(&private_contexts[slot]);
            model.encode_pixels_unscaled(&ctx_px, state, ag_noise * 0.5, seed.wrapping_add(17), ag);
        }
    }

    // When no private contexts exist, stagger initial window offset across agents to break symmetry
    let start_offset = if n_slots == 0 && ag > 0 && prompt_pixels.len() > 6 {
        let max_shift = (prompt_pixels.len() - 5).min(6);
        ag % (max_shift + 1)
    } else {
        0
    };

    *out_x_last = model.encode_pixels_unscaled(
        &prompt_pixels[start_offset..],
        state,
        ag_noise,
        seed.wrapping_add(313),
        ag,
    );
}

/// Decodes the emitted byte stream for a grounded answer.
///
/// `gen_bytes` can end mid-codepoint when `cfg.max_pixels` truncates generation, so the bytes are
/// decoded losslessly up to the last complete UTF-8 sequence: a fixed `--max-pixels` cutoff must
/// never surface as a trailing U+FFFD replacement character. `copy_boost > 0` additionally trims
/// the answer back to its last sentence terminator.
fn finish_grounded_text(gen_bytes: &[u8], copy_boost: f32) -> String {
    let mut text = decode_valid_utf8_prefix(gen_bytes).trim().to_string();
    // A `--max-pixels` cutoff can also leave a lone continuation byte (or a lead byte plus a
    // non-continuation byte) at the very tail; that surfaces as replacement characters, possibly
    // followed by whitespace. Drop both classes from the end so a truncated generation never
    // answers with a trailing U+FFFD.
    while text.ends_with(|c: char| c == '\u{FFFD}' || c.is_whitespace()) {
        text.pop();
    }
    if copy_boost <= 0.0 {
        return text;
    }
    if let Some(last_period) = text.rfind('。') {
        text.truncate(last_period + '。'.len_utf8());
        return text;
    }
    let bytes = text.as_bytes();
    let mut last_en_dot = None;
    for (i, &byte) in bytes.iter().enumerate() {
        if byte == b'.' {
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
    text
}
fn find_stop_sequence(buf: &[u8]) -> Option<usize> {
    for needle in [b"<|end|>".as_slice(), b"###".as_slice(), b"\"}".as_slice()] {
        if let Some(pos) = buf.windows(needle.len()).position(|w| w == needle) {
            return Some(pos);
        }
    }
    None
}
