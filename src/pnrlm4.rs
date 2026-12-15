//! Pure-Rust implementation of both frozen `summerAIO/minidora` architectures:
//! - **`PNRLM4ForByteRGB` (`3,420,160` params, 48 tensors)**: 4-layer Byte-RGB low-rank
//!   nonlinear recurrent encoder/decoder (`4 KiB` vector state per agent).
//! - **`MiniDoraGLACommModel` (`8,172,068` params, 131 tensors)**: Frozen 4-layer `PNRLM4`
//!   encoder (`nf`) + 4-layer **Causal Depthwise `Conv1d(k=7)` + 8-Head Gated Linear Attention
//!   (`GLA`, $S_t^{(h)} = \alpha_t^{(h)} S_{t-1}^{(h)} + k_t^{(h)} \otimes v_t^{(h)} \in \mathbb{R}^{32 \times 32}$) +
//!   SwiGLU (`256 -> 1024 -> 256`)** adapter + `CrossLayerCommRouter` (`156 KiB` exact $O(1)$
//!   recurrent state per agent, avoiding upstream Python's $O(T^2)$ full-window recomputation).

use crate::engram::ByteEngramCursor;
use crate::safetensors::{f16_to_f32, SafeTensors};

pub const E: usize = 256;
pub const MF: usize = 768;
pub const NL: usize = 4;
pub const NH: usize = 8;
pub const RK: usize = 4;
pub const HD: usize = 32;
pub const V: usize = 256;
pub const RMS_EPS: f32 = 1e-6;

pub const AF_MLP: usize = 1024;
pub const AF_CONV_K: usize = 7;
pub const AF_CONV_HIST: usize = AF_CONV_K - 1; // 6 lag slots
pub const LN_EPS: f32 = 1e-5;

/// Per-layer causal state for `_MiniDoraGLAAdapterBlock`:
/// - `conv_hist`: lag-aligned `h_{t-6} .. h_{t-1}` (`6 * 256 * 4 = 6,144` bytes)
/// - `s_mat`: 8-head `32 x 32` associative outer-product KV fast-weight matrix (`32,768` bytes)
#[derive(Clone, Debug)]
pub struct GlaLayerState {
    pub conv_hist: [[f32; E]; AF_CONV_HIST],
    pub s_mat: [[f32; HD * HD]; NH],
}

impl Default for GlaLayerState {
    fn default() -> Self {
        Self::new()
    }
}

impl GlaLayerState {
    pub fn new() -> Self {
        Self {
            conv_hist: [[0.0; E]; AF_CONV_HIST],
            s_mat: [[0.0; HD * HD]; NH],
        }
    }
}

/// Heap-allocated `152 KiB` causal recurrent state for the 4-layer `GLA + Conv1d` adapter.
#[derive(Clone, Debug)]
pub struct GlaAgentState {
    pub blocks: Vec<GlaLayerState>,
}

impl GlaAgentState {
    pub fn with_layers(n_layers: usize) -> Self {
        Self {
            blocks: (0..n_layers).map(|_| GlaLayerState::new()).collect(),
        }
    }
}

/// Private recurrent state for a single Swarm agent:
/// - `4 KiB` inline stack footprint (`layers` + `Option<Box<_>>`)
/// - Lazily allocates `152 KiB` `GlaAgentState` on the heap when running `8.17M` `MiniDoraGLACommModel`.
#[derive(Clone, Debug)]
pub struct AgentState {
    pub layers: [[f32; E]; NL],
    pub gla: Option<Box<GlaAgentState>>,
}

impl Default for AgentState {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentState {
    pub fn new() -> Self {
        Self {
            layers: [[0.0; E]; NL],
            gla: None,
        }
    }

    /// Linearly accumulates `weight * other` into `self` across both `PNRLM4` vector channels
    /// and (when present) lag-aligned `Conv1d` history + `GLA` associative KV matrices $S^{(h)}$.
    pub fn add_scaled(&mut self, weight: f32, other: &AgentState) {
        if weight == 0.0 {
            return;
        }
        for l in 0..NL {
            for d in 0..E {
                self.layers[l][d] += weight * other.layers[l][d];
            }
        }
        if let Some(ref og) = other.gla {
            let dst = self
                .gla
                .get_or_insert_with(|| Box::new(GlaAgentState::with_layers(og.blocks.len())));
            let n = dst.blocks.len().min(og.blocks.len());
            for l in 0..n {
                for lag in 0..AF_CONV_HIST {
                    for d in 0..E {
                        dst.blocks[l].conv_hist[lag][d] += weight * og.blocks[l].conv_hist[lag][d];
                    }
                }
                for hd in 0..NH {
                    for idx in 0..(HD * HD) {
                        dst.blocks[l].s_mat[hd][idx] += weight * og.blocks[l].s_mat[hd][idx];
                    }
                }
            }
        }
    }
}

/// Dual-band signature extracted from a frozen `Pnrlm4Model` pass without modifying weights.
#[derive(Clone, Debug)]
pub struct DualBandSignature {
    pub mean_traj: [f32; E],
    pub pixel_traj: Vec<[f32; E]>,
    pub slow_regs: Vec<f32>,
    pub final_state: AgentState,
    pub x_last: [f32; E],
}

/// Compact matrix storage supporting both `F32` (`4 B/elem`) and native `F16` (`2 B/elem`,
/// decoded on-the-fly in registers via x86_64 `F16C + AVX2 + FMA`).
#[derive(Clone, Debug)]
pub enum WeightBuf {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

impl WeightBuf {
    pub fn from_st(st: &SafeTensors, name: &str, shape: &[usize]) -> Result<Self, String> {
        if let Some(raw16) = st.get_raw_f16(name, shape)? {
            Ok(Self::F16(raw16.to_vec()))
        } else {
            let f32s = st.require(name, shape)?;
            Ok(Self::F16(crate::safetensors::f32_slice_to_f16(f32s)))
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::F16(v) => v.len() * 2,
        }
    }

    pub fn is_f16(&self) -> bool {
        matches!(self, Self::F16(_))
    }

    #[inline]
    pub fn matvec(&self, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        match self {
            Self::F32(w) => matvec(w, rows, cols, x, out),
            Self::F16(w16) => matvec_f16(w16, rows, cols, x, out),
        }
    }
}

#[derive(Debug)]
pub struct Pnrlm4Block {
    pub a: [f32; E],       // sigmoid(la)
    pub n1: [f32; E],      // RMSNorm 1
    pub n2: [f32; E],      // RMSNorm 2
    pub wi: WeightBuf,     // (256, 256) F16 or F32
    pub wo: WeightBuf,     // (256, 256) F16 or F32
    pub u_kern: Vec<f32>,  // (8, 4, 32)
    pub w_kern: Vec<f32>,  // (8, 4, 32)
    pub wgu: WeightBuf,    // (1536, 256) F16 or F32
    pub wd: WeightBuf,     // (256, 768) F16 or F32
}

#[derive(Debug)]
pub struct GlaAdapterBlock {
    pub norm_conv_w: [f32; E],
    pub norm_conv_b: [f32; E],
    pub conv_w: Vec<f32>, // (256, 7) flattened from (256, 1, 7)
    pub conv_b: [f32; E],
    pub conv_gate_w: WeightBuf, // (256, 256)
    pub conv_gate_b: [f32; E],

    pub norm_mix_w: [f32; E],
    pub norm_mix_b: [f32; E],
    pub qkvg_w: WeightBuf,      // (1024, 256)
    pub decay_proj_w: Vec<f32>, // (8, 256)
    pub decay_proj_b: [f32; NH],
    pub proj_w: WeightBuf, // (256, 256)

    pub norm_mlp_w: [f32; E],
    pub norm_mlp_b: [f32; E],
    pub w_gate_w: WeightBuf, // (1024, 256)
    pub w_gate_b: Vec<f32>,  // (1024)
    pub w_up_w: WeightBuf,   // (1024, 256)
    pub w_up_b: Vec<f32>,    // (1024)
    pub w_down_w: WeightBuf, // (256, 1024)
    pub w_down_b: [f32; E],
}

#[derive(Debug)]
pub struct GlaCommAdapter {
    pub blocks: Vec<GlaAdapterBlock>,
    pub router_logits: Vec<f32>,
    pub router_weights: Vec<f32>, // softmax(router_logits)
    pub router_norm_w: [f32; E],
    pub router_norm_b: [f32; E],
}

#[derive(Debug)]
pub struct Pnrlm4Model {
    pub e0: Vec<f32>, // (256, 256)
    pub e1: Vec<f32>, // (256, 256)
    pub e2: Vec<f32>, // (256, 256)
    pub blocks: [Pnrlm4Block; NL],
    pub nf: [f32; E],
    pub gla_adapter: Option<GlaCommAdapter>,
    pub cr: Vec<f32>, // (256, 256)
    pub cg: Vec<f32>, // (256, 256)
    pub wr: Vec<f32>, // (256, 256)
    pub br: [f32; V],
    pub wg: Vec<f32>, // (256, 256)
    pub bg: [f32; V],
    pub wb: Vec<f32>, // (256, 256)
    pub bb: [f32; V],
}

impl Pnrlm4Model {
    pub fn from_safetensors(st: &SafeTensors) -> Result<Self, String> {
        let e0 = st.require("e0", &[V, E])?.to_vec();
        let e1 = st.require("e1", &[V, E])?.to_vec();
        let e2 = st.require("e2", &[V, E])?.to_vec();
        let nf = to_arr_256(st.require("nf", &[E])?);
        let cr = st.require("cr", &[V, E])?.to_vec();
        let cg = st.require("cg", &[V, E])?.to_vec();
        let wr = st.require("wr", &[V, E])?.to_vec();
        let br = to_arr_256(st.require("br", &[V])?);
        let wg = st.require("wg", &[V, E])?.to_vec();
        let bg = to_arr_256(st.require("bg", &[V])?);
        let wb = st.require("wb", &[V, E])?.to_vec();
        let bb = to_arr_256(st.require("bb", &[V])?);

        let mut blocks_vec = Vec::with_capacity(NL);
        for l in 0..NL {
            let la = st.require(&format!("blks.{l}.la"), &[E])?;
            let mut a = [0.0f32; E];
            for d in 0..E {
                a[d] = sigmoid(la[d]);
            }
            blocks_vec.push(Pnrlm4Block {
                a,
                n1: to_arr_256(st.require(&format!("blks.{l}.n1"), &[E])?),
                n2: to_arr_256(st.require(&format!("blks.{l}.n2"), &[E])?),
                wi: WeightBuf::from_st(st, &format!("blks.{l}.wi"), &[E, E])?,
                wo: WeightBuf::from_st(st, &format!("blks.{l}.wo"), &[E, E])?,
                u_kern: st.require(&format!("blks.{l}.U"), &[NH, RK, HD])?.to_vec(),
                w_kern: st.require(&format!("blks.{l}.W"), &[NH, RK, HD])?.to_vec(),
                wgu: WeightBuf::from_st(st, &format!("blks.{l}.wgu"), &[2 * MF, E])?,
                wd: WeightBuf::from_st(st, &format!("blks.{l}.wd"), &[E, MF])?,
            });
        }
        let blocks: [Pnrlm4Block; NL] = blocks_vec
            .try_into()
            .map_err(|_| "failed to build 4 PNRLM4 blocks".to_string())?;

        // Auto-detect optional `MiniDoraGLACommModel` (`8.17M`, 131 tensors) adapter layers
        let gla_adapter = if st.tensors.contains_key("comm_router.layer_logits") {
            let mut n_af = 0usize;
            while st
                .tensors
                .contains_key(&format!("af_blocks.{n_af}.mixer.qkvg.weight"))
            {
                n_af += 1;
            }
            if n_af == 0 {
                return Err("comm_router present without af_blocks.* tensors".to_string());
            }
            let router_logits = st
                .require("comm_router.layer_logits", &[n_af])?
                .to_vec();
            let max_lg = router_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut router_weights: Vec<f32> =
                router_logits.iter().map(|&v| (v - max_lg).exp()).collect();
            let w_sum: f32 = router_weights.iter().sum();
            for w in &mut router_weights {
                *w /= w_sum.max(1e-9);
            }
            let router_norm_w = to_arr_256(st.require("comm_router.norm.weight", &[E])?);
            let router_norm_b = to_arr_256(st.require("comm_router.norm.bias", &[E])?);

            let mut af_blocks = Vec::with_capacity(n_af);
            for l in 0..n_af {
                let p = format!("af_blocks.{l}");
                let mut decay_proj_b = [0.0f32; NH];
                decay_proj_b.copy_from_slice(st.require(&format!("{p}.mixer.decay_proj.bias"), &[NH])?);
                af_blocks.push(GlaAdapterBlock {
                    norm_conv_w: to_arr_256(st.require(&format!("{p}.norm_conv.weight"), &[E])?),
                    norm_conv_b: to_arr_256(st.require(&format!("{p}.norm_conv.bias"), &[E])?),
                    conv_w: st
                        .require(&format!("{p}.conv.conv.weight"), &[E, 1, AF_CONV_K])?
                        .to_vec(),
                    conv_b: to_arr_256(st.require(&format!("{p}.conv.conv.bias"), &[E])?),
                    conv_gate_w: WeightBuf::from_st(st, &format!("{p}.conv_gate.weight"), &[E, E])?,
                    conv_gate_b: to_arr_256(st.require(&format!("{p}.conv_gate.bias"), &[E])?),
                    norm_mix_w: to_arr_256(st.require(&format!("{p}.norm_mix.weight"), &[E])?),
                    norm_mix_b: to_arr_256(st.require(&format!("{p}.norm_mix.bias"), &[E])?),
                    qkvg_w: WeightBuf::from_st(st, &format!("{p}.mixer.qkvg.weight"), &[4 * E, E])?,
                    decay_proj_w: st
                        .require(&format!("{p}.mixer.decay_proj.weight"), &[NH, E])?
                        .to_vec(),
                    decay_proj_b,
                    proj_w: WeightBuf::from_st(st, &format!("{p}.mixer.proj.weight"), &[E, E])?,
                    norm_mlp_w: to_arr_256(st.require(&format!("{p}.norm_mlp.weight"), &[E])?),
                    norm_mlp_b: to_arr_256(st.require(&format!("{p}.norm_mlp.bias"), &[E])?),
                    w_gate_w: WeightBuf::from_st(st, &format!("{p}.w_gate.weight"), &[AF_MLP, E])?,
                    w_gate_b: st
                        .require(&format!("{p}.w_gate.bias"), &[AF_MLP])?
                        .to_vec(),
                    w_up_w: WeightBuf::from_st(st, &format!("{p}.w_up.weight"), &[AF_MLP, E])?,
                    w_up_b: st
                        .require(&format!("{p}.w_up.bias"), &[AF_MLP])?
                        .to_vec(),
                    w_down_w: WeightBuf::from_st(st, &format!("{p}.w_down.weight"), &[E, AF_MLP])?,
                    w_down_b: to_arr_256(st.require(&format!("{p}.w_down.bias"), &[E])?),
                });
            }

            Some(GlaCommAdapter {
                blocks: af_blocks,
                router_logits,
                router_weights,
                router_norm_w,
                router_norm_b,
            })
        } else {
            None
        };

        Ok(Self {
            e0,
            e1,
            e2,
            blocks,
            nf,
            gla_adapter,
            cr,
            cg,
            wr,
            br,
            wg,
            bg,
            wb,
            bb,
        })
    }

    #[inline]
    pub fn has_gla_adapter(&self) -> bool {
        self.gla_adapter.is_some()
    }

    pub fn arch_name(&self) -> &'static str {
        if self.gla_adapter.is_some() {
            "MiniDoraGLACommModel"
        } else {
            "PNRLM4ForByteRGB"
        }
    }

    pub fn param_count(&self) -> usize {
        let base = 3_420_160usize;
        if let Some(ref gla) = self.gla_adapter {
            let per_af = E * 2 // norm_conv
                + E * AF_CONV_K + E // conv
                + E * E + E // conv_gate
                + E * 2 // norm_mix
                + 4 * E * E // qkvg
                + NH * E + NH // decay_proj
                + E * E // proj
                + E * 2 // norm_mlp
                + (AF_MLP * E + AF_MLP) * 2 // w_gate + w_up
                + E * AF_MLP + E; // w_down
            let router = gla.router_logits.len() + E * 2;
            base + gla.blocks.len() * per_af + router
        } else {
            base
        }
    }

    pub fn uses_native_f16(&self) -> bool {
        self.blocks[0].wi.is_f16()
            || self
                .gla_adapter
                .as_ref()
                .and_then(|g| g.blocks.first())
                .map_or(false, |b| b.qkvg_w.is_f16())
    }

    pub fn runtime_weight_bytes(&self) -> usize {
        let fixed_f32_elems = (V * E * 3) + E + (V * E * 5) + (V * 3);
        let mut base_bytes = fixed_f32_elems * 4;
        for blk in &self.blocks {
            base_bytes += (E * 3 + NH * RK * HD * 2) * 4;
            base_bytes += blk.wi.byte_len()
                + blk.wo.byte_len()
                + blk.wgu.byte_len()
                + blk.wd.byte_len();
        }
        if let Some(ref gla) = self.gla_adapter {
            let mut af_bytes = (gla.router_logits.len() + E * 2) * 4;
            for b in &gla.blocks {
                af_bytes += (E * 2 + E * AF_CONV_K + E + E + E * 2 + NH * E + NH + E * 2 + AF_MLP * 2 + E) * 4;
                af_bytes += b.conv_gate_w.byte_len()
                    + b.qkvg_w.byte_len()
                    + b.proj_w.byte_len()
                    + b.w_gate_w.byte_len()
                    + b.w_up_w.byte_len()
                    + b.w_down_w.byte_len();
            }
            base_bytes + af_bytes
        } else {
            base_bytes
        }
    }

    pub fn compute_null_probe_trajectory(&self, query_pixels: &[[u8; 3]]) -> Vec<[f32; E]> {
        let cap = query_pixels.len().min(12);
        let mut st_null = AgentState::new();
        let mut out = Vec::with_capacity(cap);
        for &px in &query_pixels[..cap] {
            let xn = self.step_pixel_unscaled(px, &mut st_null, 0.0, 1, 0);
            out.push(self.apply_final_norm(&xn));
        }
        out
    }

    pub fn probe_gla_associative_energy(
        &self,
        query_pixels: &[[u8; 3]],
        persistent_state: &AgentState,
    ) -> (f32, [f32; E]) {
        let null_traj = self.compute_null_probe_trajectory(query_pixels);
        self.probe_gla_associative_energy_with_null(query_pixels, &null_traj, persistent_state)
    }

    pub fn probe_gla_associative_energy_with_null(
        &self,
        query_pixels: &[[u8; 3]],
        null_traj: &[[f32; E]],
        persistent_state: &AgentState,
    ) -> (f32, [f32; E]) {
        let cap = query_pixels.len().min(null_traj.len()).min(12);
        if cap == 0 {
            return (0.0, [0.0; E]);
        }
        let probe_px = &query_pixels[..cap];
        let mut st_fork = persistent_state.clone();
        let mut base_only_st = AgentState {
            layers: persistent_state.layers,
            gla: None,
        };

        let mut gla_readout_energy = 0.0f32;
        let mut gla_probes = 0usize;
        let mut last_h_fork = [0.0f32; E];
        let mut shift_acc = 0.0f32;

        for (step_i, &px) in probe_px.iter().enumerate() {
            if let Some(ref persist_gla) = persistent_state.gla {
                if !persist_gla.blocks.is_empty() {
                    let x_base = self.forward_hidden_opts(
                        self.embed_pixel(px),
                        &mut base_only_st,
                        0.0,
                        1,
                        0,
                        true,
                        false,
                    );
                    let mut h0 = [0.0f32; E];
                    rms_norm_256(&x_base, &self.nf, &mut h0);
                    let mut q_full = [0.0f32; E];
                    if let Some(ref gla_cfg) = self.gla_adapter {
                        let b0 = &gla_cfg.blocks[0];
                        let mut ln_m = [0.0f32; E];
                        layer_norm_256(&h0, &b0.norm_mix_w, &b0.norm_mix_b, &mut ln_m);
                        let mut qkvg = [0.0f32; 4 * E];
                        b0.qkvg_w.matvec(4 * E, E, &ln_m, &mut qkvg);
                        for d in 0..E {
                            q_full[d] = silu(qkvg[d]);
                        }
                    } else {
                        for d in 0..E {
                            q_full[d] = silu(h0[d]);
                        }
                    }
                    let s_l0 = &persist_gla.blocks[0].s_mat;
                    for hd in 0..NH {
                        let off = hd * HD;
                        let q_h = &q_full[off..off + HD];
                        let mut out_sq = 0.0f32;
                        for j in 0..HD {
                            let mut acc = 0.0f32;
                            for i in 0..HD {
                                acc += q_h[i] * s_l0[hd][i * HD + j];
                            }
                            out_sq += acc * acc;
                        }
                        gla_readout_energy += (out_sq / (HD as f32)).sqrt();
                        gla_probes += 1;
                    }
                }
            }

            let xf = self.step_pixel_unscaled(px, &mut st_fork, 0.0, 1, 0);
            let hf = self.apply_final_norm(&xf);
            let hn = &null_traj[step_i];
            let mut d_sq = 0.0f32;
            for d in 0..E {
                let diff = hf[d] - hn[d];
                d_sq += diff * diff;
            }
            shift_acc += (d_sq / (E as f32)).sqrt();
            last_h_fork = hf;
        }

        let mean_shift = shift_acc / (cap as f32);
        let energy = if gla_probes > 0 {
            0.65 * (gla_readout_energy / (gla_probes as f32)) + 0.35 * mean_shift
        } else {
            mean_shift
        };
        (energy, last_h_fork)
    }

    pub fn state_bytes_per_agent(&self) -> usize {
        let base = NL * E * 4;
        if let Some(ref gla) = self.gla_adapter {
            base + gla.blocks.len() * (AF_CONV_HIST * E + NH * HD * HD) * 4
        } else {
            base
        }
    }

    /// Processes a single 3-byte pixel `(r, g, b)`, mutating `state` in place and returning
    /// the pre-final-norm hidden state (`pre-nf` for `3.42M`, or `pre-comm_router.norm` for `8.17M`).
    pub fn step_pixel_unscaled(
        &self,
        rgb: [u8; 3],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
    ) -> [f32; E] {
        self.forward_hidden_unscaled(self.embed_pixel(rgb), state, noise, seed, agent_id)
    }

    fn embed_pixel(&self, rgb: [u8; 3]) -> [f32; E] {
        let mut x = [0.0f32; E];
        let r_off = (rgb[0] as usize) * E;
        let g_off = (rgb[1] as usize) * E;
        let b_off = (rgb[2] as usize) * E;
        for d in 0..E {
            x[d] = self.e0[r_off + d] + self.e1[g_off + d] + self.e2[b_off + d];
        }
        x
    }

    /// Runs the recurrent stack starting from an embedding vector `x`.
    pub fn forward_hidden_unscaled(
        &self,
        x: [f32; E],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
    ) -> [f32; E] {
        self.forward_hidden(x, state, noise, seed, agent_id, true)
    }

    fn forward_hidden(
        &self,
        x: [f32; E],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
        output: bool,
    ) -> [f32; E] {
        self.forward_hidden_opts(x, state, noise, seed, agent_id, output, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hidden_opts(
        &self,
        mut x: [f32; E],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
        output: bool,
        run_gla: bool,
    ) -> [f32; E] {
        let has_gla = run_gla && self.gla_adapter.is_some();
        let mut normed = [0.0f32; E];
        let mut u = [0.0f32; E];
        let mut wo_out = [0.0f32; E];
        let mut gv = [0.0f32; 2 * MF];
        let mut swiglu = [0.0f32; MF];
        let mut mlp_out = [0.0f32; E];

        for (l_idx, blk) in self.blocks.iter().enumerate() {
            rms_norm_256(&x, &blk.n1, &mut normed);
            blk.wi.matvec(E, E, &normed, &mut u);

            let h = &mut state.layers[l_idx];
            let layer_seed = seed.wrapping_add((l_idx as u64) * 1009);

            for hd in 0..NH {
                let d_base = hd * HD;
                let k_base = hd * RK * HD;
                let mut q = [0.0f32; RK];
                for r in 0..RK {
                    let u_slice = &blk.u_kern[k_base + r * HD..k_base + (r + 1) * HD];
                    let mut acc = 0.0f32;
                    for ln in 0..HD {
                        acc += h[d_base + ln] * u_slice[ln];
                    }
                    q[r] = acc * 0.8;
                }
                for ln in 0..HD {
                    let d = d_base + ln;
                    let mut rec = u[d];
                    for r in 0..RK {
                        rec += q[r] * blk.w_kern[k_base + r * HD + ln];
                    }
                    let c = rec.tanh();
                    let z = if noise > 0.0 {
                        let idx = (agent_id * E + d) as u64;
                        let mut rg = ((layer_seed ^ idx.wrapping_mul(2_654_435_761)) as u32) | 1u32;
                        c + cuda_xorshift_noise(&mut rg) * noise
                    } else {
                        c
                    };
                    let ad = blk.a[d];
                    h[d] = ad * h[d] + (1.0 - ad) * z;
                }
            }

            // Intermediate prefill pixels can skip the last PNRLM4 block's tail ONLY when no
            // stateful GLA adapter sits downstream (`3.42M` mode).
            if l_idx == NL - 1 && !output && !has_gla {
                break;
            }

            blk.wo.matvec(E, E, h, &mut wo_out);
            for d in 0..E {
                x[d] += wo_out[d];
            }

            rms_norm_256(&x, &blk.n2, &mut normed);
            blk.wgu.matvec(2 * MF, E, &normed, &mut gv);
            for m in 0..MF {
                swiglu[m] = silu(gv[m]) * gv[MF + m];
            }
            blk.wd.matvec(E, MF, &swiglu, &mut mlp_out);
            for d in 0..E {
                x[d] += mlp_out[d];
            }
        }

        if !run_gla {
            return x;
        }
        let Some(ref gla) = self.gla_adapter else {
            return x;
        };

        // `MiniDoraGLACommModel`: apply `nf` RMSNorm first, then step 4 causal `Conv1d + GLA + SwiGLU`
        // blocks in O(1) time per pixel, returning the pre-`comm_router.norm` routed sum.
        let mut h_cur = [0.0f32; E];
        rms_norm_256(&x, &self.nf, &mut h_cur);

        let n_af = gla.blocks.len();
        let gla_state = state
            .gla
            .get_or_insert_with(|| Box::new(GlaAgentState::with_layers(n_af)));

        let mut routed = [0.0f32; E];
        let mut ln_buf = [0.0f32; E];
        let mut gate_256 = [0.0f32; E];
        let mut qkvg = [0.0f32; 4 * E];
        let mut decay_lg = [0.0f32; NH];
        let mut q_act = [0.0f32; E];
        let mut k_act = [0.0f32; E];
        let mut mix_out = [0.0f32; E];
        let mut proj_out = [0.0f32; E];
        let mut ffn_gate = [0.0f32; AF_MLP];
        let mut ffn_up = [0.0f32; AF_MLP];

        for (l_af, af_blk) in gla.blocks.iter().enumerate() {
            let st_l = &mut gla_state.blocks[l_af];

            // 1. LayerNorm + Causal Depthwise Conv1d(k=7) + Sigmoid Gate
            layer_norm_256(&h_cur, &af_blk.norm_conv_w, &af_blk.norm_conv_b, &mut ln_buf);
            af_blk.conv_gate_w.matvec(E, E, &ln_buf, &mut gate_256);
            for d in 0..E {
                let cw = &af_blk.conv_w[d * AF_CONV_K..(d + 1) * AF_CONV_K];
                let mut c_acc = af_blk.conv_b[d];
                for lag in 0..AF_CONV_HIST {
                    c_acc += st_l.conv_hist[lag][d] * cw[lag];
                }
                c_acc += ln_buf[d] * cw[AF_CONV_HIST];
                let g = sigmoid(gate_256[d] + af_blk.conv_gate_b[d]);
                h_cur[d] += c_acc * g;
            }
            st_l.conv_hist.copy_within(1..AF_CONV_HIST, 0);
            st_l.conv_hist[AF_CONV_HIST - 1] = ln_buf;

            // 2. LayerNorm + 8-Head Gated Linear Attention (Matrix KV Fast-Weight Update)
            layer_norm_256(&h_cur, &af_blk.norm_mix_w, &af_blk.norm_mix_b, &mut ln_buf);
            af_blk.qkvg_w.matvec(4 * E, E, &ln_buf, &mut qkvg);
            matvec(&af_blk.decay_proj_w, NH, E, &ln_buf, &mut decay_lg);

            for d in 0..E {
                q_act[d] = silu(qkvg[d]);
                k_act[d] = silu(qkvg[E + d]);
            }
            let v_slice = &qkvg[2 * E..3 * E];
            let g_slice = &qkvg[3 * E..4 * E];

            for hd in 0..NH {
                let alpha = sigmoid(decay_lg[hd] + af_blk.decay_proj_b[hd] + 2.0);
                let off = hd * HD;
                gla_head_step(
                    &mut st_l.s_mat[hd],
                    &q_act[off..off + HD],
                    &k_act[off..off + HD],
                    &v_slice[off..off + HD],
                    alpha,
                    &mut mix_out[off..off + HD],
                );
            }
            for d in 0..E {
                mix_out[d] *= silu(g_slice[d]);
            }
            af_blk.proj_w.matvec(E, E, &mix_out, &mut proj_out);
            for d in 0..E {
                h_cur[d] += proj_out[d];
            }

            // On intermediate prefill steps (`!output`), the final adapter block's stateless
            // SwiGLU FFN and `comm_router` output are never consumed by subsequent steps.
            if l_af + 1 == n_af && !output {
                break;
            }

            // 3. LayerNorm + SwiGLU FFN (256 -> 1024 -> 256)
            layer_norm_256(&h_cur, &af_blk.norm_mlp_w, &af_blk.norm_mlp_b, &mut ln_buf);
            af_blk.w_gate_w.matvec(AF_MLP, E, &ln_buf, &mut ffn_gate);
            af_blk.w_up_w.matvec(AF_MLP, E, &ln_buf, &mut ffn_up);
            for m in 0..AF_MLP {
                ffn_gate[m] = silu(ffn_gate[m] + af_blk.w_gate_b[m]) * (ffn_up[m] + af_blk.w_up_b[m]);
            }
            af_blk.w_down_w.matvec(E, AF_MLP, &ffn_gate, &mut proj_out);
            let rw = gla.router_weights[l_af];
            for d in 0..E {
                h_cur[d] += proj_out[d] + af_blk.w_down_b[d];
                if output {
                    routed[d] += rw * h_cur[d];
                }
            }
        }

        routed
    }

    /// Encodes a slice of 3-byte pixels sequentially, returning the last pre-final-norm vector.
    pub fn encode_pixels_unscaled(
        &self,
        pixels: &[[u8; 3]],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
    ) -> [f32; E] {
        let mut last = [0.0f32; E];
        for (step, &px) in pixels.iter().enumerate() {
            let step_seed = seed.wrapping_add((step as u64) * 7919);
            last = self.forward_hidden(
                self.embed_pixel(px),
                state,
                noise,
                step_seed,
                agent_id,
                step + 1 == pixels.len(),
            );
        }
        last
    }

    /// Returns `(layer_idx, dim_idx)` coordinates of long-horizon recurrent memory channels
    /// where learned decay `a = sigmoid(la) >= thresh` (25 dims on `summerAIO/minidora` at `0.95`).
    pub fn slow_channel_coords(&self, thresh: f32) -> Vec<(usize, usize)> {
        let mut coords = Vec::new();
        for (l, blk) in self.blocks.iter().enumerate() {
            for (d, &ad) in blk.a.iter().enumerate() {
                if ad >= thresh {
                    coords.push((l, d));
                }
            }
        }
        if coords.is_empty() {
            for (l, blk) in self.blocks.iter().enumerate() {
                let mut idx_a: Vec<(usize, f32)> = blk.a.iter().copied().enumerate().collect();
                idx_a.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
                for &(d, _) in idx_a.iter().take(4) {
                    coords.push((l, d));
                }
            }
        }
        coords
    }

    /// Extracts frozen `minidora`'s dual-band feature-extraction signature.
    pub fn extract_dual_band_signature(
        &self,
        pixels: &[[u8; 3]],
        slow_coords: &[(usize, usize)],
    ) -> DualBandSignature {
        let mut state = AgentState::new();
        let mut mean_traj = [0.0f32; E];
        let mut pixel_traj = Vec::with_capacity(pixels.len());
        let mut x_last = [0.0f32; E];

        if !pixels.is_empty() {
            let inv_len = 1.0f32 / (pixels.len() as f32);
            for &px in pixels {
                x_last = self.forward_hidden_opts(self.embed_pixel(px), &mut state, 0.0, 1, 0, true, false);
                let mut h_norm = [0.0f32; E];
                rms_norm_256(&x_last, &self.nf, &mut h_norm);
                for d in 0..E {
                    mean_traj[d] += h_norm[d] * inv_len;
                }
                l2_normalize_in_place(&mut h_norm);
                pixel_traj.push(h_norm);
            }
            l2_normalize_in_place(&mut mean_traj);
        }

        let mut slow_regs = Vec::with_capacity(slow_coords.len());
        for &(l, d) in slow_coords {
            slow_regs.push(state.layers[l][d]);
        }
        l2_normalize_slice_in_place(&mut slow_regs);

        DualBandSignature {
            mean_traj,
            pixel_traj,
            slow_regs,
            final_state: state,
            x_last,
        }
    }

    /// Evaluates exact sub-byte conditional log-probabilities `(log p(r), log p(g|r), log p(b|r,g))`.
    pub fn rgb_triple_log_probs(&self, h_normed: &[f32; E], rgb: [u8; 3]) -> [f32; 3] {
        let mut logits = [0.0f32; V];
        matvec_bias(&self.wr, V, E, h_normed, &self.br, &mut logits);
        let lp_r = log_softmax_at(&logits, rgb[0] as usize);

        let mut rh = [0.0f32; E];
        let r_off = (rgb[0] as usize) * E;
        for d in 0..E {
            rh[d] = h_normed[d] + self.cr[r_off + d];
        }
        matvec_bias(&self.wg, V, E, &rh, &self.bg, &mut logits);
        let lp_g = log_softmax_at(&logits, rgb[1] as usize);

        let mut rgh = [0.0f32; E];
        let g_off = (rgb[1] as usize) * E;
        for d in 0..E {
            rgh[d] = rh[d] + self.cg[g_off + d];
        }
        matvec_bias(&self.wb, V, E, &rgh, &self.bb, &mut logits);
        let lp_b = log_softmax_at(&logits, rgb[2] as usize);

        [lp_r, lp_g, lp_b]
    }

    /// Applies the architecture-appropriate final normalization before the Byte-RGB output heads:
    /// - `3.42M` (`PNRLM4ForByteRGB`): `RMSNorm(x, self.nf, 1e-6)`
    /// - `8.17M` (`MiniDoraGLACommModel`): `LayerNorm(x, comm_router.norm.weight, comm_router.norm.bias, 1e-5)`
    pub fn apply_final_norm(&self, x_unscaled: &[f32; E]) -> [f32; E] {
        let mut out = [0.0f32; E];
        if let Some(ref gla) = self.gla_adapter {
            layer_norm_256(x_unscaled, &gla.router_norm_w, &gla.router_norm_b, &mut out);
        } else {
            rms_norm_256(x_unscaled, &self.nf, &mut out);
        }
        out
    }

    /// Intra-pixel autoregressive sub-byte cascade (`r -> g -> b`) preventing UTF-8 boundary drift.
    pub fn decode_rgb(
        &self,
        h_normed: &[f32; E],
        rng: &mut XorShift64,
        temp: f32,
        topk: usize,
        forced_prefix: &[u8],
    ) -> [u8; 3] {
        let mut logits = [0.0f32; V];

        let r = if !forced_prefix.is_empty() {
            forced_prefix[0]
        } else {
            matvec_bias(&self.wr, V, E, h_normed, &self.br, &mut logits);
            sample_topk(&logits, rng, temp, topk)
        };

        let mut rh = [0.0f32; E];
        let r_off = (r as usize) * E;
        for d in 0..E {
            rh[d] = h_normed[d] + self.cr[r_off + d];
        }

        let g = if forced_prefix.len() >= 2 {
            forced_prefix[1]
        } else {
            matvec_bias(&self.wg, V, E, &rh, &self.bg, &mut logits);
            sample_topk(&logits, rng, temp, topk)
        };

        let mut rgh = [0.0f32; E];
        let g_off = (g as usize) * E;
        for d in 0..E {
            rgh[d] = rh[d] + self.cg[g_off + d];
        }
        matvec_bias(&self.wb, V, E, &rgh, &self.bb, &mut logits);
        let b = sample_topk(&logits, rng, temp, topk);

        [r, g, b]
    }

    /// Intra-pixel cascade (`r -> g -> b`) driven by the upstream `b2ff79a` `_sp` closure:
    /// [`sample_byte_nucleus`] with the passage's own `top_p` / `rep_penalty`.
    ///
    /// `recent_bytes` holds the already emitted bytes of the current generation; each byte of the
    /// pixel is appended to it before the next sub-byte is sampled, exactly like the reference
    /// implementation's `out[-24:]` window.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_rgb_nucleus(
        &self,
        h_normed: &[f32; E],
        rng: &mut XorShift64,
        temp: f32,
        topk: usize,
        top_p: f32,
        rep_penalty: f32,
        forced_prefix: &[u8],
        recent_bytes: &[u8],
    ) -> [u8; 3] {
        let mut logits = [0.0f32; V];
        let mut recent: Vec<u8> = Vec::with_capacity(recent_bytes.len() + 3);
        recent.extend_from_slice(recent_bytes);

        let r = if !forced_prefix.is_empty() {
            forced_prefix[0]
        } else {
            matvec_bias(&self.wr, V, E, h_normed, &self.br, &mut logits);
            sample_byte_nucleus(&logits, &recent, temp, topk, top_p, rep_penalty, rng)
        };
        recent.push(r);

        let mut rh = [0.0f32; E];
        let r_off = (r as usize) * E;
        for d in 0..E {
            rh[d] = h_normed[d] + self.cr[r_off + d];
        }

        let g = if forced_prefix.len() >= 2 {
            forced_prefix[1]
        } else {
            matvec_bias(&self.wg, V, E, &rh, &self.bg, &mut logits);
            sample_byte_nucleus(&logits, &recent, temp, topk, top_p, rep_penalty, rng)
        };
        recent.push(g);

        let mut rgh = [0.0f32; E];
        let g_off = (g as usize) * E;
        for d in 0..E {
            rgh[d] = rh[d] + self.cg[g_off + d];
        }
        matvec_bias(&self.wb, V, E, &rgh, &self.bb, &mut logits);
        let b = sample_byte_nucleus(&logits, &recent, temp, topk, top_p, rep_penalty, rng);

        [r, g, b]
    }

    /// Grounded Byte-RGB cascade decoder with optional MAX-pooled `ByteEngramCursor` pointer boosts.
    pub fn decode_rgb_engram(
        &self,
        h_normed: &[f32; E],
        rng: &mut XorShift64,
        temp: f32,
        topk: usize,
        forced_prefix: &[u8],
        engram: Option<&ByteEngramCursor>,
    ) -> [u8; 3] {
        let Some(eng) = engram else {
            return self.decode_rgb(h_normed, rng, temp, topk, forced_prefix);
        };
        let mut logits = [0.0f32; V];
        let mut boost = [0.0f32; V];
        let cands = if forced_prefix.is_empty() {
            eng.compute_r_boosts(&mut boost)
        } else {
            Vec::new()
        };

        let mask_ctrl = |lg: &mut [f32; V]| {
            for (b, v) in lg.iter_mut().enumerate().take(0x20) {
                if b != 0x0A && b != 0x09 {
                    *v = -1.0e9;
                }
            }
            lg[0x7F] = -1.0e9;
        };

        let r = if !forced_prefix.is_empty() {
            forced_prefix[0]
        } else {
            matvec_bias(&self.wr, V, E, h_normed, &self.br, &mut logits);
            for i in 0..V {
                logits[i] += boost[i];
            }
            mask_ctrl(&mut logits);
            sample_topk(&logits, rng, temp, topk)
        };

        let mut rh = [0.0f32; E];
        let r_off = (r as usize) * E;
        for d in 0..E {
            rh[d] = h_normed[d] + self.cr[r_off + d];
        }

        let g = if forced_prefix.len() >= 2 {
            forced_prefix[1]
        } else {
            matvec_bias(&self.wg, V, E, &rh, &self.bg, &mut logits);
            if !cands.is_empty() {
                ByteEngramCursor::compute_g_boosts(&cands, r, &mut boost);
                for i in 0..V {
                    logits[i] += boost[i];
                }
            }
            mask_ctrl(&mut logits);
            sample_topk(&logits, rng, temp, topk)
        };

        let mut rgh = [0.0f32; E];
        let g_off = (g as usize) * E;
        for d in 0..E {
            rgh[d] = rh[d] + self.cg[g_off + d];
        }
        matvec_bias(&self.wb, V, E, &rgh, &self.bb, &mut logits);
        if !cands.is_empty() {
            ByteEngramCursor::compute_b_boosts(&cands, r, g, &mut boost);
            for i in 0..V {
                logits[i] += boost[i];
            }
        }
        mask_ctrl(&mut logits);
        let b = sample_topk(&logits, rng, temp, topk);
        [r, g, b]
    }

    /// Computes masked R-channel byte logits, numerically stable Shannon entropy (in nats),
    /// and the top-1 lead byte `r` from final-normed hidden state `h_normed`.
    pub fn r_channel_logits_and_entropy(
        &self,
        h_normed: &[f32; E],
        out_logits: &mut [f32; V],
    ) -> (f32, u8) {
        matvec_bias(&self.wr, V, E, h_normed, &self.br, out_logits);
        for (b, v) in out_logits.iter_mut().enumerate().take(0x20) {
            if b != 0x0A && b != 0x09 {
                *v = -1.0e9;
            }
        }
        out_logits[0x7F] = -1.0e9;

        let mut max_v = f32::NEG_INFINITY;
        let mut best_b = 0usize;
        for (i, &v) in out_logits.iter().enumerate() {
            if v > max_v {
                max_v = v;
                best_b = i;
            }
        }
        let mut sum = 0.0f32;
        let mut probs = [0.0f32; V];
        for i in 0..V {
            let e = (out_logits[i] - max_v).exp();
            probs[i] = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-12);
        let mut ent = 0.0f32;
        for p in &mut probs {
            *p *= inv;
            if *p > 1e-12 {
                ent -= *p * p.ln();
            }
        }
        (ent, best_b as u8)
    }

    /// Extracts unit-normalized 8-head `32`-dim `(k_act, v_act)` vectors across **both**
    /// architectures:
    /// - `8.17M` (`MiniDoraGLACommModel`): Layer-0 `qkvg_w` projection (`F16C + AVX2`).
    /// - `3.42M` (`PNRLM4ForByteRGB`): Native 8-head `32`-dim `SiLU(RMSNorm(x))` & top recurrent state.
    pub fn extract_native_gla_kv_profile(
        &self,
        pixels: &[[u8; 3]],
    ) -> Option<([[f32; HD]; NH], [[f32; HD]; NH])> {
        if pixels.is_empty() {
            return None;
        }
        let mut base_st = AgentState::new();
        let mut k_acc = [[0.0f32; HD]; NH];
        let mut v_acc = [[0.0f32; HD]; NH];

        if let Some(b0) = self.gla_adapter.as_ref().and_then(|g| g.blocks.first()) {
            for &px in pixels.iter().take(16) {
                let x_base = self.forward_hidden_opts(
                    self.embed_pixel(px),
                    &mut base_st,
                    0.0,
                    1,
                    0,
                    true,
                    false,
                );
                let mut h0 = [0.0f32; E];
                rms_norm_256(&x_base, &self.nf, &mut h0);
                let mut ln_m = [0.0f32; E];
                layer_norm_256(&h0, &b0.norm_mix_w, &b0.norm_mix_b, &mut ln_m);
                let mut qkvg = [0.0f32; 4 * E];
                b0.qkvg_w.matvec(4 * E, E, &ln_m, &mut qkvg);

                for hd in 0..NH {
                    let off = hd * HD;
                    for i in 0..HD {
                        k_acc[hd][i] += silu(qkvg[E + off + i]);
                        v_acc[hd][i] += qkvg[2 * E + off + i];
                    }
                }
            }
        } else {
            for &px in pixels.iter().take(16) {
                let x_base = self.forward_hidden_opts(
                    self.embed_pixel(px),
                    &mut base_st,
                    0.0,
                    1,
                    0,
                    true,
                    false,
                );
                let mut h0 = [0.0f32; E];
                rms_norm_256(&x_base, &self.nf, &mut h0);
                for hd in 0..NH {
                    let off = hd * HD;
                    for i in 0..HD {
                        k_acc[hd][i] += silu(h0[off + i]);
                        v_acc[hd][i] += base_st.layers[NL - 1][off + i];
                    }
                }
            }
        }

        for hd in 0..NH {
            l2_normalize_slice_in_place(&mut k_acc[hd]);
            l2_normalize_slice_in_place(&mut v_acc[hd]);
        }
        Some((k_acc, v_acc))
    }

    /// Directly injects an associative outer product `beta * k_h * v_h^T` into `state.gla`'s
    /// 8-head `32x32` fast-weight matrices:
    /// - On `8.17M` (`MiniDoraGLACommModel`), populates all `n_af` GLA adapter layers.
    /// - On `3.42M` (`PNRLM4ForByteRGB`), lazily attaches a zero-parameter 1-block (`32 KiB`)
    ///   **Babelea Virtual GLA Associative KV Bank** without altering frozen `PNRLM4` forward math.
    pub fn inject_gla_kv_outer_product(
        &self,
        state: &mut AgentState,
        key: &[[f32; HD]; NH],
        val: &[[f32; HD]; NH],
        beta: f32,
    ) {
        if beta == 0.0 {
            return;
        }
        let n_af = self
            .gla_adapter
            .as_ref()
            .map_or(1, |g| g.blocks.len().max(1));
        let dst = state
            .gla
            .get_or_insert_with(|| Box::new(GlaAgentState::with_layers(n_af)));
        for blk_st in dst.blocks.iter_mut().take(n_af) {
            for hd in 0..NH {
                let s_head = &mut blk_st.s_mat[hd];
                for i in 0..HD {
                    let ki = beta * key[hd][i];
                    let row_off = i * HD;
                    for j in 0..HD {
                        s_head[row_off + j] += ki * val[hd][j];
                    }
                }
            }
        }
    }

    /// Accumulates a causal Virtual GLA outer-product trace into `state.gla` when running on
    /// `3.42M` (`PNRLM4ForByteRGB`), enabling `.bswarm` specialist GLA readout probing on `3.42M`.
    pub fn accumulate_virtual_gla_trace(&self, pixels: &[[u8; 3]], state: &mut AgentState) {
        if self.gla_adapter.is_some() || pixels.is_empty() {
            return;
        }
        if let Some((k_prof, v_prof)) = self.extract_native_gla_kv_profile(pixels) {
            let dst = state
                .gla
                .get_or_insert_with(|| Box::new(GlaAgentState::with_layers(1)));
            let s_mats = &mut dst.blocks[0].s_mat;
            for hd in 0..NH {
                for i in 0..HD {
                    let ki = 0.40 * k_prof[hd][i];
                    let row_off = i * HD;
                    for j in 0..HD {
                        s_mats[hd][row_off + j] =
                            0.985 * s_mats[hd][row_off + j] + ki * v_prof[hd][j];
                    }
                }
            }
        }
    }

    /// Probes read-only bilinear GLA associative binding `<k_h^T S_h, v_h>` across **both**
    /// `8.17M` native GLA states and `3.42M` Babelea Virtual GLA Sidecar states.
    pub fn probe_gla_kv_binding(
        &self,
        state: &AgentState,
        key: &[[f32; HD]; NH],
        val: &[[f32; HD]; NH],
    ) -> f32 {
        let Some(ref st_gla) = state.gla else {
            return 0.0;
        };
        let n_af = self
            .gla_adapter
            .as_ref()
            .map_or(st_gla.blocks.len(), |g| g.blocks.len().min(st_gla.blocks.len()));
        if n_af == 0 {
            return 0.0;
        }
        let mut weighted_sum = 0.0f32;
        let mut w_total = 0.0f32;
        for l_af in 0..n_af {
            let rw = self
                .gla_adapter
                .as_ref()
                .and_then(|g| g.router_weights.get(l_af).copied())
                .unwrap_or(1.0);
            let scale = rw.max(0.08);
            let s_mats = &st_gla.blocks[l_af].s_mat;
            let mut layer_bind = 0.0f32;
            for hd in 0..NH {
                let mut dot_kv = 0.0f32;
                for i in 0..HD {
                    let ki = key[hd][i];
                    let row = &s_mats[hd][i * HD..(i + 1) * HD];
                    let mut row_v = 0.0f32;
                    for j in 0..HD {
                        row_v += row[j] * val[hd][j];
                    }
                    dot_kv += ki * row_v;
                }
                layer_bind += dot_kv;
            }
            weighted_sum += scale * (layer_bind / (NH as f32));
            w_total += scale;
        }
        (weighted_sum / w_total.max(1e-6)).max(0.0)
    }
}

/// Converts raw UTF-8 bytes into full 3-byte RGB pixels plus a `0..=2` byte remainder.
pub fn pack_utf8_to_pixels(raw: &[u8]) -> (Vec<[u8; 3]>, &[u8]) {
    let full_len = (raw.len() / 3) * 3;
    let pixels = raw[..full_len]
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    (pixels, &raw[full_len..])
}

pub fn align_utf8_rgb3(raw: &[u8]) -> Vec<u8> {
    let pad = (3 - (raw.len() % 3)) % 3;
    let mut out = Vec::with_capacity(raw.len() + pad);
    out.extend_from_slice(raw);
    out.resize(raw.len() + pad, b' ');
    out
}

pub fn pack_aligned_rgb3(text: &str) -> Vec<[u8; 3]> {
    if text.is_empty() {
        return Vec::new();
    }
    let aligned = align_utf8_rgb3(text.as_bytes());
    aligned
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect()
}

pub fn decode_valid_utf8_prefix(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            if e.error_len().is_none() {
                std::str::from_utf8(&bytes[..valid_up_to])
                    .unwrap_or("")
                    .to_string()
            } else {
                String::from_utf8_lossy(bytes).into_owned()
            }
        }
    }
}

#[inline]
fn log_softmax_at(logits: &[f32; V], target: usize) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f32;
    for &v in logits.iter() {
        sum_exp += (v - max_v).exp();
    }
    (logits[target] - max_v) - sum_exp.ln()
}

#[inline]
pub fn l2_normalize_in_place(v: &mut [f32; E]) {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    if sq > 1e-12 {
        let inv = 1.0 / sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
pub fn l2_normalize_slice_in_place(v: &mut [f32]) {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    if sq > 1e-12 {
        let inv = 1.0 / sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
fn rms_norm_256_scalar(x: &[f32; E], weight: &[f32; E], out: &mut [f32; E]) {
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / ((sum_sq / (E as f32)) + RMS_EPS).sqrt();
    for d in 0..E {
        out[d] = x[d] * inv_rms * weight[d];
    }
}

#[inline]
fn layer_norm_256_scalar(
    x: &[f32; E],
    weight: &[f32; E],
    bias: &[f32; E],
    out: &mut [f32; E],
) {
    let mean = x.iter().copied().sum::<f32>() / (E as f32);
    let mut var_acc = 0.0f32;
    for &v in x.iter() {
        let diff = v - mean;
        var_acc += diff * diff;
    }
    let inv_std = 1.0 / ((var_acc / (E as f32)) + LN_EPS).sqrt();
    for d in 0..E {
        out[d] = (x[d] - mean) * inv_std * weight[d] + bias[d];
    }
}

#[inline]
fn gla_head_step_scalar(
    s_head: &mut [f32; HD * HD],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    alpha: f32,
    out_h: &mut [f32],
) {
    out_h[..HD].fill(0.0);
    for i in 0..HD {
        let ki = k_h[i];
        let qi = q_h[i];
        let row = &mut s_head[i * HD..(i + 1) * HD];
        for j in 0..HD {
            let s_val = alpha * row[j] + ki * v_h[j];
            row[j] = s_val;
            out_h[j] += qi * s_val;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_shuffle_ps::<0x55>(sum64, sum64);
    _mm_cvtss_f32(_mm_add_ss(sum64, hi32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn rms_norm_256_avx2(x: &[f32; E], weight: &[f32; E], out: &mut [f32; E]) {
    use std::arch::x86_64::*;
    let x_ptr = x.as_ptr();
    let w_ptr = weight.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut sum_vec = _mm256_setzero_ps();
    let mut d = 0;
    while d < E {
        let vx = _mm256_loadu_ps(x_ptr.add(d));
        sum_vec = _mm256_fmadd_ps(vx, vx, sum_vec);
        d += 8;
    }
    let sum_sq = hsum256_ps(sum_vec);
    let inv_rms = 1.0 / ((sum_sq / (E as f32)) + RMS_EPS).sqrt();
    let inv_rms_vec = _mm256_set1_ps(inv_rms);

    d = 0;
    while d < E {
        let vx = _mm256_loadu_ps(x_ptr.add(d));
        let vw = _mm256_loadu_ps(w_ptr.add(d));
        let scaled = _mm256_mul_ps(_mm256_mul_ps(vx, inv_rms_vec), vw);
        _mm256_storeu_ps(out_ptr.add(d), scaled);
        d += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn layer_norm_256_avx2(
    x: &[f32; E],
    weight: &[f32; E],
    bias: &[f32; E],
    out: &mut [f32; E],
) {
    use std::arch::x86_64::*;
    let x_ptr = x.as_ptr();
    let w_ptr = weight.as_ptr();
    let b_ptr = bias.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut sum_vec = _mm256_setzero_ps();
    let mut d = 0;
    while d < E {
        sum_vec = _mm256_add_ps(sum_vec, _mm256_loadu_ps(x_ptr.add(d)));
        d += 8;
    }
    let mean = hsum256_ps(sum_vec) / (E as f32);
    let vmean = _mm256_set1_ps(mean);

    let mut var_vec = _mm256_setzero_ps();
    d = 0;
    while d < E {
        let diff = _mm256_sub_ps(_mm256_loadu_ps(x_ptr.add(d)), vmean);
        var_vec = _mm256_fmadd_ps(diff, diff, var_vec);
        d += 8;
    }
    let inv_std = 1.0 / ((hsum256_ps(var_vec) / (E as f32)) + LN_EPS).sqrt();
    let vinv = _mm256_set1_ps(inv_std);

    d = 0;
    while d < E {
        let centered = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x_ptr.add(d)), vmean), vinv);
        let res = _mm256_fmadd_ps(centered, _mm256_loadu_ps(w_ptr.add(d)), _mm256_loadu_ps(b_ptr.add(d)));
        _mm256_storeu_ps(out_ptr.add(d), res);
        d += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gla_head_step_avx2(
    s_head: &mut [f32; HD * HD],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    alpha: f32,
    out_h: &mut [f32],
) {
    use std::arch::x86_64::*;
    let vp = v_h.as_ptr();
    let v0 = _mm256_loadu_ps(vp);
    let v1 = _mm256_loadu_ps(vp.add(8));
    let v2 = _mm256_loadu_ps(vp.add(16));
    let v3 = _mm256_loadu_ps(vp.add(24));
    let valpha = _mm256_set1_ps(alpha);

    let mut o0 = _mm256_setzero_ps();
    let mut o1 = _mm256_setzero_ps();
    let mut o2 = _mm256_setzero_ps();
    let mut o3 = _mm256_setzero_ps();

    let sp_base = s_head.as_mut_ptr();
    for i in 0..HD {
        let vk = _mm256_set1_ps(*k_h.get_unchecked(i));
        let vq = _mm256_set1_ps(*q_h.get_unchecked(i));
        let row = sp_base.add(i * HD);

        let s0 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(row), _mm256_mul_ps(vk, v0));
        let s1 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(row.add(8)), _mm256_mul_ps(vk, v1));
        let s2 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(row.add(16)), _mm256_mul_ps(vk, v2));
        let s3 = _mm256_fmadd_ps(valpha, _mm256_loadu_ps(row.add(24)), _mm256_mul_ps(vk, v3));

        _mm256_storeu_ps(row, s0);
        _mm256_storeu_ps(row.add(8), s1);
        _mm256_storeu_ps(row.add(16), s2);
        _mm256_storeu_ps(row.add(24), s3);

        o0 = _mm256_fmadd_ps(vq, s0, o0);
        o1 = _mm256_fmadd_ps(vq, s1, o1);
        o2 = _mm256_fmadd_ps(vq, s2, o2);
        o3 = _mm256_fmadd_ps(vq, s3, o3);
    }

    let op = out_h.as_mut_ptr();
    _mm256_storeu_ps(op, o0);
    _mm256_storeu_ps(op.add(8), o1);
    _mm256_storeu_ps(op.add(16), o2);
    _mm256_storeu_ps(op.add(24), o3);
}

#[inline]
pub fn rms_norm_256(x: &[f32; E], weight: &[f32; E], out: &mut [f32; E]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe { rms_norm_256_avx2(x, weight, out) };
        return;
    }
    rms_norm_256_scalar(x, weight, out);
}

#[inline]
pub fn layer_norm_256(
    x: &[f32; E],
    weight: &[f32; E],
    bias: &[f32; E],
    out: &mut [f32; E],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe { layer_norm_256_avx2(x, weight, bias, out) };
        return;
    }
    layer_norm_256_scalar(x, weight, bias, out);
}

#[inline]
pub fn gla_head_step(
    s_head: &mut [f32; HD * HD],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    alpha: f32,
    out_h: &mut [f32],
) {
    debug_assert!(q_h.len() >= HD && k_h.len() >= HD && v_h.len() >= HD && out_h.len() >= HD);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe { gla_head_step_avx2(s_head, q_h, k_h, v_h, alpha, out_h) };
        return;
    }
    gla_head_step_scalar(s_head, q_h, k_h, v_h, alpha, out_h);
}

#[inline]
fn matvec_scalar(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    out[..rows].fill(0.0);
    matvec_add(w, cols, x, &mut out[..rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_avx2(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let w_ptr = w.as_ptr();
    let x_ptr = x.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let simd_end = (cols / 8) * 8;

    let mut r = 0;
    while r + 4 <= rows {
        let r0 = w_ptr.add(r * cols);
        let r1 = w_ptr.add((r + 1) * cols);
        let r2 = w_ptr.add((r + 2) * cols);
        let r3 = w_ptr.add((r + 3) * cols);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut c = 0;
        while c < simd_end {
            let vx = _mm256_loadu_ps(x_ptr.add(c));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(c)), vx, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(c)), vx, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(c)), vx, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(c)), vx, acc3);
            c += 8;
        }

        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        let mut s2 = hsum256_ps(acc2);
        let mut s3 = hsum256_ps(acc3);

        while c < cols {
            let xv = *x_ptr.add(c);
            s0 += *r0.add(c) * xv;
            s1 += *r1.add(c) * xv;
            s2 += *r2.add(c) * xv;
            s3 += *r3.add(c) * xv;
            c += 1;
        }

        *out_ptr.add(r) = s0;
        *out_ptr.add(r + 1) = s1;
        *out_ptr.add(r + 2) = s2;
        *out_ptr.add(r + 3) = s3;
        r += 4;
    }

    while r < rows {
        let row_ptr = w_ptr.add(r * cols);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0;
        while c < simd_end {
            let vx = _mm256_loadu_ps(x_ptr.add(c));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row_ptr.add(c)), vx, acc);
            c += 8;
        }
        let mut sum = hsum256_ps(acc);
        while c < cols {
            sum += *row_ptr.add(c) * *x_ptr.add(c);
            c += 1;
        }
        *out_ptr.add(r) = sum;
        r += 1;
    }
}

#[inline]
fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert!(x.len() >= cols);
    debug_assert!(out.len() >= rows);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe { matvec_avx2(w, rows, cols, x, out) };
        return;
    }
    matvec_scalar(w, rows, cols, x, out);
}


#[inline]
fn matvec_f16_scalar(w16: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w16.len(), rows * cols);
    for r in 0..rows {
        let row = &w16[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += f16_to_f32(row[c]) * x[c];
        }
        out[r] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn matvec_f16_avx2(w16: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let w_ptr = w16.as_ptr();
    let x_ptr = x.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let simd_end = (cols / 8) * 8;

    let mut r = 0usize;
    while r + 4 <= rows {
        let r0 = w_ptr.add(r * cols);
        let r1 = w_ptr.add((r + 1) * cols);
        let r2 = w_ptr.add((r + 2) * cols);
        let r3 = w_ptr.add((r + 3) * cols);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut c = 0usize;
        while c < simd_end {
            let vx = _mm256_loadu_ps(x_ptr.add(c));
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(c) as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(r1.add(c) as *const __m128i));
            let w2 = _mm256_cvtph_ps(_mm_loadu_si128(r2.add(c) as *const __m128i));
            let w3 = _mm256_cvtph_ps(_mm_loadu_si128(r3.add(c) as *const __m128i));
            acc0 = _mm256_fmadd_ps(w0, vx, acc0);
            acc1 = _mm256_fmadd_ps(w1, vx, acc1);
            acc2 = _mm256_fmadd_ps(w2, vx, acc2);
            acc3 = _mm256_fmadd_ps(w3, vx, acc3);
            c += 8;
        }

        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        let mut s2 = hsum256_ps(acc2);
        let mut s3 = hsum256_ps(acc3);
        while c < cols {
            let xv = *x_ptr.add(c);
            s0 += f16_to_f32(*r0.add(c)) * xv;
            s1 += f16_to_f32(*r1.add(c)) * xv;
            s2 += f16_to_f32(*r2.add(c)) * xv;
            s3 += f16_to_f32(*r3.add(c)) * xv;
            c += 1;
        }
        *out_ptr.add(r) = s0;
        *out_ptr.add(r + 1) = s1;
        *out_ptr.add(r + 2) = s2;
        *out_ptr.add(r + 3) = s3;
        r += 4;
    }

    while r < rows {
        let rp = w_ptr.add(r * cols);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < simd_end {
            let vx = _mm256_loadu_ps(x_ptr.add(c));
            let vw = _mm256_cvtph_ps(_mm_loadu_si128(rp.add(c) as *const __m128i));
            acc = _mm256_fmadd_ps(vw, vx, acc);
            c += 8;
        }
        let mut s = hsum256_ps(acc);
        while c < cols {
            s += f16_to_f32(*rp.add(c)) * *x_ptr.add(c);
            c += 1;
        }
        *out_ptr.add(r) = s;
        r += 1;
    }
}

#[inline]
pub fn matvec_f16(w16: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w16.len(), rows * cols);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        unsafe { matvec_f16_avx2(w16, rows, cols, x, out) };
        return;
    }
    matvec_f16_scalar(w16, rows, cols, x, out);
}

#[inline]
fn matvec_bias(w: &[f32], rows: usize, cols: usize, x: &[f32], bias: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    out[..rows].copy_from_slice(&bias[..rows]);
    matvec_add(w, cols, x, &mut out[..rows]);
}

#[inline]
fn matvec_add(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    let mut blocks = w.chunks_exact(4 * cols);
    let mut outputs = out.chunks_exact_mut(4);
    for (block, dst) in blocks.by_ref().zip(outputs.by_ref()) {
        let rows: [&[f32]; 4] = std::array::from_fn(|r| &block[r * cols..(r + 1) * cols]);
        let mut acc = [dst[0], dst[1], dst[2], dst[3]];
        for (c, &v) in x[..cols].iter().enumerate() {
            for r in 0..4 {
                acc[r] += rows[r][c] * v;
            }
        }
        dst.copy_from_slice(&acc);
    }
    for (row, dst) in blocks
        .remainder()
        .chunks_exact(cols)
        .zip(outputs.into_remainder())
    {
        let mut acc = *dst;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        *dst = acc;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

#[inline]
fn cuda_xorshift_noise(s: &mut u32) -> f32 {
    let mut step = || -> f32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        ((*s >> 8) as f32) * (1.0 / 16_777_216.0)
    };
    (step() + step() + step() - 1.5) * 2.0
}

fn to_arr_256(slice: &[f32]) -> [f32; E] {
    let mut arr = [0.0f32; E];
    arr.copy_from_slice(&slice[..E]);
    arr
}

#[derive(Clone, Debug)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

pub fn sample_topk(logits: &[f32; V], rng: &mut XorShift64, temp: f32, topk: usize) -> u8 {
    if temp <= 1e-5 || topk <= 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u8;
    }

    let k = topk.clamp(1, V);
    let mut idx_val: [(usize, f32); V] = [(0, 0.0); V];
    for i in 0..V {
        idx_val[i] = (i, logits[i] / temp);
    }
    idx_val.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let top = &idx_val[..k];
    let max_v = top[0].1;

    let mut probs = [0.0f32; V];
    let mut sum = 0.0f32;
    for (j, &(_, val)) in top.iter().enumerate() {
        let p = (val - max_v).exp();
        probs[j] = p;
        sum += p;
    }

    let target = rng.next_f32() * sum;
    let mut cum = 0.0f32;
    for (j, &(tok_idx, _)) in top.iter().enumerate() {
        cum += probs[j];
        if target <= cum {
            return tok_idx as u8;
        }
    }
    top[k - 1].0 as u8
}

/// ASCII generation stop marker of upstream `summerAIO/minidora` (`b2ff79a`): generation is cut
/// at the first occurrence of `<|end|>` regardless of the remaining pixel budget.
pub const END_STOP_MARKER: &[u8] = b"<|end|>";

#[inline]
fn argmax_logits(logits: &[f32; V]) -> u8 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u8
}

/// Faithful port of upstream `generate_text`'s `_sp` closure (`summerAIO/minidora` `b2ff79a`
/// `modeling_pnrlm4.py` lines 258-296), returning one sampled byte in `0..=255`.
///
/// The pipeline is, in order:
/// 1. **repetition penalty** over the unique bytes of the last `24` bytes of `recent_bytes`
///    (positive logits divided by `rep_penalty`, non-positive logits multiplied by it);
/// 2. **temperature** division by `temp.max(1e-4)` (greedy argmax when `temp <= 0.0`);
/// 3. **top-k** truncation to `min(topk, 256)` candidates followed by a softmax;
/// 4. **top-p nucleus** filtering when `0.0 < top_p < 1.0` (always keeps the single most likely
///    byte, then renormalizes the surviving mass);
/// 5. categorical sampling driven by `rng`.
#[allow(clippy::too_many_arguments)]
pub fn sample_byte_nucleus(
    logits: &[f32; V],
    recent_bytes: &[u8],
    temp: f32,
    topk: usize,
    top_p: f32,
    rep_penalty: f32,
    rng: &mut XorShift64,
) -> u8 {
    let mut s = *logits;

    if rep_penalty != 1.0 && !recent_bytes.is_empty() {
        let start = recent_bytes.len() - recent_bytes.len().min(24);
        let mut seen = [false; V];
        for &b in &recent_bytes[start..] {
            seen[b as usize] = true;
        }
        for (i, &hit) in seen.iter().enumerate() {
            if !hit {
                continue;
            }
            if s[i] > 0.0 {
                s[i] /= rep_penalty;
            } else {
                s[i] *= rep_penalty;
            }
        }
    }

    if temp <= 0.0 {
        return argmax_logits(&s);
    }
    let inv_temp = 1.0 / temp.max(1e-4);
    for v in s.iter_mut() {
        *v *= inv_temp;
    }

    let k = topk.clamp(1, V);
    if k == 1 {
        return argmax_logits(&s);
    }

    let mut order: [usize; V] = [0; V];
    for (i, slot) in order.iter_mut().enumerate() {
        *slot = i;
    }
    order.sort_unstable_by(|&a, &b| s[b].total_cmp(&s[a]));
    let top = &order[..k];

    let max_v = s[top[0]];
    let mut probs = [0.0f32; V];
    let mut sum = 0.0f32;
    for (j, &tok) in top.iter().enumerate() {
        let p = (s[tok] - max_v).exp();
        probs[j] = p;
        sum += p;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return top[0] as u8;
    }
    for p in probs[..k].iter_mut() {
        *p /= sum;
    }

    let mut kept = k;
    if top_p > 0.0 && top_p < 1.0 {
        // Upstream zeroes every candidate whose *preceding* cumulative mass already exceeded
        // `top_p`, which always retains the top-1 candidate.
        let mut cum = 0.0f32;
        kept = k;
        for j in 0..k {
            cum += probs[j];
            if cum > top_p {
                kept = j + 1;
                break;
            }
        }
        let mut surv = 0.0f32;
        for p in probs[..kept].iter() {
            surv += *p;
        }
        if !surv.is_finite() || surv <= 0.0 {
            return top[0] as u8;
        }
        for j in 0..k {
            probs[j] = if j < kept { probs[j] / surv } else { 0.0 };
        }
    }

    let target = rng.next_f32();
    let mut cum = 0.0f32;
    for (j, &tok) in top[..kept].iter().enumerate() {
        cum += probs[j];
        if target <= cum {
            return tok as u8;
        }
    }
    top[kept - 1] as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matvec_matches_scalar_bits() {
        let mut rng = XorShift64::new(429847);
        for (rows, cols) in [(1, 7), (3, 9), (5, 11), (E, E), (2 * MF, E), (E, MF)] {
            let w: Vec<f32> = (0..rows * cols)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let bias: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mut actual = vec![0.0; rows];
            for biased in [false, true] {
                if biased {
                    matvec_bias(&w, rows, cols, &x, &bias, &mut actual);
                } else {
                    matvec_scalar(&w, rows, cols, &x, &mut actual);
                }
                for r in 0..rows {
                    let mut expected = if biased { bias[r] } else { 0.0 };
                    for c in 0..cols {
                        expected += w[r * cols + c] * x[c];
                    }
                    assert_eq!(
                        actual[r].to_bits(),
                        expected.to_bits(),
                        "{rows}x{cols} row {r}, bias={biased}"
                    );
                }
            }
        }

        let w = [16_777_216.0, 1.0, -16_777_216.0, 1.0].repeat(5);
        let mut actual = [0.0; 5];
        matvec_scalar(&w, 5, 4, &[1.0; 4], &mut actual);
        assert_eq!(actual.map(f32::to_bits), [1.0f32.to_bits(); 5]);
        matvec_bias(&w, 5, 4, &[1.0; 4], &[1.0; 5], &mut actual);
        assert_eq!(actual.map(f32::to_bits), [1.0f32.to_bits(); 5]);
    }

    fn test_model() -> Pnrlm4Model {
        let mut rng = XorShift64::new(123);
        let mut weights = |n| (0..n).map(|_| (rng.next_f32() - 0.5) * 0.1).collect();
        Pnrlm4Model {
            e0: weights(V * E),
            e1: weights(V * E),
            e2: weights(V * E),
            blocks: std::array::from_fn(|_| Pnrlm4Block {
                a: [0.5; E],
                n1: [1.0; E],
                n2: [1.0; E],
                wi: WeightBuf::F32(weights(E * E)),
                wo: WeightBuf::F32(weights(E * E)),
                u_kern: weights(NH * RK * HD),
                w_kern: weights(NH * RK * HD),
                wgu: WeightBuf::F32(weights(2 * MF * E)),
                wd: WeightBuf::F32(weights(E * MF)),
            }),
            nf: [1.0; E],
            gla_adapter: None,
            cr: weights(V * E),
            cg: weights(V * E),
            wr: weights(V * E),
            br: [0.0; V],
            wg: weights(V * E),
            bg: [0.0; V],
            wb: weights(V * E),
            bb: [0.0; V],
        }
    }

    fn test_gla_model() -> Pnrlm4Model {
        let mut base = test_model();
        let mut rng = XorShift64::new(98765);
        let mut weights = |n| (0..n).map(|_| (rng.next_f32() - 0.5) * 0.08).collect();
        let af_blocks: Vec<GlaAdapterBlock> = (0..4)
            .map(|_| GlaAdapterBlock {
                norm_conv_w: [1.0; E],
                norm_conv_b: [0.01; E],
                conv_w: weights(E * AF_CONV_K),
                conv_b: [0.005; E],
                conv_gate_w: WeightBuf::F32(weights(E * E)),
                conv_gate_b: [0.1; E],
                norm_mix_w: [1.0; E],
                norm_mix_b: [-0.01; E],
                qkvg_w: WeightBuf::F32(weights(4 * E * E)),
                decay_proj_w: weights(NH * E),
                decay_proj_b: [0.02; NH],
                proj_w: WeightBuf::F32(weights(E * E)),
                norm_mlp_w: [1.0; E],
                norm_mlp_b: [0.0; E],
                w_gate_w: WeightBuf::F32(weights(AF_MLP * E)),
                w_gate_b: weights(AF_MLP),
                w_up_w: WeightBuf::F32(weights(AF_MLP * E)),
                w_up_b: weights(AF_MLP),
                w_down_w: WeightBuf::F32(weights(E * AF_MLP)),
                w_down_b: [0.002; E],
            })
            .collect();
        base.gla_adapter = Some(GlaCommAdapter {
            blocks: af_blocks,
            router_logits: vec![0.0, 0.0, 0.0, 3.0],
            router_weights: vec![0.0429, 0.0429, 0.0429, 0.8713],
            router_norm_w: [1.0; E],
            router_norm_b: [0.0; E],
        });
        base
    }

    #[test]
    fn prefill_matches_individual_steps() {
        for model in [test_model(), test_gla_model()] {
            let pixels = [
                [0, 255, 128],
                [12, 3, 9],
                [250, 42, 7],
                [8, 6, 5],
                [19, 88, 201],
                [33, 66, 99],
                [144, 21, 77],
                [5, 15, 25],
            ];
            for n in [0, 1, 3, pixels.len()] {
                for noise in [0.0, 0.035] {
                    let mut reference = AgentState {
                        layers: [[0.125; E]; NL],
                        gla: None,
                    };
                    let mut state = reference.clone();
                    let mut expected = [0.0; E];
                    let seed = u64::MAX - 10;
                    for (step, &rgb) in pixels[..n].iter().enumerate() {
                        expected = model.step_pixel_unscaled(
                            rgb,
                            &mut reference,
                            noise,
                            seed.wrapping_add(step as u64 * 7919),
                            17,
                        );
                    }
                    let actual =
                        model.encode_pixels_unscaled(&pixels[..n], &mut state, noise, seed, 17);
                    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                    for (a, b) in state.layers.iter().zip(&reference.layers) {
                        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                    }
                    if let (Some(sa), Some(sb)) = (&state.gla, &reference.gla) {
                        for (la, lb) in sa.blocks.iter().zip(&sb.blocks) {
                            for (ca, cb) in la.conv_hist.iter().zip(&lb.conv_hist) {
                                assert_eq!(ca.map(f32::to_bits), cb.map(f32::to_bits));
                            }
                            for (ma, mb) in la.s_mat.iter().zip(&lb.s_mat) {
                                assert_eq!(ma.map(f32::to_bits), mb.map(f32::to_bits));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn zero_pixel_budget_returns_empty() {
        let model = test_model();
        let engine = crate::swarm::SwarmEngine::new(&model, None);
        let cfg = crate::swarm::SwarmConfig {
            max_pixels: 0,
            ..Default::default()
        };
        for prompt in ["", "a", "ab", "abc"] {
            assert_eq!(
                engine.generate_with_non_shared_contexts(&[], prompt, &cfg),
                ""
            );
        }
    }

    fn deterministic_vec(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = ((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            v.push(f);
        }
        v
    }

    #[test]
    fn test_rms_and_layer_norm_256_and_gla_head_match_scalar() {
        let x: [f32; E] = deterministic_vec(E, 42).try_into().unwrap();
        let w: [f32; E] = deterministic_vec(E, 1337).try_into().unwrap();
        let b: [f32; E] = deterministic_vec(E, 777).try_into().unwrap();

        let mut rms_s = [0.0f32; E];
        let mut rms_d = [0.0f32; E];
        rms_norm_256_scalar(&x, &w, &mut rms_s);
        rms_norm_256(&x, &w, &mut rms_d);
        for i in 0..E {
            assert!((rms_s[i] - rms_d[i]).abs() <= 1e-5);
        }

        let mut ln_s = [0.0f32; E];
        let mut ln_d = [0.0f32; E];
        layer_norm_256_scalar(&x, &w, &b, &mut ln_s);
        layer_norm_256(&x, &w, &b, &mut ln_d);
        for i in 0..E {
            assert!((ln_s[i] - ln_d[i]).abs() <= 1e-5);
        }

        let mut s_mat_a: [f32; HD * HD] = deterministic_vec(HD * HD, 91).try_into().unwrap();
        let mut s_mat_b = s_mat_a;
        let q = deterministic_vec(HD, 11);
        let k = deterministic_vec(HD, 22);
        let v = deterministic_vec(HD, 33);
        let mut out_a = [0.0f32; HD];
        let mut out_b = [0.0f32; HD];
        gla_head_step_scalar(&mut s_mat_a, &q, &k, &v, 0.882, &mut out_a);
        gla_head_step(&mut s_mat_b, &q, &k, &v, 0.882, &mut out_b);
        for i in 0..(HD * HD) {
            assert!((s_mat_a[i] - s_mat_b[i]).abs() <= 1e-5);
        }
        for j in 0..HD {
            assert!((out_a[j] - out_b[j]).abs() <= 1e-5);
        }
    }

    #[test]
    fn test_matvec_matches_scalar_aligned_and_unaligned() {
        let cases = [(1, 256), (1, 137), (512, 256), (512, 688), (7, 137)];
        for &(rows, cols) in &cases {
            let w = deterministic_vec(rows * cols, 7 + rows as u32 + cols as u32);
            let x = deterministic_vec(cols, 99 + cols as u32);
            let mut out_scalar = vec![0.0f32; rows];
            let mut out_dispatch = vec![0.0f32; rows];

            matvec_scalar(&w, rows, cols, &x, &mut out_scalar);
            matvec(&w, rows, cols, &x, &mut out_dispatch);

            for r in 0..rows {
                let tol = 1e-5 * out_scalar[r].abs().max(1.0);
                assert!(
                    (out_scalar[r] - out_dispatch[r]).abs() <= tol,
                    "matvec mismatch for ({rows}, {cols}) at row {r}: scalar={} dispatch={}",
                    out_scalar[r],
                    out_dispatch[r]
                );
            }
        }
    }

    #[test]
    fn test_matvec_f16_matches_scalar_and_gla_probe_readonly() {
        use crate::safetensors::f32_slice_to_f16;
        for &(rows, cols) in &[(1, 256), (7, 137), (256, 256), (512, 256)] {
            let w_f32 = deterministic_vec(rows * cols, 31 + rows as u32);
            let w_f16 = f32_slice_to_f16(&w_f32);
            let x = deterministic_vec(cols, 53 + cols as u32);
            let mut out_s = vec![0.0f32; rows];
            let mut out_d = vec![0.0f32; rows];
            matvec_f16_scalar(&w_f16, rows, cols, &x, &mut out_s);
            matvec_f16(&w_f16, rows, cols, &x, &mut out_d);
            for r in 0..rows {
                let tol = 1e-4 * out_s[r].abs().max(1.0);
                assert!(
                    (out_s[r] - out_d[r]).abs() <= tol,
                    "matvec_f16 mismatch ({rows}x{cols}) row {r}: {} vs {}",
                    out_s[r],
                    out_d[r]
                );
            }
        }

        let gla_m = test_gla_model();
        let mut st = AgentState::new();
        let mem_px = pack_aligned_rgb3("pub fn gla_head_step_avx2(s_head: &mut [f32; 1024])");
        gla_m.encode_pixels_unscaled(&mem_px, &mut st, 0.0, 1, 0);
        let snap = st.gla.as_ref().unwrap().blocks[0].s_mat[0];
        let q_px = pack_aligned_rgb3("gla_head_step_avx2");
        let (e_populated, _) = gla_m.probe_gla_associative_energy(&q_px, &st);
        let (e_empty, _) = gla_m.probe_gla_associative_energy(&q_px, &AgentState::new());
        assert!(e_populated > 0.0);
        assert_eq!(e_empty, 0.0);
        assert_eq!(
            st.gla.as_ref().unwrap().blocks[0].s_mat[0].map(f32::to_bits),
            snap.map(f32::to_bits),
            "probe_gla_associative_energy must not mutate persistent AgentState"
        );
    }

    #[test]
    fn test_end_stop_marker_is_upstream_ascii_marker() {
        assert_eq!(std::str::from_utf8(END_STOP_MARKER).unwrap(), "<|end|>");
        assert_eq!(END_STOP_MARKER.len(), 7);
    }

    #[test]
    fn test_sample_byte_nucleus_repetition_penalty() {
        let mut logits = [-20.0f32; V];
        logits[65] = 5.0;
        logits[66] = 4.0;
        logits[67] = 3.0;
        let recent = [65u8; 24];

        let mut rng = XorShift64::new(0xDEAD_BEEF);
        // Without a penalty the repeated byte stays the greedy choice.
        assert_eq!(
            sample_byte_nucleus(&logits, &recent, 1.0, 1, 1.0, 1.0, &mut rng),
            65
        );
        // 3x penalty: 5.0 -> 1.667 now trails byte 66 (4.0), so greedy switches away.
        assert_eq!(
            sample_byte_nucleus(&logits, &recent, 1.0, 1, 1.0, 3.0, &mut rng),
            66
        );
        // An empty history applies no penalty at all.
        assert_eq!(
            sample_byte_nucleus(&logits, &[], 1.0, 1, 1.0, 3.0, &mut rng),
            65
        );
        // Only the trailing 24 bytes matter: a stale 65 falls outside the window.
        let stale: Vec<u8> = std::iter::once(65u8)
            .chain(std::iter::repeat_n(0u8, 30))
            .collect();
        assert_eq!(
            sample_byte_nucleus(&logits, &stale, 1.0, 1, 1.0, 3.0, &mut rng),
            65
        );

        // Statistically, penalising the dominant byte moves mass to its rivals.
        let mut plain_hits = 0usize;
        let mut penal_hits = 0usize;
        for _ in 0..2000 {
            if sample_byte_nucleus(&logits, &recent, 1.0, 256, 1.0, 1.0, &mut rng) == 65 {
                plain_hits += 1;
            }
            if sample_byte_nucleus(&logits, &recent, 1.0, 256, 1.0, 3.0, &mut rng) == 65 {
                penal_hits += 1;
            }
        }
        assert!(plain_hits > 1000, "plain_hits={plain_hits}");
        assert!(
            penal_hits * 4 < plain_hits,
            "penalty must suppress repeated bytes: plain={plain_hits} penalised={penal_hits}"
        );
    }

    #[test]
    fn test_sample_byte_nucleus_top_p_support() {
        let mut logits = [-1.0e4f32; V];
        logits[0] = 2.0;
        logits[1] = 1.0;
        logits[2] = 0.0;
        logits[3] = -1.0;
        let mut rng = XorShift64::new(0x5EED_1234);

        // Greedy paths: temp <= 0.0 and a topk of 1 both collapse onto the argmax.
        assert_eq!(
            sample_byte_nucleus(&logits, &[], 0.0, 256, 1.0, 1.0, &mut rng),
            0
        );
        assert_eq!(
            sample_byte_nucleus(&logits, &[], -2.0, 256, 0.5, 1.0, &mut rng),
            0
        );
        assert_eq!(
            sample_byte_nucleus(&logits, &[], 1.0, 1, 1.0, 1.0, &mut rng),
            0
        );

        // Softmax mass of the top-4 candidates is 0.644 / 0.237 / 0.087 / 0.032, so a nucleus
        // threshold below 0.644 must retain only the argmax.
        for _ in 0..256 {
            assert_eq!(
                sample_byte_nucleus(&logits, &[], 1.0, 256, 0.001, 1.0, &mut rng),
                0
            );
            assert_eq!(
                sample_byte_nucleus(&logits, &[], 1.0, 256, 0.5, 1.0, &mut rng),
                0
            );
        }

        // top_p = 0.7 keeps exactly {0, 1}.
        let mut seen = [0usize; V];
        for _ in 0..4000 {
            seen[sample_byte_nucleus(&logits, &[], 1.0, 256, 0.7, 1.0, &mut rng) as usize] += 1;
        }
        assert_eq!(seen[2], 0, "top_p=0.7 must exclude byte 2");
        assert_eq!(seen[3], 0, "top_p=0.7 must exclude byte 3");
        assert!(seen[0] > 0 && seen[1] > 0);

        // top_p = 1.0 disables nucleus filtering entirely: the whole top-k is reachable.
        let mut wide = [0usize; V];
        for _ in 0..4000 {
            wide[sample_byte_nucleus(&logits, &[], 1.0, 256, 1.0, 1.0, &mut rng) as usize] += 1;
        }
        assert!(wide[2] > 0 && wide[3] > 0, "wide={:?}", &wide[..4]);
        assert!(wide[4..].iter().all(|&c| c == 0));
    }
}
