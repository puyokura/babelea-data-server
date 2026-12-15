//! L1 hot cache, immutable snapshot and 4-layer unlabeled 100-token merger.
//!
//! Pure `std` implementation (zero external crates, zero `unsafe`):
//! - `L1HotCache`: 2-segment (70% protected / 30% probationary) Clock cache with epoch purge.
//! - `L1CacheSnapshot`: immutable RGB arena + chunk metadata + 4096-bit 2-hash Bloom filter +
//!   power-of-2 open-addressing trigger table (max 4 chunks per trigger).
//! - `L1SnapshotHandle`: wait-free reader via `try_read()` with local snapshot fallback.
//! - 4-layer merger: core -> static knowledge -> relevant memory -> always-on, strict token budget.

use crate::exoskeleton::{
    is_near_duplicate, score_entries_bm25, sentence_overlap_score, split_clean_sentences,
    tokenize_search, DedupSignature, SlotRole,
};
use crate::net_proto::{VocabTriggerId, WireChunk};
use crate::neveremem::{
    estimate_o200k_tokens, parse_iso_days, Depth, EntryType, MemoryEntry, MAX_CORE,
    MAX_INTENTIONS, MAX_PINNED, MAX_RELATED,
};
use crate::pnrlm4::{decode_valid_utf8_prefix, pack_aligned_rgb3};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

/// Default L1 arena byte budget (8 MiB).
pub const DEFAULT_MAX_ARENA_BYTES: usize = 8 * 1024 * 1024;
/// Default maximum chunks held in L1.
pub const DEFAULT_MAX_CHUNKS: usize = 4096;

const BLOOM_BITS: usize = 4096;
const BLOOM_WORDS: usize = 64;
const MAX_POSTINGS_PER_TRIGGER: usize = 4;
const PROTECTED_PERCENT: usize = 70;
const STATIC_CAP_WITH_ALWAYS_ON: usize = 65;
const STATIC_CAP_WITHOUT_ALWAYS_ON: usize = 85;
const ALWAYS_ON_RESERVE_TOKENS: usize = 20;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TriggerBucket {
    pub trigger_id: u32,
    pub posting_offset: u32,
    pub epoch_tag: u32,
    pub posting_len: u16,
    pub max_score_q16: u16,
}
const _: () = assert!(std::mem::size_of::<TriggerBucket>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CachedChunkMeta {
    pub chunk_id: u64,
    pub arena_offset: u32,
    pub shard_epoch: u32,
    pub pixel_len: u16,
    pub raw_trim_len: u16,
    pub token_cost: u16,
    pub domain_id: u16,
    pub score_q16: u16,
    pub role: SlotRole,
    pub classification: u8,
    pub protected: bool,
    pub ref_bit: bool,
}
const _: () = assert!(std::mem::size_of::<CachedChunkMeta>() == 32);

#[inline]
fn fnv1a32_u32(v: u32) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for &b in &v.to_le_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[inline]
fn bloom_hashes(id: u32) -> (usize, usize) {
    let h1 = fnv1a32_u32(id);
    let h2 = h1.rotate_left(13) ^ h1.wrapping_mul(0x5bd1_e995);
    let b1 = (h1 as usize) & (BLOOM_BITS - 1);
    let b2 = (h2 as usize) & (BLOOM_BITS - 1);
    (b1, b2)
}

#[inline]
fn bloom_set(bloom: &mut [u64; BLOOM_WORDS], id: u32) {
    let (b1, b2) = bloom_hashes(id);
    bloom[b1 >> 6] |= 1u64 << (b1 & 63);
    bloom[b2 >> 6] |= 1u64 << (b2 & 63);
}

#[inline]
fn bloom_contains(bloom: &[u64; BLOOM_WORDS], id: u32) -> bool {
    let (b1, b2) = bloom_hashes(id);
    let hit1 = (bloom[b1 >> 6] & (1u64 << (b1 & 63))) != 0;
    let hit2 = (bloom[b2 >> 6] & (1u64 << (b2 & 63))) != 0;
    hit1 && hit2
}

#[derive(Clone, Debug)]
pub struct L1CacheSnapshot {
    pub generation: u64,
    pub shard_epoch: u32,
    pub rgb_arena: Vec<[u8; 3]>,
    pub chunks: Vec<CachedChunkMeta>,
    pub bloom: [u64; 64],
    pub trigger_table: Vec<TriggerBucket>,
    pub trigger_postings: Vec<u32>,
}

impl L1CacheSnapshot {
    pub fn empty() -> Self {
        Self {
            generation: 0,
            shard_epoch: 0,
            rgb_arena: Vec::new(),
            chunks: Vec::new(),
            bloom: [0u64; BLOOM_WORDS],
            trigger_table: Vec::new(),
            trigger_postings: Vec::new(),
        }
    }

    fn find_bucket(&self, trigger_id: u32) -> Option<&TriggerBucket> {
        let len = self.trigger_table.len();
        if len == 0 || !len.is_power_of_two() {
            return None;
        }
        let mask = len - 1;
        let mut slot = (fnv1a32_u32(trigger_id) as usize) & mask;
        for _ in 0..len {
            let bucket = &self.trigger_table[slot];
            if bucket.posting_len == 0 {
                return None;
            }
            if bucket.trigger_id == trigger_id {
                return Some(bucket);
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    /// Bloom check + open-addressing probe without heap allocation when `out_indices` has capacity.
    pub fn lookup_triggers(
        &self,
        triggers: &[VocabTriggerId],
        active_domain: Option<u16>,
        out_indices: &mut Vec<usize>,
    ) {
        out_indices.clear();
        if triggers.is_empty() || self.chunks.is_empty() || self.trigger_table.is_empty() {
            return;
        }
        for trig in triggers {
            let tid = trig.0;
            if !bloom_contains(&self.bloom, tid) {
                continue;
            }
            let Some(bucket) = self.find_bucket(tid) else {
                continue;
            };
            let len = (bucket.posting_len as usize).min(MAX_POSTINGS_PER_TRIGGER);
            if len == 0 {
                continue;
            }
            let start = (bucket.posting_offset as usize).min(self.trigger_postings.len());
            let end = start.saturating_add(len).min(self.trigger_postings.len());
            for &raw_idx in &self.trigger_postings[start..end] {
                let idx = raw_idx as usize;
                if idx >= self.chunks.len() {
                    continue;
                }
                if let Some(dom) = active_domain {
                    if self.chunks[idx].domain_id != dom {
                        continue;
                    }
                }
                if !out_indices.contains(&idx) {
                    out_indices.push(idx);
                }
            }
        }
    }

    pub fn chunk_pixels(&self, meta: &CachedChunkMeta) -> &[[u8; 3]] {
        let len = self.rgb_arena.len();
        let start = (meta.arena_offset as usize).min(len);
        let want = meta.pixel_len as usize;
        let end = start.saturating_add(want).min(len);
        &self.rgb_arena[start..end]
    }

    pub fn chunk_text(&self, meta: &CachedChunkMeta) -> String {
        let pixels = self.chunk_pixels(meta);
        let available = pixels.len().saturating_mul(3);
        let take = (meta.raw_trim_len as usize).min(available);
        if take == 0 {
            return String::new();
        }
        let mut bytes = Vec::with_capacity(take);
        for px in pixels {
            for &b in px {
                if bytes.len() >= take {
                    break;
                }
                bytes.push(b);
            }
            if bytes.len() >= take {
                break;
            }
        }
        decode_valid_utf8_prefix(&bytes)
    }

    pub fn select_chunks_for_domains(
        &self,
        domains: &[u16],
        max_classification: u8,
        limit: usize,
    ) -> Vec<usize> {
        if limit == 0 {
            return Vec::new();
        }
        let mut cands: Vec<usize> = Vec::new();
        for (i, meta) in self.chunks.iter().enumerate() {
            if meta.classification > max_classification {
                continue;
            }
            if !domains.is_empty() && !domains.contains(&meta.domain_id) {
                continue;
            }
            cands.push(i);
        }
        cands.sort_by(|&a, &b| {
            let ma = &self.chunks[a];
            let mb = &self.chunks[b];
            mb.score_q16
                .cmp(&ma.score_q16)
                .then_with(|| mb.protected.cmp(&ma.protected))
                .then_with(|| ma.chunk_id.cmp(&mb.chunk_id))
        });
        cands.truncate(limit);
        cands
    }
}

#[derive(Clone)]
pub struct L1SnapshotHandle {
    inner: Arc<RwLock<Arc<L1CacheSnapshot>>>,
}

impl L1SnapshotHandle {
    pub fn new_empty() -> Self {
        Self {
            inner: Arc::new(RwLock::new(Arc::new(L1CacheSnapshot::empty()))),
        }
    }

    pub fn publish(&self, snap: Arc<L1CacheSnapshot>) {
        match self.inner.write() {
            Ok(mut guard) => {
                *guard = snap;
            }
            Err(poisoned) => {
                *poisoned.into_inner() = snap;
            }
        }
    }

    pub fn current(&self) -> Arc<L1CacheSnapshot> {
        match self.inner.read() {
            Ok(guard) => Arc::clone(&*guard),
            Err(poisoned) => Arc::clone(&*poisoned.into_inner()),
        }
    }

    pub fn read_wait_free(&self, local_cache: &mut Arc<L1CacheSnapshot>) -> Arc<L1CacheSnapshot> {
        match self.inner.try_read() {
            Ok(guard) => {
                let snap = Arc::clone(&*guard);
                *local_cache = Arc::clone(&snap);
                snap
            }
            Err(_) => Arc::clone(local_cache),
        }
    }
}

struct HotEntry {
    meta: CachedChunkMeta,
    pixels: Vec<[u8; 3]>,
    trigger_ids: Vec<VocabTriggerId>,
    seq: u64,
}

impl HotEntry {
    fn arena_bytes(&self) -> usize {
        self.pixels.len().saturating_mul(3)
    }
}

pub struct L1HotCache {
    pub max_arena_bytes: usize,
    pub max_chunks: usize,
    entries: Vec<HotEntry>,
    generation: u64,
    shard_epoch: u32,
    next_seq: u64,
    clock_hand: usize,
}

impl Default for L1HotCache {
    fn default() -> Self {
        Self::with_default_limits()
    }
}

impl L1HotCache {
    pub fn new(max_arena_bytes: usize, max_chunks: usize) -> Self {
        Self {
            max_arena_bytes,
            max_chunks,
            entries: Vec::new(),
            generation: 0,
            shard_epoch: 0,
            next_seq: 0,
            clock_hand: 0,
        }
    }

    pub fn with_default_limits() -> Self {
        Self::new(DEFAULT_MAX_ARENA_BYTES, DEFAULT_MAX_CHUNKS)
    }

    pub fn insert_chunks(&mut self, chunks: &[WireChunk], shard_epoch: u32, protected: bool) {
        self.shard_epoch = shard_epoch;
        for chunk in chunks {
            self.insert_one(chunk, shard_epoch, protected);
        }
    }

    fn insert_one(&mut self, chunk: &WireChunk, shard_epoch: u32, protected: bool) {
        if self.max_chunks == 0 || self.max_arena_bytes == 0 {
            return;
        }
        if chunk.aligned_pixels.len() > u16::MAX as usize {
            return;
        }
        let pixel_bytes = chunk.aligned_pixels.len().saturating_mul(3);
        if pixel_bytes > self.max_arena_bytes {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.meta.chunk_id == chunk.chunk_id)
        {
            self.entries.remove(pos);
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let meta = CachedChunkMeta {
            chunk_id: chunk.chunk_id,
            arena_offset: 0,
            shard_epoch,
            pixel_len: chunk.aligned_pixels.len() as u16,
            raw_trim_len: chunk.raw_trim_len,
            token_cost: chunk.token_cost,
            domain_id: chunk.domain_id,
            score_q16: chunk.score_q16,
            role: chunk.role,
            classification: chunk.classification,
            protected,
            ref_bit: true,
        };
        self.entries.push(HotEntry {
            meta,
            pixels: chunk.aligned_pixels.clone(),
            trigger_ids: chunk.trigger_ids.clone(),
            seq,
        });
        if protected {
            self.demote_protected_excess();
        }
        self.enforce_total_limits();
    }

    fn demote_protected_excess(&mut self) {
        let byte_cap = self.max_arena_bytes.saturating_mul(PROTECTED_PERCENT) / 100;
        let count_cap = if self.max_chunks == 0 {
            0
        } else {
            (self.max_chunks * PROTECTED_PERCENT / 100).max(1)
        };
        loop {
            let mut prot_count = 0usize;
            let mut prot_bytes = 0usize;
            for e in &self.entries {
                if e.meta.protected {
                    prot_count += 1;
                    prot_bytes = prot_bytes.saturating_add(e.arena_bytes());
                }
            }
            if prot_count <= count_cap && prot_bytes <= byte_cap {
                break;
            }
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.meta.protected)
                .min_by_key(|(_, e)| e.seq)
                .map(|(i, _)| i);
            match victim {
                Some(i) => {
                    self.entries[i].meta.protected = false;
                    self.entries[i].meta.ref_bit = false;
                }
                None => break,
            }
        }
    }

    fn total_bytes(&self) -> usize {
        let mut total = 0usize;
        for e in &self.entries {
            total = total.saturating_add(e.arena_bytes());
        }
        total
    }

    fn enforce_total_limits(&mut self) {
        while !self.entries.is_empty()
            && (self.entries.len() > self.max_chunks || self.total_bytes() > self.max_arena_bytes)
        {
            if !self.evict_one() {
                break;
            }
        }
    }

    fn evict_one(&mut self) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        let picked = self
            .clock_pick(false)
            .or_else(|| self.clock_pick(true));
        match picked {
            Some(idx) => {
                self.entries.remove(idx);
                if self.entries.is_empty() {
                    self.clock_hand = 0;
                } else {
                    self.clock_hand = idx % self.entries.len();
                }
                true
            }
            None => false,
        }
    }

    fn clock_pick(&mut self, protected_wanted: bool) -> Option<usize> {
        let n = self.entries.len();
        if n == 0 {
            return None;
        }
        let start = self.clock_hand % n;
        let mut fallback: Option<usize> = None;
        for step in 0..n {
            let idx = (start + step) % n;
            if self.entries[idx].meta.protected != protected_wanted {
                continue;
            }
            if fallback.is_none() {
                fallback = Some(idx);
            }
            if self.entries[idx].meta.ref_bit {
                self.entries[idx].meta.ref_bit = false;
            } else {
                self.clock_hand = idx;
                return Some(idx);
            }
        }
        if let Some(idx) = fallback {
            self.clock_hand = idx;
        }
        fallback
    }

    pub fn purge_stale_epoch(&mut self, active_shard_epoch: u32) {
        self.entries.retain(|e| e.meta.shard_epoch == active_shard_epoch);
        self.shard_epoch = active_shard_epoch;
        if self.entries.is_empty() {
            self.clock_hand = 0;
        } else {
            self.clock_hand %= self.entries.len();
        }
    }

    /// Flushes probationary entries (REPACK `flush_probationary`), keeping protected hot entries.
    pub fn demote_probationary(&mut self) {
        self.entries.retain(|e| e.meta.protected);
        if self.entries.is_empty() {
            self.clock_hand = 0;
        } else {
            self.clock_hand %= self.entries.len();
        }
    }

    pub fn recent_chunk_ids(&self, max: usize) -> Vec<u64> {
        if max == 0 {
            return Vec::new();
        }
        let mut by_seq: Vec<&HotEntry> = self.entries.iter().collect();
        by_seq.sort_by_key(|e| std::cmp::Reverse(e.seq));
        by_seq
            .into_iter()
            .take(max)
            .map(|e| e.meta.chunk_id)
            .collect()
    }

    pub fn build_snapshot(&mut self) -> Arc<L1CacheSnapshot> {
        self.generation = self.generation.wrapping_add(1);
        let shard_epoch = self.shard_epoch;
        let mut arena: Vec<[u8; 3]> = Vec::new();
        let mut chunks: Vec<CachedChunkMeta> = Vec::with_capacity(self.entries.len());
        let mut postings_map: BTreeMap<u32, Vec<(u32, u16)>> = BTreeMap::new();

        for (idx, entry) in self.entries.iter().enumerate() {
            let offset = arena.len().min(u32::MAX as usize) as u32;
            let max_pixels = entry.pixels.len().min(u16::MAX as usize);
            let mut meta = entry.meta;
            meta.arena_offset = offset;
            meta.pixel_len = max_pixels as u16;
            arena.extend_from_slice(&entry.pixels[..max_pixels]);
            chunks.push(meta);
            for tid in &entry.trigger_ids {
                let bucket = postings_map.entry(tid.0).or_default();
                let cidx = idx as u32;
                if !bucket.iter().any(|(i, _)| *i == cidx) {
                    bucket.push((cidx, meta.score_q16));
                }
            }
        }

        let mut bloom = [0u64; BLOOM_WORDS];
        let mut trigger_postings: Vec<u32> = Vec::new();
        let mut trigger_buckets: Vec<TriggerBucket> = Vec::with_capacity(postings_map.len());

        for (tid, mut entries) in postings_map {
            entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let offset = trigger_postings.len() as u32;
            let mut count = 0usize;
            let mut max_score = 0u16;
            for (cidx, score) in entries.into_iter().take(MAX_POSTINGS_PER_TRIGGER) {
                trigger_postings.push(cidx);
                if score > max_score {
                    max_score = score;
                }
                count += 1;
            }
            if count == 0 {
                continue;
            }
            bloom_set(&mut bloom, tid);
            trigger_buckets.push(TriggerBucket {
                trigger_id: tid,
                posting_offset: offset,
                epoch_tag: shard_epoch,
                posting_len: count as u16,
                max_score_q16: max_score,
            });
        }

        let table_len = (trigger_buckets.len() * 2).max(16).next_power_of_two();
        let empty_bucket = TriggerBucket {
            trigger_id: 0,
            posting_offset: 0,
            epoch_tag: 0,
            posting_len: 0,
            max_score_q16: 0,
        };
        let mut trigger_table = vec![empty_bucket; table_len];
        let mask = table_len - 1;
        for bucket in trigger_buckets {
            let mut slot = (fnv1a32_u32(bucket.trigger_id) as usize) & mask;
            for _ in 0..table_len {
                if trigger_table[slot].posting_len == 0 {
                    trigger_table[slot] = bucket;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }

        Arc::new(L1CacheSnapshot {
            generation: self.generation,
            shard_epoch,
            rgb_arena: arena,
            chunks,
            bloom,
            trigger_table,
            trigger_postings,
        })
    }
}

#[derive(Clone, Debug)]
pub struct L1MergedPack {
    pub core_fused: String,
    pub ordered_items: Vec<(String, SlotRole, EntryType, Vec<[u8; 3]>)>,
    pub used_tokens: usize,
    pub remote_hits: usize,
    pub fallback_insufficient: bool,
}

pub trait FourLayerMerger {
    #[allow(clippy::too_many_arguments)]
    fn merge_within_budget(
        &self,
        local_entries: &[MemoryEntry],
        remote_chunks: &[(&CachedChunkMeta, &[[u8; 3]])],
        query: &str,
        budget_tokens: usize,
        max_classification: u8,
        today_iso: Option<&str>,
        audience_filter: Option<&str>,
    ) -> L1MergedPack;
}

pub struct DefaultFourLayerMerger;

impl FourLayerMerger for DefaultFourLayerMerger {
    fn merge_within_budget(
        &self,
        local_entries: &[MemoryEntry],
        remote_chunks: &[(&CachedChunkMeta, &[[u8; 3]])],
        query: &str,
        budget_tokens: usize,
        max_classification: u8,
        today_iso: Option<&str>,
        audience_filter: Option<&str>,
    ) -> L1MergedPack {
        merge_four_layers_within_budget(
            local_entries,
            remote_chunks,
            query,
            budget_tokens,
            max_classification,
            today_iso,
            audience_filter,
        )
    }
}

fn eligible_local_entries<'a>(
    entries: &'a [MemoryEntry],
    today_iso: Option<&str>,
    audience_filter: Option<&str>,
) -> Vec<&'a MemoryEntry> {
    let today_days = today_iso.and_then(parse_iso_days);
    entries
        .iter()
        .filter(|e| e.status == "active" && !e.body.is_empty())
        .filter(|e| match audience_filter {
            Some(aud) => e.audience.is_empty() || e.audience == aud,
            None => true,
        })
        .filter(|e| {
            if let (Some(ttl), Some(now_d), Some(upd_d)) =
                (e.ttl_days, today_days, parse_iso_days(&e.updated))
            {
                now_d - upd_d <= ttl
            } else {
                true
            }
        })
        .collect()
}

fn role_for_entry(entry: &MemoryEntry) -> SlotRole {
    match entry.etype {
        EntryType::Intention => SlotRole::Intention,
        EntryType::Episode => SlotRole::PastFact,
        EntryType::Fact => SlotRole::CurrentFact,
    }
}

fn etype_for_remote_role(role: SlotRole) -> EntryType {
    match role {
        SlotRole::CurrentFact => EntryType::Fact,
        SlotRole::PastFact => EntryType::Episode,
        SlotRole::Intention => EntryType::Intention,
    }
}

fn remote_chunk_text(meta: &CachedChunkMeta, pixels: &[[u8; 3]]) -> String {
    let available = pixels.len().saturating_mul(3);
    let take = (meta.raw_trim_len as usize).min(available);
    if take == 0 {
        return String::new();
    }
    let mut bytes = Vec::with_capacity(take);
    for px in pixels {
        for &b in px {
            if bytes.len() >= take {
                break;
            }
            bytes.push(b);
        }
        if bytes.len() >= take {
            break;
        }
    }
    decode_valid_utf8_prefix(&bytes)
}

#[allow(clippy::too_many_arguments)]
fn add_sentence_with_caps(
    sentence: &str,
    role: SlotRole,
    etype: EntryType,
    max_total_used: usize,
    max_layer_spend: usize,
    layer_spent: &mut usize,
    used: &mut usize,
    dedup_pool: &mut Vec<DedupSignature>,
    layer: &mut Vec<(String, SlotRole, EntryType, Vec<[u8; 3]>)>,
) -> bool {
    let text = sentence.trim();
    if text.is_empty() {
        return false;
    }
    let cost = estimate_o200k_tokens(text);
    if *used + cost > max_total_used {
        return false;
    }
    if cost > max_layer_spend.saturating_sub(*layer_spent) {
        return false;
    }
    let sig = DedupSignature::from_text(text);
    if is_near_duplicate(&sig, dedup_pool) {
        return false;
    }
    *used += cost;
    *layer_spent += cost;
    dedup_pool.push(sig);
    let pixels = pack_aligned_rgb3(&format!("\n{text}"));
    layer.push((text.to_string(), role, etype, pixels));
    true
}

pub fn merge_four_layers_within_budget(
    local_entries: &[MemoryEntry],
    remote_chunks: &[(&CachedChunkMeta, &[[u8; 3]])],
    query: &str,
    budget_tokens: usize,
    max_classification: u8,
    today_iso: Option<&str>,
    audience_filter: Option<&str>,
) -> L1MergedPack {
    let budget = budget_tokens;
    let mut used = 0usize;
    let mut dedup_pool: Vec<DedupSignature> = Vec::new();
    let eligible = eligible_local_entries(local_entries, today_iso, audience_filter);

    // Layer 1: core (Depth::Core, max 10, salience desc, fused into one block)
    let mut core_entries: Vec<&MemoryEntry> = eligible
        .iter()
        .copied()
        .filter(|e| e.depth == Depth::Core)
        .collect();
    core_entries.sort_by(|a, b| b.salience.cmp(&a.salience).then_with(|| a.id.cmp(&b.id)));
    core_entries.truncate(MAX_CORE);
    let mut core_sentences: Vec<String> = Vec::new();
    for ce in core_entries {
        for sent in split_clean_sentences(&ce.body) {
            let cost = estimate_o200k_tokens(&sent);
            if used + cost > budget {
                continue;
            }
            let sig = DedupSignature::from_text(&sent);
            if is_near_duplicate(&sig, &dedup_pool) {
                continue;
            }
            used += cost;
            dedup_pool.push(sig);
            core_sentences.push(sent);
        }
    }
    let core_fused = core_sentences.join("");

    let non_core: Vec<&MemoryEntry> = eligible
        .iter()
        .copied()
        .filter(|e| e.depth != Depth::Core)
        .collect();
    let bm25_map = score_entries_bm25(&non_core, query);
    let q_terms = tokenize_search(query);

    // Layer 4 candidates (reserve checked before layers 2/3)
    let mut pinned: Vec<&MemoryEntry> = non_core.iter().copied().filter(|e| e.pin).collect();
    pinned.sort_by(|a, b| b.salience.cmp(&a.salience).then_with(|| a.id.cmp(&b.id)));
    pinned.truncate(MAX_PINNED);
    let mut intentions: Vec<&MemoryEntry> = non_core
        .iter()
        .copied()
        .filter(|e| e.etype == EntryType::Intention && !e.pin)
        .collect();
    intentions.sort_by(|a, b| {
        let sa = bm25_map.get(&a.id).copied().unwrap_or(0.0);
        let sb = bm25_map.get(&b.id).copied().unwrap_or(0.0);
        sb.total_cmp(&sa)
            .then_with(|| b.salience.cmp(&a.salience))
            .then_with(|| a.id.cmp(&b.id))
    });
    intentions.truncate(MAX_INTENTIONS);
    let has_always_on = !pinned.is_empty() || !intentions.is_empty();
    let reserve = if has_always_on {
        budget.saturating_sub(used).min(ALWAYS_ON_RESERVE_TOKENS)
    } else {
        0
    };

    // Layer 2 snapshots candidates: filtered by classification, ranked by score
    let mut remote_candidates: Vec<usize> = (0..remote_chunks.len())
        .filter(|&i| remote_chunks[i].0.classification <= max_classification)
        .collect();
    // Overlap is indexed by `remote_chunks` index (the same space as `remote_candidates`), so
    // filtering by classification must never shrink it.
    let remote_overlap: Vec<f64> = if q_terms.is_empty() {
        Vec::new()
    } else {
        remote_chunks
            .iter()
            .map(|(meta, pixels)| {
                sentence_overlap_score(&remote_chunk_text(meta, pixels), &q_terms)
            })
            .collect()
    };
    remote_candidates.sort_by(|&a, &b| {
        let ma = remote_chunks[a].0;
        let mb = remote_chunks[b].0;
        if q_terms.is_empty() {
            return mb
                .score_q16
                .cmp(&ma.score_q16)
                .then_with(|| ma.chunk_id.cmp(&mb.chunk_id));
        }
        let oa = remote_overlap[a];
        let ob = remote_overlap[b];
        (ob > 0.0)
            .cmp(&(oa > 0.0))
            .then_with(|| ob.total_cmp(&oa))
            .then_with(|| mb.score_q16.cmp(&ma.score_q16))
            .then_with(|| ma.chunk_id.cmp(&mb.chunk_id))
    });

    // Layer 3 snapshots candidates: surface > settled + 1-hop related via BM25
    let mut relevant: Vec<(&MemoryEntry, f64)> = non_core
        .iter()
        .copied()
        .filter(|e| !e.pin && e.etype != EntryType::Intention)
        .filter_map(|e| {
            let s = bm25_map.get(&e.id).copied().unwrap_or(0.0);
            if s > 0.0 {
                let depth_mult = if e.depth == Depth::Surface { 1.20 } else { 0.90 };
                let sal_mult = 1.0 + 0.06 * (e.salience as f64);
                Some((e, s * depth_mult * sal_mult))
            } else {
                None
            }
        })
        .collect();
    relevant.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.depth.cmp(&b.0.depth))
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    relevant.truncate(MAX_RELATED);

    let layer2_cap = if has_always_on {
        STATIC_CAP_WITH_ALWAYS_ON
    } else {
        STATIC_CAP_WITHOUT_ALWAYS_ON
    };
    let layer23_total_limit = budget.saturating_sub(reserve);
    let layer3_reserve = if relevant.is_empty() {
        0
    } else {
        (layer23_total_limit.saturating_sub(used) / 2).min(30)
    };
    let layer2_first_limit = layer23_total_limit.saturating_sub(layer3_reserve);

    let mut layer2: Vec<(String, SlotRole, EntryType, Vec<[u8; 3]>)> = Vec::new();
    let mut layer3: Vec<(String, SlotRole, EntryType, Vec<[u8; 3]>)> = Vec::new();
    let mut layer4: Vec<(String, SlotRole, EntryType, Vec<[u8; 3]>)> = Vec::new();
    let mut layer2_spent = 0usize;
    let mut layer3_spent = 0usize;
    let mut layer4_spent = 0usize;
    let mut remote_hit_ids: Vec<u64> = Vec::new();

    // Layer 2 first pass (under reserve)
    for &ci in &remote_candidates {
        let (meta, pixels) = remote_chunks[ci];
        let text = remote_chunk_text(meta, pixels);
        if text.trim().is_empty() {
            continue;
        }
        let role = meta.role;
        let etype = etype_for_remote_role(role);
        let mut added_any = false;
        for sent in split_clean_sentences(&text) {
            if add_sentence_with_caps(
                &sent,
                role,
                etype,
                layer2_first_limit,
                layer2_cap,
                &mut layer2_spent,
                &mut used,
                &mut dedup_pool,
                &mut layer2,
            ) {
                added_any = true;
            }
        }
        if added_any && !remote_hit_ids.contains(&meta.chunk_id) {
            remote_hit_ids.push(meta.chunk_id);
        }
    }

    // Layer 3 first pass (under reserve)
    for (re, _) in &relevant {
        let role = role_for_entry(re);
        let mut sents = split_clean_sentences(&re.body);
        if sents.len() > 1 && !q_terms.is_empty() {
            sents.sort_by(|a, b| {
                let oa = sentence_overlap_score(a, &q_terms);
                let ob = sentence_overlap_score(b, &q_terms);
                ob.total_cmp(&oa)
            });
        }
        for sent in sents {
            add_sentence_with_caps(
                &sent,
                role,
                re.etype,
                layer23_total_limit,
                budget,
                &mut layer3_spent,
                &mut used,
                &mut dedup_pool,
                &mut layer3,
            );
        }
    }

    // Layer 4: pin (max 5) + active intention (max 5) may draw on the whole remaining budget,
    // while `reserve` still protects the floor handed to layers 2 and 3 above.
    for e in pinned.iter().copied().chain(intentions.iter().copied()) {
        let role = role_for_entry(e);
        for sent in split_clean_sentences(&e.body) {
            add_sentence_with_caps(
                &sent,
                role,
                e.etype,
                budget,
                budget,
                &mut layer4_spent,
                &mut used,
                &mut dedup_pool,
                &mut layer4,
            );
        }
    }

    // Return any unused budget to layers 2-3
    if used < budget {
        for &ci in &remote_candidates {
            let (meta, pixels) = remote_chunks[ci];
            let text = remote_chunk_text(meta, pixels);
            if text.trim().is_empty() {
                continue;
            }
            let role = meta.role;
            let etype = etype_for_remote_role(role);
            let mut added_any = false;
            for sent in split_clean_sentences(&text) {
                if add_sentence_with_caps(
                    &sent,
                    role,
                    etype,
                    budget,
                    layer2_cap,
                    &mut layer2_spent,
                    &mut used,
                    &mut dedup_pool,
                    &mut layer2,
                ) {
                    added_any = true;
                }
            }
            if added_any && !remote_hit_ids.contains(&meta.chunk_id) {
                remote_hit_ids.push(meta.chunk_id);
            }
        }
        for (re, _) in &relevant {
            let role = role_for_entry(re);
            let mut sents = split_clean_sentences(&re.body);
            if sents.len() > 1 && !q_terms.is_empty() {
                sents.sort_by(|a, b| {
                    let oa = sentence_overlap_score(a, &q_terms);
                    let ob = sentence_overlap_score(b, &q_terms);
                    ob.total_cmp(&oa)
                });
            }
            for sent in sents {
                add_sentence_with_caps(
                    &sent,
                    role,
                    re.etype,
                    budget,
                    budget,
                    &mut layer3_spent,
                    &mut used,
                    &mut dedup_pool,
                    &mut layer3,
                );
            }
        }
    }

    let remote_hits = remote_hit_ids.len();
    let mut ordered_items: Vec<(String, SlotRole, EntryType, Vec<[u8; 3]>)> =
        Vec::with_capacity(layer2.len() + layer3.len() + layer4.len());
    ordered_items.extend(layer2);
    ordered_items.extend(layer3);
    ordered_items.extend(layer4);
    let fallback_insufficient = core_fused.is_empty() && ordered_items.is_empty();

    L1MergedPack {
        core_fused,
        ordered_items,
        used_tokens: used,
        remote_hits,
        fallback_insufficient,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net_proto::{VocabTriggerId, WireChunk};
    use crate::pnrlm4::pack_aligned_rgb3;
    use std::path::PathBuf;
    use std::time::Instant;

    fn make_chunk(
        id: u64,
        text: &str,
        domain: u16,
        classification: u8,
        triggers: &[u32],
        score: u16,
    ) -> WireChunk {
        WireChunk {
            chunk_id: id,
            domain_id: domain,
            role: SlotRole::CurrentFact,
            classification,
            token_cost: estimate_o200k_tokens(text) as u16,
            score_q16: score,
            raw_trim_len: text.len() as u16,
            trigger_ids: triggers.iter().map(|&t| VocabTriggerId(t)).collect(),
            aligned_pixels: pack_aligned_rgb3(text),
        }
    }

    fn make_entry(
        id: &str,
        body: &str,
        depth: Depth,
        etype: EntryType,
        salience: i32,
        pin: bool,
    ) -> MemoryEntry {
        MemoryEntry {
            id: id.to_string(),
            path: PathBuf::new(),
            etype,
            subject: "self".to_string(),
            updated: "2026-01-01".to_string(),
            event_date: String::new(),
            decayed: String::new(),
            salience,
            status: "active".to_string(),
            related: Vec::new(),
            parent: String::new(),
            keywords: Vec::new(),
            audience: String::new(),
            depth,
            pin,
            ttl_days: None,
            locked: false,
            body: body.to_string(),
        }
    }

    fn find_item_idx(items: &[(String, SlotRole, EntryType, Vec<[u8; 3]>)], needle: &str) -> Option<usize> {
        items.iter().position(|(text, _, _, _)| text.contains(needle))
    }

    #[test]
    fn test_trigger_lookup_hit_miss_and_speed() {
        let mut cache = L1HotCache::with_default_limits();
        cache.insert_chunks(
            &[
                make_chunk(10, "alpha widget cache", 1, 0, &[42, 77], 100),
                make_chunk(20, "beta gadget cache", 1, 0, &[43], 200),
            ],
            7,
            true,
        );
        let snap = cache.build_snapshot();
        let mut out: Vec<usize> = Vec::with_capacity(16);

        snap.lookup_triggers(&[VocabTriggerId(42)], None, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(snap.chunks[out[0]].chunk_id, 10);

        snap.lookup_triggers(&[VocabTriggerId(42)], Some(2), &mut out);
        assert!(out.is_empty());
        snap.lookup_triggers(&[VocabTriggerId(42)], Some(1), &mut out);
        assert_eq!(out.len(), 1);

        snap.lookup_triggers(&[VocabTriggerId(999)], None, &mut out);
        assert!(out.is_empty());

        let idx = snap.chunks.iter().position(|m| m.chunk_id == 10).unwrap();
        assert_eq!(snap.chunk_text(&snap.chunks[idx]), "alpha widget cache");
        assert_eq!(snap.chunk_pixels(&snap.chunks[idx]).len(), 6);

        for _ in 0..100 {
            snap.lookup_triggers(&[VocabTriggerId(42), VocabTriggerId(77)], None, &mut out);
        }
        let iters = 1000usize;
        let start = Instant::now();
        for _ in 0..iters {
            snap.lookup_triggers(&[VocabTriggerId(42), VocabTriggerId(77)], None, &mut out);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_secs_f64() / (iters as f64) < 0.0001,
            "lookup exceeded 0.1ms per call: {:?}",
            elapsed
        );
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn test_clock_eviction_stale_epoch_and_probationary_flush() {
        let mut cache = L1HotCache::new(1024, 2);
        let mk = |id: u64| make_chunk(id, "clock eviction payload sample", 1, 0, &[1], 10);
        cache.insert_chunks(&[mk(1)], 1, false);
        cache.insert_chunks(&[mk(2)], 1, false);
        cache.insert_chunks(&[mk(3)], 1, false);
        let snap = cache.build_snapshot();
        assert_eq!(snap.chunks.len(), 2);
        let ids: Vec<u64> = snap.chunks.iter().map(|m| m.chunk_id).collect();
        assert!(ids.contains(&3));
        assert!(!ids.contains(&1));
        assert_eq!(cache.recent_chunk_ids(2)[0], 3);

        // Protected segment survives probationary pressure.
        let mut cache2 = L1HotCache::new(200, 10);
        let payload = "protected payload text long enough to exceed budget";
        cache2.insert_chunks(&[make_chunk(100, payload, 1, 0, &[5], 10)], 2, true);
        cache2.insert_chunks(&[make_chunk(101, payload, 1, 0, &[5], 10)], 2, false);
        cache2.insert_chunks(&[make_chunk(102, payload, 1, 0, &[5], 10)], 2, false);
        cache2.insert_chunks(&[make_chunk(103, payload, 1, 0, &[5], 10)], 2, false);
        let snap2 = cache2.build_snapshot();
        assert!(snap2.chunks.iter().any(|m| m.chunk_id == 100 && m.protected));
        let protected_meta = snap2.chunks.iter().find(|m| m.chunk_id == 100).unwrap();
        assert_eq!(snap2.chunk_text(protected_meta), payload);
        cache2.demote_probationary();
        let snap2b = cache2.build_snapshot();
        assert_eq!(snap2b.chunks.len(), 1);
        assert_eq!(snap2b.chunks[0].chunk_id, 100);

        // Stale epoch purge drops old shard chunks and their trigger postings.
        let mut cache3 = L1HotCache::new(4096, 16);
        cache3.insert_chunks(&[make_chunk(1, "old epoch chunk", 1, 0, &[9], 10)], 1, false);
        cache3.insert_chunks(&[make_chunk(2, "new epoch chunk", 1, 0, &[9], 20)], 2, false);
        cache3.purge_stale_epoch(2);
        let snap3 = cache3.build_snapshot();
        assert_eq!(snap3.chunks.len(), 1);
        assert_eq!(snap3.chunks[0].chunk_id, 2);
        assert_eq!(snap3.shard_epoch, 2);
        let bucket = snap3
            .trigger_table
            .iter()
            .find(|b| b.trigger_id == 9)
            .unwrap();
        assert_eq!(bucket.epoch_tag, 2);
        let mut out = Vec::new();
        snap3.lookup_triggers(&[VocabTriggerId(9)], None, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(snap3.chunks[out[0]].chunk_id, 2);
    }

    #[test]
    fn test_four_layer_merge_order_budget_and_classification() {
        let local = vec![
            make_entry(
                "core1",
                "Core identity remains compact.",
                Depth::Core,
                EntryType::Fact,
                5,
                false,
            ),
            make_entry(
                "rel1",
                "Widget schedule memory states launch plan.",
                Depth::Surface,
                EntryType::Fact,
                3,
                false,
            ),
            make_entry(
                "pin1",
                "Pinned rule stays active.",
                Depth::Surface,
                EntryType::Fact,
                4,
                true,
            ),
            make_entry(
                "int1",
                "Intend to update schedule.",
                Depth::Surface,
                EntryType::Intention,
                4,
                false,
            ),
        ];

        let mut rc = L1HotCache::with_default_limits();
        rc.insert_chunks(
            &[
                make_chunk(
                    501,
                    "Static knowledge says widget cache is warm.",
                    1,
                    1,
                    &[1],
                    300,
                ),
                make_chunk(502, "Blocked classification secret details.", 1, 3, &[2], 900),
            ],
            1,
            false,
        );
        let rsnap = rc.build_snapshot();
        let rmeta_good = rsnap.chunks.iter().find(|m| m.chunk_id == 501).unwrap();
        let rmeta_blocked = rsnap.chunks.iter().find(|m| m.chunk_id == 502).unwrap();
        let remote: Vec<(&CachedChunkMeta, &[[u8; 3]])> = vec![
            (rmeta_good, rsnap.chunk_pixels(rmeta_good)),
            (rmeta_blocked, rsnap.chunk_pixels(rmeta_blocked)),
        ];

        let pack = merge_four_layers_within_budget(
            &local,
            &remote,
            "widget schedule launch plan",
            100,
            1,
            None,
            None,
        );
        assert!(pack.used_tokens <= 100);
        assert!(!pack.fallback_insufficient);
        assert_eq!(pack.remote_hits, 1);
        assert!(pack.core_fused.contains("Core identity remains compact."));
        assert!(!pack
            .ordered_items
            .iter()
            .any(|(t, _, _, _)| t.contains("Core identity")));
        assert!(!pack
            .ordered_items
            .iter()
            .any(|(t, _, _, _)| t.contains("Blocked classification")));
        let static_idx = find_item_idx(&pack.ordered_items, "Static knowledge").unwrap();
        let relevant_idx = find_item_idx(&pack.ordered_items, "Widget schedule").unwrap();
        let pin_idx = find_item_idx(&pack.ordered_items, "Pinned rule").unwrap();
        let intent_idx = find_item_idx(&pack.ordered_items, "Intend to update").unwrap();
        assert!(static_idx < relevant_idx);
        assert!(relevant_idx < pin_idx);
        assert!(pin_idx < intent_idx);
        assert_eq!(pack.ordered_items[intent_idx].1, SlotRole::Intention);
        assert_eq!(pack.ordered_items[intent_idx].2, EntryType::Intention);

        let empty = merge_four_layers_within_budget(&[], &[], "", 100, 0, None, None);
        assert!(empty.fallback_insufficient);
        assert_eq!(empty.used_tokens, 0);
    }

    #[test]
    fn test_static_knowledge_cap_under_always_on_reserve() {
        let mut rc = L1HotCache::with_default_limits();
        let mut chunks = Vec::new();
        for i in 0..8u64 {
            let text = format!(
                "Remote cache entry number {i} holds distinct payload values for inspection."
            );
            chunks.push(make_chunk(700 + i, &text, 1, 0, &[1], 100));
        }
        rc.insert_chunks(&chunks, 3, false);
        let rsnap = rc.build_snapshot();
        let remote: Vec<(&CachedChunkMeta, &[[u8; 3]])> = rsnap
            .chunks
            .iter()
            .map(|m| (m, rsnap.chunk_pixels(m)))
            .collect();
        let local = vec![make_entry(
            "pin-cap",
            "Pinned anchor stays.",
            Depth::Surface,
            EntryType::Fact,
            5,
            true,
        )];
        let pack = merge_four_layers_within_budget(&local, &remote, "unmatched query", 100, 0, None, None);
        assert!(pack.used_tokens <= 100);
        assert!(find_item_idx(&pack.ordered_items, "Pinned anchor stays.").is_some());
        let mut static_tokens = 0usize;
        for (text, _, _, _) in &pack.ordered_items {
            if text.starts_with("Remote cache entry") {
                static_tokens += estimate_o200k_tokens(text);
            }
        }
        assert!(
            static_tokens <= 65,
            "static knowledge exceeded 65-token cap: {static_tokens}"
        );
        assert!(pack.remote_hits < 8);
    }

    #[test]
    fn test_digit_and_negation_conflict_preservation() {
        let local = vec![
            make_entry(
                "digit4",
                "The primary deployment target region uses 4 active nodes.",
                Depth::Surface,
                EntryType::Fact,
                3,
                false,
            ),
            make_entry(
                "digit8",
                "The primary deployment target region uses 8 active nodes.",
                Depth::Surface,
                EntryType::Fact,
                3,
                false,
            ),
            make_entry(
                "neg-pos",
                "The production service remains completely stable across every monitored region.",
                Depth::Surface,
                EntryType::Fact,
                3,
                false,
            ),
            make_entry(
                "neg-not",
                "The production service remains not completely stable across every monitored region.",
                Depth::Surface,
                EntryType::Fact,
                3,
                false,
            ),
        ];
        let pack = merge_four_layers_within_budget(
            &local,
            &[],
            "primary deployment target region active nodes production service stable monitored",
            100,
            0,
            None,
            None,
        );
        assert!(pack.used_tokens <= 100);
        assert!(pack
            .ordered_items
            .iter()
            .any(|(t, _, _, _)| t.contains("uses 4 active nodes")));
        assert!(pack
            .ordered_items
            .iter()
            .any(|(t, _, _, _)| t.contains("uses 8 active nodes")));
        assert!(pack
            .ordered_items
            .iter()
            .any(|(t, _, _, _)| t.contains("remains completely stable")));
        assert!(pack
            .ordered_items
            .iter()
            .any(|(t, _, _, _)| t.contains("remains not completely stable")));
    }

    #[test]
    fn test_layer2_overlap_indexing_survives_classification_filter() {
        let mut rc = L1HotCache::with_default_limits();
        rc.insert_chunks(
            &[
                make_chunk(901, "Restricted chunk alpha holds a private payload.", 1, 9, &[1], 400),
                make_chunk(902, "Widget schedule beta opens the maintenance window.", 1, 0, &[1], 200),
                make_chunk(903, "Gadget roster gamma closes after the audit.", 1, 0, &[1], 100),
            ],
            1,
            true,
        );
        let snap = rc.build_snapshot();
        let mut remote: Vec<(&CachedChunkMeta, &[[u8; 3]])> = snap
            .chunks
            .iter()
            .map(|m| (m, snap.chunk_pixels(m)))
            .collect();
        remote.sort_by_key(|(meta, _)| meta.chunk_id);
        assert_eq!(
            remote[0].0.classification, 9,
            "index 0 must be the filtered-out high-classification chunk"
        );

        let pack = merge_four_layers_within_budget(
            &[],
            &remote,
            "widget schedule gadget roster",
            100,
            0,
            None,
            None,
        );
        assert!(find_item_idx(&pack.ordered_items, "Widget schedule beta").is_some());
        assert!(find_item_idx(&pack.ordered_items, "Gadget roster gamma").is_some());
        assert!(find_item_idx(&pack.ordered_items, "Restricted chunk alpha").is_none());
        assert!(pack.remote_hits >= 2);
    }

    #[test]
    fn test_layer4_intention_longer_than_reserve_is_included() {
        let body = "雨の日の外出の話題が出たら折りたたみ傘を持っていくよう気にかけるつもりだ。";
        assert!(
            estimate_o200k_tokens(body) > ALWAYS_ON_RESERVE_TOKENS,
            "the regression needs an intention sentence longer than the 20-token reserve"
        );
        let local = vec![make_entry(
            "intent-umbrella",
            body,
            Depth::Surface,
            EntryType::Intention,
            5,
            false,
        )];
        let pack =
            merge_four_layers_within_budget(&local, &[], "雨の日の外出はどうする", 100, 0, None, None);
        assert!(pack.used_tokens <= 100);
        let idx = find_item_idx(&pack.ordered_items, "折りたたみ傘")
            .expect("an active intention longer than the reserve must reach Layer 4");
        assert_eq!(pack.ordered_items[idx].1, SlotRole::Intention);
        assert_eq!(pack.ordered_items[idx].2, EntryType::Intention);
    }
}
