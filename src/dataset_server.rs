//! L2 Knowledge Server for `babelea-minidora`.
//!
//! The module owns four things:
//!   1. the `.bshard` binary format (128 byte header plus six sections),
//!   2. the immutable `LoadedShard` with BM25 / trigger / repack retrieval,
//!   3. the zero-downtime `ShardRegistry` / `ShardRegistryHandle` hot-swap,
//!   4. the L2 TCP request loop that serves the registry.
//!
//! Everything is `std` only, contains no `unsafe`, and every parser path is
//! bounds checked so that corrupted input is reported instead of panicking.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::fs::OpenOptions;
use std::io::Write;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::babelea::parse_babelea_jsonl_line;
use crate::exoskeleton::{extract_content_units, split_clean_sentences, tokenize_search, SlotRole};
use crate::net_proto::{
    auth_proof_for_token, compress_rgb_lzss, constant_time_eq_32, crc32c, decompress_rgb_lzss,
    fnv1a64, AuthReq, AuthResp, ErrorResp, Frame, IngestReq, IngestResp, Opcode, PrefetchReq,
    PrefetchResp, RepackReq, RepackResp, TriggerReq, TriggerResp, VocabTriggerId, WireChunk,
    ERR_READ_ONLY, ERR_UNAUTHORIZED, FLAG_BUDGET_TRUNCATED, FLAG_COMPRESSED_RGB_LZSS,
    FLAG_HIGH_PRIORITY, FLAG_INSUFFICIENT_U4, FLAG_SHARD_EPOCH_CHANGED,
};
use crate::neveremem::estimate_o200k_tokens;
use crate::pnrlm4::pack_aligned_rgb3;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Magic bytes at the head of every `.bshard` file.
pub const SHARD_MAGIC: [u8; 4] = *b"BSHD";
/// On-disk format version understood by this module.
pub const SHARD_VERSION: u16 = 1;
/// Fixed header length in bytes.
pub const SHARD_HEADER_LEN: usize = 128;
/// `header.flags` bit 0: the RGB arena is LZSS compressed.
pub const FLAG_SHARD_RGB_LZSS: u16 = 0x0001;

const TERM_ENTRY_LEN: usize = 16;
const POSTING_LEN: usize = 8;
const TRIGGER_ENTRY_LEN: usize = 12;
const TRIGGER_POSTING_LEN: usize = 4;
const CHUNK_META_LEN: usize = 32;
const MAX_CLAUSE_BYTES: usize = 144;
const MAX_TRIGGERS_PER_CHUNK: usize = 16;
/// Byte windows excluded from the header CRC (the CRC field itself lives there).
const CRC_GAP_START: usize = 28;
const CRC_GAP_END: usize = 32;
/// Arenas larger than this are candidates for LZSS compression.
const COMPRESS_ARENA_THRESHOLD: usize = 1 << 20;

const ROLE_CURRENT: u8 = 0;
const ROLE_PAST: u8 = 1;
const ROLE_INTENTION: u8 = 2;

// ---------------------------------------------------------------------------
// Little-endian primitives
// ---------------------------------------------------------------------------

fn put_u16(buf: &mut [u8], off: usize, value: u16) {
    if let Some(slot) = buf.get_mut(off..off + 2) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

fn put_u32(buf: &mut [u8], off: usize, value: u32) {
    if let Some(slot) = buf.get_mut(off..off + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

fn put_u64(buf: &mut [u8], off: usize, value: u64) {
    if let Some(slot) = buf.get_mut(off..off + 8) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

fn get_u16(buf: &[u8], off: usize) -> u16 {
    let mut raw = [0u8; 2];
    if let Some(slot) = buf.get(off..off + 2) {
        raw.copy_from_slice(slot);
    }
    u16::from_le_bytes(raw)
}

fn get_u32(buf: &[u8], off: usize) -> u32 {
    let mut raw = [0u8; 4];
    if let Some(slot) = buf.get(off..off + 4) {
        raw.copy_from_slice(slot);
    }
    u32::from_le_bytes(raw)
}

fn get_u64(buf: &[u8], off: usize) -> u64 {
    let mut raw = [0u8; 8];
    if let Some(slot) = buf.get(off..off + 8) {
        raw.copy_from_slice(slot);
    }
    u64::from_le_bytes(raw)
}

fn byte_at(buf: &[u8], off: usize) -> u8 {
    buf.get(off).copied().unwrap_or(0)
}

fn slice_of(raw: &[u8], start: u64, end: u64) -> Result<&[u8], String> {
    if start > end {
        return Err("invalid section range".to_string());
    }
    if end > raw.len() as u64 {
        return Err("section ends beyond the file".to_string());
    }
    Ok(&raw[start as usize..end as usize])
}

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------

/// Fixed 128 byte little-endian `.bshard` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub domain_id: u16,
    pub flags: u16,
    pub reserved0: u16,
    pub shard_epoch: u32,
    pub chunk_count: u32,
    pub term_count: u32,
    pub trigger_count: u32,
    pub header_crc32c: u32,
    pub content_fnv1a64: u64,
    pub term_dict_off: u64,
    pub bm25_post_off: u64,
    pub trig_dict_off: u64,
    pub trig_post_off: u64,
    pub chunk_meta_off: u64,
    pub rgb_arena_off: u64,
    pub total_byte_len: u64,
    pub reserved1: [u8; 32],
}

impl ShardHeader {
    /// Serializes the header to its fixed on-disk representation.
    pub fn to_bytes(&self) -> [u8; SHARD_HEADER_LEN] {
        let mut out = [0u8; SHARD_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        put_u16(&mut out, 4, self.version);
        put_u16(&mut out, 6, self.domain_id);
        put_u16(&mut out, 8, self.flags);
        put_u16(&mut out, 10, self.reserved0);
        put_u32(&mut out, 12, self.shard_epoch);
        put_u32(&mut out, 16, self.chunk_count);
        put_u32(&mut out, 20, self.term_count);
        put_u32(&mut out, 24, self.trigger_count);
        put_u32(&mut out, 28, self.header_crc32c);
        put_u64(&mut out, 32, self.content_fnv1a64);
        put_u64(&mut out, 40, self.term_dict_off);
        put_u64(&mut out, 48, self.bm25_post_off);
        put_u64(&mut out, 56, self.trig_dict_off);
        put_u64(&mut out, 64, self.trig_post_off);
        put_u64(&mut out, 72, self.chunk_meta_off);
        put_u64(&mut out, 80, self.rgb_arena_off);
        put_u64(&mut out, 88, self.total_byte_len);
        out[96..128].copy_from_slice(&self.reserved1);
        out
    }

    /// Parses a header from the first 128 bytes of a shard.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < SHARD_HEADER_LEN {
            return Err(format!(
                "shard header needs {} bytes but got {}",
                SHARD_HEADER_LEN,
                raw.len()
            ));
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&raw[0..4]);
        let mut reserved1 = [0u8; 32];
        reserved1.copy_from_slice(&raw[96..128]);
        Ok(Self {
            magic,
            version: get_u16(raw, 4),
            domain_id: get_u16(raw, 6),
            flags: get_u16(raw, 8),
            reserved0: get_u16(raw, 10),
            shard_epoch: get_u32(raw, 12),
            chunk_count: get_u32(raw, 16),
            term_count: get_u32(raw, 20),
            trigger_count: get_u32(raw, 24),
            header_crc32c: get_u32(raw, 28),
            content_fnv1a64: get_u64(raw, 32),
            term_dict_off: get_u64(raw, 40),
            bm25_post_off: get_u64(raw, 48),
            trig_dict_off: get_u64(raw, 56),
            trig_post_off: get_u64(raw, 64),
            chunk_meta_off: get_u64(raw, 72),
            rgb_arena_off: get_u64(raw, 80),
            total_byte_len: get_u64(raw, 88),
            reserved1,
        })
    }

    /// Recomputes and stores `header_crc32c` over bytes `0..28` plus `32..128`.
    pub fn seal(&mut self) {
        self.header_crc32c = self.computed_crc32c();
    }

    fn computed_crc32c(&self) -> u32 {
        let bytes = self.to_bytes();
        let mut covered = Vec::with_capacity(SHARD_HEADER_LEN - 4);
        covered.extend_from_slice(&bytes[..CRC_GAP_START]);
        covered.extend_from_slice(&bytes[CRC_GAP_END..]);
        crc32c(&covered)
    }

    /// True when the stored CRC matches the recomputed one.
    pub fn verify_crc32c(&self) -> bool {
        self.computed_crc32c() == self.header_crc32c
    }
}

// ---------------------------------------------------------------------------
// Chunk metadata (32 bytes per chunk)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct ChunkMeta {
    chunk_id: u64,
    token_cost: u16,
    access_tier: u8,
    classification: u8,
    role: u8,
    trigger_count: u8,
    rgb_offset: u32,
    rgb_len: u32,
    base_score_q16: u16,
    field_flags: u16,
    trigger_list_off: u32,
}

impl ChunkMeta {
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.chunk_id.to_le_bytes());
        out.extend_from_slice(&self.token_cost.to_le_bytes());
        out.push(self.access_tier);
        out.push(self.classification);
        out.push(self.role);
        out.push(self.trigger_count);
        out.extend_from_slice(&[0u8, 0u8]);
        out.extend_from_slice(&self.rgb_offset.to_le_bytes());
        out.extend_from_slice(&self.rgb_len.to_le_bytes());
        out.extend_from_slice(&self.base_score_q16.to_le_bytes());
        out.extend_from_slice(&self.field_flags.to_le_bytes());
        out.extend_from_slice(&self.trigger_list_off.to_le_bytes());
    }

    fn decode(raw: &[u8]) -> Self {
        Self {
            chunk_id: get_u64(raw, 0),
            token_cost: get_u16(raw, 8),
            access_tier: byte_at(raw, 10),
            classification: byte_at(raw, 11),
            role: byte_at(raw, 12),
            trigger_count: byte_at(raw, 13),
            rgb_offset: get_u32(raw, 16),
            rgb_len: get_u32(raw, 20),
            base_score_q16: get_u16(raw, 24),
            field_flags: get_u16(raw, 26),
            trigger_list_off: get_u32(raw, 28),
        }
    }
}

// ---------------------------------------------------------------------------
// Role helpers
// ---------------------------------------------------------------------------

fn role_code_of(role: &SlotRole) -> u8 {
    match role {
        SlotRole::CurrentFact => ROLE_CURRENT,
        SlotRole::PastFact => ROLE_PAST,
        SlotRole::Intention => ROLE_INTENTION,
    }
}

fn role_of_code(code: u8) -> SlotRole {
    match code {
        ROLE_PAST => SlotRole::PastFact,
        ROLE_INTENTION => SlotRole::Intention,
        _ => SlotRole::CurrentFact,
    }
}

fn looks_intentional(text: &str) -> bool {
    const ENDINGS: [&str; 11] = [
        "たい",
        "予定",
        "予定だ",
        "予定です",
        "つもり",
        "つもりだ",
        "つもりです",
        "方針",
        "だろう",
        "よう気にかける",
        "ようにする",
    ];
    let trimmed = text.trim().trim_end_matches('。').trim_end();
    ENDINGS.iter().any(|ending| trimmed.ends_with(ending))
}

// ---------------------------------------------------------------------------
// Text stripping and clause splitting
// ---------------------------------------------------------------------------

/// Removes frontmatter, headings and inline labels, keeping a per-line role hint.
fn strip_markup(raw: &str) -> Vec<(String, Option<SlotRole>)> {
    let mut out: Vec<(String, Option<SlotRole>)> = Vec::new();
    let mut in_frontmatter = false;
    let mut first_nonempty = true;
    for line in raw.lines() {
        let line = line.trim_start_matches('\u{feff}');
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if first_nonempty {
            first_nonempty = false;
            if trimmed == "---" {
                in_frontmatter = true;
                continue;
            }
        }
        if in_frontmatter {
            if trimmed == "---" {
                in_frontmatter = false;
            }
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        let mut role: Option<SlotRole> = None;
        let mut body = trimmed.to_string();
        if body.contains("[CURRENT]") {
            role = Some(SlotRole::CurrentFact);
            body = body.replace("[CURRENT]", " ");
        }
        if body.contains("[PAST]") {
            role = Some(SlotRole::PastFact);
            body = body.replace("[PAST]", " ");
        }
        body = body
            .replace("<|endoftext|>", " ")
            .replace("根拠:", " ")
            .replace("記憶:", " ");
        let body = body.trim();
        if body.is_empty() {
            continue;
        }
        out.push((body.to_string(), role));
    }
    out
}

/// Strips markup and joins the result, returning the first explicit role label.
fn sanitize_text(raw: &str) -> (String, Option<SlotRole>) {
    let mut joined = String::new();
    let mut first_role: Option<SlotRole> = None;
    for (text, role) in strip_markup(raw) {
        if !joined.is_empty() {
            joined.push('\n');
        }
        joined.push_str(&text);
        if first_role.is_none() {
            first_role = role;
        }
    }
    (joined, first_role)
}

fn flush_clause(current: &mut String, out: &mut Vec<String>) {
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    current.clear();
}

/// Splits one sentence into atomic UTF-8 safe clauses of at most 144 bytes.
fn clause_pieces(sentence: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in sentence.chars() {
        if ch == '\n' || ch == '\r' {
            flush_clause(&mut current, &mut out);
            continue;
        }
        if current.len() + ch.len_utf8() > MAX_CLAUSE_BYTES {
            flush_clause(&mut current, &mut out);
        }
        current.push(ch);
        if matches!(ch, '。' | '！' | '？' | '!' | '?' | '；' | ';' | '．' | '、' | ',' | '：') {
            current.pop();
            flush_clause(&mut current, &mut out);
        }
    }
    flush_clause(&mut current, &mut out);
    out
}

fn chunk_id_for(domain_id: u16, index: usize) -> u64 {
    ((domain_id as u64) << 48) | (index as u64 & 0x0000_FFFF_FFFF_FFFF)
}

// ---------------------------------------------------------------------------
// Shard building
// ---------------------------------------------------------------------------

/// One corpus document fed into [`build_shard_bytes`].
#[derive(Clone, Debug)]
pub struct ShardBuildInput {
    pub text: String,
    pub keywords: Vec<String>,
    pub role: SlotRole,
    pub access_tier: u8,
    pub doc_id: String,
}

/// Summary of a produced shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardBuildStats {
    pub domain_id: u16,
    pub shard_epoch: u32,
    pub chunk_count: u32,
    pub term_count: u32,
    pub trigger_count: u32,
    pub byte_len: usize,
    pub content_fnv1a64: u64,
}

struct ChunkDraft {
    text: String,
    keywords: Vec<String>,
    role: u8,
    access_tier: u8,
    classification: u8,
    token_cost: u16,
    pixels: Vec<[u8; 3]>,
}

fn push_draft(
    drafts: &mut Vec<ChunkDraft>,
    text: &str,
    role: u8,
    access_tier: u8,
    classification: u8,
    keywords: Vec<String>,
) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let token_cost = estimate_o200k_tokens(trimmed).max(1).min(u16::MAX as usize) as u16;
    drafts.push(ChunkDraft {
        text: trimmed.to_string(),
        keywords,
        role,
        access_tier,
        classification,
        token_cost,
        pixels: pack_aligned_rgb3(trimmed),
    });
}

fn push_trigger(list: &mut Vec<u32>, trigger: u32) {
    if list.len() < MAX_TRIGGERS_PER_CHUNK && !list.contains(&trigger) {
        list.push(trigger);
    }
}

fn add_posting(
    map: &mut BTreeMap<u64, Vec<(u32, u16, u16)>>,
    term_hash: u64,
    chunk_idx: u32,
    tf_q16: u16,
    field_flags: u16,
) {
    let list = map.entry(term_hash).or_default();
    match list.last_mut() {
        Some(last) if last.0 == chunk_idx => {
            last.1 = last.1.saturating_add(tf_q16);
            last.2 |= field_flags;
        }
        _ => list.push((chunk_idx, tf_q16, field_flags)),
    }
}

/// Compiles UTF-8 corpus inputs into the `.bshard` byte image.
pub fn build_shard_bytes(
    domain_id: u16,
    shard_epoch: u32,
    inputs: &[ShardBuildInput],
) -> Result<(Vec<u8>, ShardBuildStats), String> {
    let docs: Vec<(&ShardBuildInput, u8)> = inputs
        .iter()
        .map(|input| (input, input.access_tier))
        .collect();
    build_shard_bytes_classified(domain_id, shard_epoch, &docs, 0)
}

fn build_shard_bytes_classified(
    domain_id: u16,
    shard_epoch: u32,
    docs: &[(&ShardBuildInput, u8)],
    chunk_index_base: usize,
) -> Result<(Vec<u8>, ShardBuildStats), String> {
    let mut drafts: Vec<ChunkDraft> = Vec::new();

    for &(input, classification) in docs {
        let base_role = role_code_of(&input.role);
        let first_of_input = drafts.len();
        let mut pending_keywords = true;
        for (unit_text, label) in strip_markup(&input.text) {
            let labelled = label.is_some();
            let unit_role = match &label {
                Some(slot_role) => role_code_of(slot_role),
                None => base_role,
            };
            for sentence in split_clean_sentences(&unit_text) {
                for piece in clause_pieces(&sentence) {
                    if piece.chars().count() < 2 {
                        continue;
                    }
                    let chunk_role = if !labelled && looks_intentional(&piece) {
                        ROLE_INTENTION
                    } else {
                        unit_role
                    };
                    let keywords = if pending_keywords {
                        pending_keywords = false;
                        input.keywords.clone()
                    } else {
                        Vec::new()
                    };
                    push_draft(
                        &mut drafts,
                        &piece,
                        chunk_role,
                        input.access_tier,
                        classification,
                        keywords,
                    );
                }
            }
        }
        if drafts.len() == first_of_input {
            let (clean, _role) = sanitize_text(&input.text);
            push_draft(
                &mut drafts,
                &clean,
                base_role,
                input.access_tier,
                classification,
                input.keywords.clone(),
            );
        }
    }

    if drafts.is_empty() {
        return Err("refusing to build a shard with no indexable chunks".to_string());
    }

    let mut term_map: BTreeMap<u64, Vec<(u32, u16, u16)>> = BTreeMap::new();
    let mut trigger_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut metas: Vec<ChunkMeta> = Vec::with_capacity(drafts.len());
    let mut chunk_triggers: Vec<Vec<u32>> = Vec::with_capacity(drafts.len());
    let mut arena: Vec<[u8; 3]> = Vec::new();

    for (index, draft) in drafts.iter().enumerate() {
        let chunk_idx = index as u32;
        let tokens = tokenize_search(&draft.text);
        let token_len = tokens.len().max(1) as u64;
        let mut term_freq: BTreeMap<u64, u32> = BTreeMap::new();
        for token in &tokens {
            *term_freq.entry(fnv1a64(token.as_bytes())).or_insert(0) += 1;
        }
        for (term_hash, count) in &term_freq {
            let tf_q16 = (((*count as u64) * 65535) / token_len).min(65535) as u16;
            add_posting(&mut term_map, *term_hash, chunk_idx, tf_q16, 1);
        }
        for keyword in &draft.keywords {
            for token in tokenize_search(keyword) {
                add_posting(&mut term_map, fnv1a64(token.as_bytes()), chunk_idx, 32768, 3);
            }
        }

        let mut triggers: Vec<u32> = Vec::new();
        push_trigger(
            &mut triggers,
            VocabTriggerId::from_content_unit(&draft.text).0,
        );
        if let Some(first_pixel) = draft.pixels.first() {
            push_trigger(&mut triggers, VocabTriggerId::from_rgb(*first_pixel).0);
        }
        for unit in extract_content_units(&draft.text) {
            if triggers.len() >= MAX_TRIGGERS_PER_CHUNK {
                break;
            }
            push_trigger(&mut triggers, VocabTriggerId::from_content_unit(&unit).0);
        }
        for keyword in &draft.keywords {
            if triggers.len() >= MAX_TRIGGERS_PER_CHUNK {
                break;
            }
            push_trigger(
                &mut triggers,
                VocabTriggerId::from_content_unit(keyword).0,
            );
        }
        for trigger in &triggers {
            trigger_map.entry(*trigger).or_default().push(chunk_idx);
        }

        let rgb_offset = arena.len() as u32;
        arena.extend_from_slice(&draft.pixels);
        metas.push(ChunkMeta {
            chunk_id: chunk_id_for(domain_id, chunk_index_base + index),
            token_cost: draft.token_cost,
            access_tier: draft.access_tier,
            classification: draft.classification,
            role: draft.role,
            trigger_count: triggers.len() as u8,
            rgb_offset,
            rgb_len: draft.pixels.len() as u32,
            base_score_q16: 0,
            field_flags: 0,
            trigger_list_off: 0,
        });
        chunk_triggers.push(triggers);
    }

    let mut term_dict: Vec<u8> = Vec::with_capacity(term_map.len() * TERM_ENTRY_LEN);
    let mut bm25_blob: Vec<u8> = Vec::new();
    for (term_hash, postings) in &term_map {
        let posting_offset = bm25_blob.len() as u32;
        for (chunk_idx, tf_q16, field_flags) in postings {
            bm25_blob.extend_from_slice(&chunk_idx.to_le_bytes());
            bm25_blob.extend_from_slice(&tf_q16.to_le_bytes());
            bm25_blob.extend_from_slice(&field_flags.to_le_bytes());
        }
        term_dict.extend_from_slice(&term_hash.to_le_bytes());
        term_dict.extend_from_slice(&posting_offset.to_le_bytes());
        term_dict.extend_from_slice(&(postings.len() as u32).to_le_bytes());
    }

    let mut trigger_dict: Vec<u8> = Vec::with_capacity(trigger_map.len() * TRIGGER_ENTRY_LEN);
    let mut trigger_blob: Vec<u8> = Vec::new();
    for (trigger_id, chunk_list) in &trigger_map {
        let posting_offset = trigger_blob.len() as u32;
        for chunk_idx in chunk_list {
            trigger_blob.extend_from_slice(&chunk_idx.to_le_bytes());
        }
        trigger_dict.extend_from_slice(&trigger_id.to_le_bytes());
        trigger_dict.extend_from_slice(&posting_offset.to_le_bytes());
        trigger_dict.extend_from_slice(&(chunk_list.len() as u32).to_le_bytes());
    }

    let mut meta_table: Vec<u8> = Vec::with_capacity(metas.len() * CHUNK_META_LEN);
    let mut trigger_lists: Vec<u8> = Vec::new();
    for (index, meta) in metas.iter_mut().enumerate() {
        let triggers = &chunk_triggers[index];
        meta.trigger_list_off = trigger_lists.len() as u32;
        meta.trigger_count = triggers.len() as u8;
        for trigger in triggers {
            trigger_lists.extend_from_slice(&trigger.to_le_bytes());
        }
        meta.encode(&mut meta_table);
    }

    let mut arena_bytes: Vec<u8> = Vec::with_capacity(arena.len() * 3);
    for pixel in &arena {
        arena_bytes.extend_from_slice(pixel);
    }
    let mut flags: u16 = 0;
    if arena_bytes.len() > COMPRESS_ARENA_THRESHOLD {
        let packed = compress_rgb_lzss(&arena);
        if packed.len() < arena_bytes.len() {
            arena_bytes = packed;
            flags |= FLAG_SHARD_RGB_LZSS;
        }
    }

    let term_dict_off = SHARD_HEADER_LEN as u64;
    let bm25_post_off = term_dict_off + term_dict.len() as u64;
    let trig_dict_off = bm25_post_off + bm25_blob.len() as u64;
    let trig_post_off = trig_dict_off + trigger_dict.len() as u64;
    let chunk_meta_off = trig_post_off + trigger_blob.len() as u64;
    let rgb_arena_off = chunk_meta_off + (meta_table.len() + trigger_lists.len()) as u64;
    let total_byte_len = rgb_arena_off + arena_bytes.len() as u64;

    let mut out: Vec<u8> = Vec::with_capacity(total_byte_len as usize);
    out.extend_from_slice(&[0u8; SHARD_HEADER_LEN]);
    out.extend_from_slice(&term_dict);
    out.extend_from_slice(&bm25_blob);
    out.extend_from_slice(&trigger_dict);
    out.extend_from_slice(&trigger_blob);
    out.extend_from_slice(&meta_table);
    out.extend_from_slice(&trigger_lists);
    out.extend_from_slice(&arena_bytes);

    let content_fnv = fnv1a64(&out[SHARD_HEADER_LEN..]);
    let mut header = ShardHeader {
        magic: SHARD_MAGIC,
        version: SHARD_VERSION,
        domain_id,
        flags,
        reserved0: 0,
        shard_epoch,
        chunk_count: metas.len() as u32,
        term_count: term_map.len() as u32,
        trigger_count: trigger_map.len() as u32,
        header_crc32c: 0,
        content_fnv1a64: content_fnv,
        term_dict_off,
        bm25_post_off,
        trig_dict_off,
        trig_post_off,
        chunk_meta_off,
        rgb_arena_off,
        total_byte_len,
        reserved1: [0u8; 32],
    };
    header.seal();
    out[..SHARD_HEADER_LEN].copy_from_slice(&header.to_bytes());

    let stats = ShardBuildStats {
        domain_id,
        shard_epoch,
        chunk_count: metas.len() as u32,
        term_count: term_map.len() as u32,
        trigger_count: trigger_map.len() as u32,
        byte_len: out.len(),
        content_fnv1a64: content_fnv,
    };
    Ok((out, stats))
}

fn atomic_tmp_path(out_path: &Path) -> PathBuf {
    let mut os = out_path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn ingest_path(path: &Path, out: &mut Vec<ShardBuildInput>) -> Result<(), String> {
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(path)
            .map_err(|err| format!("read_dir {}: {}", path.display(), err))?
        {
            let entry = entry.map_err(|err| format!("read_dir entry: {}", err))?;
            entries.push(entry.path());
        }
        entries.sort();
        for entry in entries {
            ingest_path(&entry, out)?;
        }
        return Ok(());
    }
    if !path.is_file() {
        return Ok(());
    }
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "jsonl" | "json" => {
            let text = fs::read_to_string(path)
                .map_err(|err| format!("read corpus {}: {}", path.display(), err))?;
            for (line_number, line) in text.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let record = match parse_babelea_jsonl_line(line) {
                    Ok(record) => record,
                    Err(_) => continue,
                };
                if record.abstain
                    || record.pack.trim().is_empty()
                    || record.pack.contains(crate::babelea::INSUFFICIENT_MARKER)
                {
                    continue;
                }
                out.push(ShardBuildInput {
                    text: record.pack,
                    keywords: Vec::new(),
                    role: SlotRole::CurrentFact,
                    access_tier: 0,
                    doc_id: format!("{}#{}", path.display(), line_number),
                });
            }
        }
        "txt" | "md" | "" => {
            let text = fs::read_to_string(path)
                .map_err(|err| format!("read corpus {}: {}", path.display(), err))?;
            if text.trim().is_empty() {
                return Ok(());
            }
            out.push(ShardBuildInput {
                text,
                keywords: Vec::new(),
                role: SlotRole::CurrentFact,
                access_tier: 0,
                doc_id: path.display().to_string(),
            });
        }
        _ => {}
    }
    Ok(())
}

/// Builds a shard from a `.jsonl` / `.txt` / `.md` file, or a directory of them,
/// and writes it atomically through `<out>.tmp` plus `fs::rename`.
pub fn build_shard_from_corpus(
    corpus_path: &Path,
    domain_id: u16,
    shard_epoch: u32,
    out_path: &Path,
) -> Result<ShardBuildStats, String> {
    let mut inputs: Vec<ShardBuildInput> = Vec::new();
    ingest_path(corpus_path, &mut inputs)?;
    if inputs.is_empty() {
        return Err(format!(
            "no indexable corpus content under {}",
            corpus_path.display()
        ));
    }
    let (bytes, stats) = build_shard_bytes(domain_id, shard_epoch, &inputs)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("create {}: {}", parent.display(), err))?;
        }
    }
    let tmp_path = atomic_tmp_path(out_path);
    fs::write(&tmp_path, &bytes)
        .map_err(|err| format!("write {}: {}", tmp_path.display(), err))?;
    if let Err(err) = fs::rename(&tmp_path, out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "rename {} -> {}: {}",
            tmp_path.display(),
            out_path.display(),
            err
        ));
    }
    Ok(stats)
}

// ---------------------------------------------------------------------------
// Loaded shard
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct TermEntry {
    #[allow(dead_code)]
    term_hash64: u64,
    posting_offset: u32,
    doc_freq: u32,
}

#[derive(Clone, Copy, Debug)]
struct Bm25Posting {
    chunk_idx: u32,
    tf_norm_q16: u16,
    field_flags: u16,
}

#[derive(Clone, Copy, Debug)]
struct TriggerEntry {
    #[allow(dead_code)]
    trigger_id: u32,
    trig_post_offset: u32,
    count: u32,
}

/// Immutable, fully validated shard image with its search indices.
pub struct LoadedShard {
    header: ShardHeader,
    metas: Vec<ChunkMeta>,
    chunk_triggers: Vec<Vec<u32>>,
    terms: Vec<TermEntry>,
    term_index: HashMap<u64, usize>,
    postings: Vec<Bm25Posting>,
    trigger_entries: Vec<TriggerEntry>,
    trigger_index: HashMap<u32, usize>,
    trigger_postings: Vec<u32>,
    pixels: Vec<[u8; 3]>,
}

impl LoadedShard {
    /// Reads a shard file from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|err| format!("read {}: {}", path.display(), err))?;
        Self::load_from_bytes(&bytes).map_err(|err| format!("{}: {}", path.display(), err))
    }

    /// Validates and parses an in-memory shard image. Never panics on garbage.
    pub fn load_from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < SHARD_HEADER_LEN {
            return Err(format!("shard too short: {} bytes", raw.len()));
        }
        let header = ShardHeader::from_bytes(&raw[..SHARD_HEADER_LEN])?;
        if header.magic != SHARD_MAGIC {
            return Err("bad shard magic".to_string());
        }
        if header.version != SHARD_VERSION {
            return Err(format!("unsupported shard version {}", header.version));
        }
        if !header.verify_crc32c() {
            return Err("header crc32c mismatch".to_string());
        }
        if header.total_byte_len != raw.len() as u64 {
            return Err(format!(
                "total_byte_len {} does not match file length {}",
                header.total_byte_len,
                raw.len()
            ));
        }
        let content_fnv = fnv1a64(&raw[SHARD_HEADER_LEN..]);
        if content_fnv != header.content_fnv1a64 {
            return Err("content fnv1a64 mismatch".to_string());
        }

        let mut previous = SHARD_HEADER_LEN as u64;
        for offset in [
            header.term_dict_off,
            header.bm25_post_off,
            header.trig_dict_off,
            header.trig_post_off,
            header.chunk_meta_off,
            header.rgb_arena_off,
            header.total_byte_len,
        ] {
            if offset < previous || offset > raw.len() as u64 {
                return Err("section offsets are not monotonic".to_string());
            }
            previous = offset;
        }

        let chunk_count = header.chunk_count as usize;
        let term_count = header.term_count as usize;
        let trigger_count = header.trigger_count as usize;

        let term_section = slice_of(raw, header.term_dict_off, header.bm25_post_off)?;
        let posting_section = slice_of(raw, header.bm25_post_off, header.trig_dict_off)?;
        let trigger_section = slice_of(raw, header.trig_dict_off, header.trig_post_off)?;
        let trigger_posting_section = slice_of(raw, header.trig_post_off, header.chunk_meta_off)?;
        let meta_section = slice_of(raw, header.chunk_meta_off, header.rgb_arena_off)?;
        let arena_section = slice_of(raw, header.rgb_arena_off, header.total_byte_len)?;

        let term_len = term_count
            .checked_mul(TERM_ENTRY_LEN)
            .ok_or("term_count overflow")?;
        if term_section.len() < term_len {
            return Err("term dictionary truncated".to_string());
        }
        let posting_len = posting_section.len() / POSTING_LEN;
        let mut terms: Vec<TermEntry> = Vec::with_capacity(term_count);
        let mut term_index: HashMap<u64, usize> = HashMap::with_capacity(term_count);
        for index in 0..term_count {
            let base = index * TERM_ENTRY_LEN;
            let term_hash64 = get_u64(term_section, base);
            let posting_offset = get_u32(term_section, base + 8);
            let doc_freq = get_u32(term_section, base + 12);
            if !(posting_offset as u64).is_multiple_of(POSTING_LEN as u64) {
                return Err("posting offset is not entry aligned".to_string());
            }
            let start = posting_offset as usize / POSTING_LEN;
            let end = start
                .checked_add(doc_freq as usize)
                .ok_or("posting range overflow")?;
            if end > posting_len {
                return Err("posting range exceeds the posting blob".to_string());
            }
            term_index.insert(term_hash64, terms.len());
            terms.push(TermEntry {
                term_hash64,
                posting_offset,
                doc_freq,
            });
        }

        let mut postings: Vec<Bm25Posting> = Vec::with_capacity(posting_len);
        for index in 0..posting_len {
            let base = index * POSTING_LEN;
            let chunk_idx = get_u32(posting_section, base);
            if chunk_idx as usize >= chunk_count {
                return Err("posting references a chunk outside the shard".to_string());
            }
            postings.push(Bm25Posting {
                chunk_idx,
                tf_norm_q16: get_u16(posting_section, base + 4),
                field_flags: get_u16(posting_section, base + 6),
            });
        }

        let trigger_len = trigger_count
            .checked_mul(TRIGGER_ENTRY_LEN)
            .ok_or("trigger_count overflow")?;
        if trigger_section.len() < trigger_len {
            return Err("trigger dictionary truncated".to_string());
        }
        let trigger_posting_len = trigger_posting_section.len() / TRIGGER_POSTING_LEN;
        let mut trigger_entries: Vec<TriggerEntry> = Vec::with_capacity(trigger_count);
        let mut trigger_index: HashMap<u32, usize> = HashMap::with_capacity(trigger_count);
        for index in 0..trigger_count {
            let base = index * TRIGGER_ENTRY_LEN;
            let trigger_id = get_u32(trigger_section, base);
            let trig_post_offset = get_u32(trigger_section, base + 4);
            let count = get_u32(trigger_section, base + 8);
            if !(trig_post_offset as u64).is_multiple_of(TRIGGER_POSTING_LEN as u64) {
                return Err("trigger offset is not entry aligned".to_string());
            }
            let start = trig_post_offset as usize / TRIGGER_POSTING_LEN;
            let end = start
                .checked_add(count as usize)
                .ok_or("trigger range overflow")?;
            if end > trigger_posting_len {
                return Err("trigger range exceeds the trigger blob".to_string());
            }
            trigger_index.insert(trigger_id, trigger_entries.len());
            trigger_entries.push(TriggerEntry {
                trigger_id,
                trig_post_offset,
                count,
            });
        }

        let mut trigger_postings: Vec<u32> = Vec::with_capacity(trigger_posting_len);
        for index in 0..trigger_posting_len {
            let chunk_idx = get_u32(trigger_posting_section, index * TRIGGER_POSTING_LEN);
            if chunk_idx as usize >= chunk_count {
                return Err("trigger posting references a missing chunk".to_string());
            }
            trigger_postings.push(chunk_idx);
        }

        let table_len = chunk_count
            .checked_mul(CHUNK_META_LEN)
            .ok_or("chunk_count overflow")?;
        if meta_section.len() < table_len {
            return Err("chunk metadata table truncated".to_string());
        }
        let mut metas: Vec<ChunkMeta> = Vec::with_capacity(chunk_count);
        let mut pixel_high_water = 0u64;
        for index in 0..chunk_count {
            let meta = ChunkMeta::decode(&meta_section[index * CHUNK_META_LEN..]);
            let pixel_end = meta.rgb_offset as u64 + meta.rgb_len as u64;
            pixel_high_water = pixel_high_water.max(pixel_end);
            let list_end = table_len as u64
                + meta.trigger_list_off as u64
                + meta.trigger_count as u64 * TRIGGER_POSTING_LEN as u64;
            if list_end > meta_section.len() as u64 {
                return Err("chunk trigger list exceeds the metadata section".to_string());
            }
            metas.push(meta);
        }
        if pixel_high_water > (1 << 28) {
            return Err("rgb arena is implausibly large".to_string());
        }

        let mut chunk_triggers: Vec<Vec<u32>> = Vec::with_capacity(chunk_count);
        for meta in &metas {
            let base = table_len + meta.trigger_list_off as usize;
            let mut triggers = Vec::with_capacity(meta.trigger_count as usize);
            for index in 0..meta.trigger_count as usize {
                triggers.push(get_u32(meta_section, base + index * TRIGGER_POSTING_LEN));
            }
            chunk_triggers.push(triggers);
        }

        let pixels: Vec<[u8; 3]> = if header.flags & FLAG_SHARD_RGB_LZSS != 0 {
            decompress_rgb_lzss(arena_section, pixel_high_water as usize)
                .map_err(|err| format!("rgb lzss decode failed: {}", err))?
        } else {
            if arena_section.len() % 3 != 0 {
                return Err("rgb arena is not a multiple of three bytes".to_string());
            }
            let count = arena_section.len() / 3;
            if pixel_high_water > count as u64 {
                return Err("rgb arena is shorter than chunk metadata claims".to_string());
            }
            let mut pixels: Vec<[u8; 3]> = Vec::with_capacity(count);
            for index in 0..count {
                let base = index * 3;
                pixels.push([
                    arena_section[base],
                    arena_section[base + 1],
                    arena_section[base + 2],
                ]);
            }
            pixels
        };

        Ok(Self {
            header,
            metas,
            chunk_triggers,
            terms,
            term_index,
            postings,
            trigger_entries,
            trigger_index,
            trigger_postings,
            pixels,
        })
    }

    pub fn domain_id(&self) -> u16 {
        self.header.domain_id
    }

    pub fn shard_epoch(&self) -> u32 {
        self.header.shard_epoch
    }

    pub fn chunk_count(&self) -> u32 {
        self.header.chunk_count
    }

    pub fn content_fnv1a64(&self) -> u64 {
        self.header.content_fnv1a64
    }

    fn wire_chunk(&self, index: usize, score_q16: u16) -> WireChunk {
        let meta = match self.metas.get(index) {
            Some(meta) => *meta,
            None => {
                return WireChunk {
                    chunk_id: 0,
                    domain_id: self.header.domain_id,
                    role: SlotRole::CurrentFact,
                    classification: 0,
                    token_cost: 0,
                    score_q16: 0,
                    raw_trim_len: 0,
                    trigger_ids: Vec::new(),
                    aligned_pixels: Vec::new(),
                }
            }
        };
        let start = meta.rgb_offset as usize;
        let end = start.saturating_add(meta.rgb_len as usize);
        let aligned_pixels = if start <= self.pixels.len() {
            self.pixels
                .get(start..end.min(self.pixels.len()))
                .map(|slice| slice.to_vec())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let trigger_ids = self
            .chunk_triggers
            .get(index)
            .map(|triggers| triggers.iter().map(|id| VocabTriggerId(*id)).collect())
            .unwrap_or_default();
        // `meta.rgb_len` counts PIXELS (3 bytes each), not bytes.
        let mut raw_bytes = aligned_pixels.len() * 3;
        // Trim up to 2 trailing ASCII spaces added by `align_utf8_rgb3`.
        let mut trimmed = 0usize;
        while raw_bytes > 0 && trimmed < 2 {
            let p = (raw_bytes - 1) / 3;
            let b = (raw_bytes - 1) % 3;
            if aligned_pixels[p][b] == b' ' {
                raw_bytes -= 1;
                trimmed += 1;
            } else {
                break;
            }
        }
        let raw_trim_len = raw_bytes.min(u16::MAX as usize) as u16;
        WireChunk {
            chunk_id: meta.chunk_id,
            domain_id: self.header.domain_id,
            role: role_of_code(meta.role),
            classification: meta.classification,
            token_cost: meta.token_cost,
            score_q16,
            raw_trim_len,
            trigger_ids,
            aligned_pixels,
        }
    }

    fn accumulate_terms(&self, text: &str, weight: f32, acc: &mut HashMap<u32, f32>) {
        let total_docs = self.metas.len() as f32;
        for token in tokenize_search(text) {
            let entry_index = match self.term_index.get(&fnv1a64(token.as_bytes())) {
                Some(index) => *index,
                None => continue,
            };
            let entry = self.terms[entry_index];
            let doc_freq = entry.doc_freq as f32;
            if doc_freq <= 0.0 || total_docs <= 0.0 {
                continue;
            }
            let idf = (1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5)).ln();
            let start = entry.posting_offset as usize / POSTING_LEN;
            let end = match start.checked_add(entry.doc_freq as usize) {
                Some(end) if end <= self.postings.len() => end,
                _ => continue,
            };
            for posting in &self.postings[start..end] {
                let tf = posting.tf_norm_q16 as f32 / 65535.0;
                let field_boost = if posting.field_flags & 2 != 0 { 1.5 } else { 1.0 };
                *acc.entry(posting.chunk_idx).or_insert(0.0) +=
                    idf * (0.5 + tf) * weight * field_boost;
            }
        }
    }

    fn collect(
        &self,
        acc: HashMap<u32, f32>,
        max_access_tier: u8,
        max_chunks: usize,
        budget_tokens: u32,
        exclude_ids: &[u64],
    ) -> (Vec<WireChunk>, u32) {
        let mut ranked: Vec<(u32, f32)> = acc
            .into_iter()
            .filter(|(index, _)| match self.metas.get(*index as usize) {
                Some(meta) => meta.access_tier <= max_access_tier,
                None => false,
            })
            .collect();
        ranked.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(left.0.cmp(&right.0))
        });
        let total_hits = ranked.len() as u32;
        let max_score = ranked
            .first()
            .map(|entry| entry.1)
            .filter(|score| *score > 0.0)
            .unwrap_or(1.0);
        let mut out: Vec<WireChunk> = Vec::with_capacity(ranked.len().min(max_chunks));
        let mut budget = budget_tokens as u64;
        for (index, score) in ranked {
            if out.len() >= max_chunks {
                break;
            }
            let meta = match self.metas.get(index as usize) {
                Some(meta) => *meta,
                None => continue,
            };
            if exclude_ids.contains(&meta.chunk_id) {
                continue;
            }
            let cost = meta.token_cost as u64;
            if budget_tokens > 0 {
                if cost > budget {
                    break;
                }
                budget -= cost;
            }
            let score_q16 = ((score / max_score) * 65535.0).clamp(0.0, 65535.0) as u16;
            out.push(self.wire_chunk(index as usize, score_q16.max(1)));
        }
        (out, total_hits)
    }

    /// BM25 retrieval. Returns the chunks plus the pre-truncation hit count.
    pub fn search_bm25(
        &self,
        query: &str,
        max_access_tier: u8,
        max_chunks: usize,
        budget_tokens: u32,
    ) -> (Vec<WireChunk>, u32) {
        let mut acc: HashMap<u32, f32> = HashMap::new();
        self.accumulate_terms(query, 1.0, &mut acc);
        self.collect(acc, max_access_tier, max_chunks, budget_tokens, &[])
    }

    /// Vocab trigger lookup with chunk-id exclusion.
    pub fn lookup_triggers(
        &self,
        vocab_ids: &[VocabTriggerId],
        max_access_tier: u8,
        max_chunks: usize,
        exclude_ids: &[u64],
    ) -> Vec<WireChunk> {
        let mut acc: HashMap<u32, f32> = HashMap::new();
        for vocab_id in vocab_ids {
            let entry_index = match self.trigger_index.get(&vocab_id.0) {
                Some(index) => *index,
                None => continue,
            };
            let entry = self.trigger_entries[entry_index];
            let start = entry.trig_post_offset as usize / TRIGGER_POSTING_LEN;
            let end = match start.checked_add(entry.count as usize) {
                Some(end) if end <= self.trigger_postings.len() => end,
                _ => continue,
            };
            for chunk_idx in &self.trigger_postings[start..end] {
                *acc.entry(*chunk_idx).or_insert(0.0) += 1.0;
            }
        }
        let (chunks, _total) = self.collect(acc, max_access_tier, max_chunks, 0, exclude_ids);
        chunks
    }

    /// Repack retrieval blending identifier keys with spec text.
    pub fn search_repack(
        &self,
        ident_keys: &[String],
        spec_texts: &[String],
        max_access_tier: u8,
        max_chunks: usize,
        budget_tokens: u32,
    ) -> (Vec<WireChunk>, u32) {
        let mut acc: HashMap<u32, f32> = HashMap::new();
        for key in ident_keys {
            self.accumulate_terms(key, 2.0, &mut acc);
        }
        for spec in spec_texts {
            self.accumulate_terms(spec, 1.0, &mut acc);
        }
        self.collect(acc, max_access_tier, max_chunks, budget_tokens, &[])
    }
}

// ---------------------------------------------------------------------------
// Manifest (pure std JSON)
// ---------------------------------------------------------------------------

/// One shard entry inside a manifest.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShardManifestEntry {
    pub domain_id: u16,
    pub name: String,
    pub file: String,
    pub fnv1a64: String,
}

/// Manifest describing the shards of one generation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShardManifest {
    pub manifest_epoch: u32,
    pub shards: Vec<ShardManifestEntry>,
}

struct JsonCursor<'a> {
    raw: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            raw: text.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.raw.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek();
        if byte.is_some() {
            self.pos += 1;
        }
        byte
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        match self.bump() {
            Some(byte) if byte == expected => Ok(()),
            _ => Err(format!("expected '{}' near byte {}", expected as char, self.pos)),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let byte = match self.bump() {
                Some(byte) => byte,
                None => return Err("unterminated string".to_string()),
            };
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let escape = self.bump().ok_or("truncated escape")?;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..0xDC00).contains(&code) {
                                if self.bump() == Some(b'\\') && self.bump() == Some(b'u') {
                                    let low = self.parse_hex4()?;
                                    let combined = 0x10000
                                        + (((code - 0xD800) as u32) << 10)
                                        + (low.wrapping_sub(0xDC00) as u32);
                                    out.push(char::from_u32(combined).unwrap_or('\u{fffd}'));
                                } else {
                                    out.push('\u{fffd}');
                                }
                            } else {
                                out.push(char::from_u32(code as u32).unwrap_or('\u{fffd}'));
                            }
                        }
                        _ => return Err("unknown escape".to_string()),
                    }
                }
                _ => {
                    let start = self.pos - 1;
                    let width = utf8_width(byte);
                    if width == 0 || start + width > self.raw.len() {
                        out.push('\u{fffd}');
                        continue;
                    }
                    match std::str::from_utf8(&self.raw[start..start + width]) {
                        Ok(text) => out.push_str(text),
                        Err(_) => out.push('\u{fffd}'),
                    }
                    self.pos = start + width;
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let byte = self.bump().ok_or("truncated unicode escape")?;
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => return Err("invalid unicode escape".to_string()),
            };
            value = (value << 4) | digit as u16;
        }
        Ok(value)
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let mut value: u64 = 0;
        let mut digits = 0;
        while let Some(byte) = self.peek() {
            if !byte.is_ascii_digit() {
                break;
            }
            value = value
                .saturating_mul(10)
                .saturating_add((byte - b'0') as u64);
            digits += 1;
            self.pos += 1;
        }
        if digits == 0 {
            return Err("expected a number".to_string());
        }
        Ok(value)
    }

    fn skip_value(&mut self) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.bump();
                loop {
                    self.skip_ws();
                    match self.peek() {
                        Some(b'}') => {
                            self.bump();
                            return Ok(());
                        }
                        Some(b',') => {
                            self.bump();
                        }
                        Some(_) => {
                            self.parse_string()?;
                            self.expect(b':')?;
                            self.skip_value()?;
                        }
                        None => return Err("unterminated object".to_string()),
                    }
                }
            }
            Some(b'[') => {
                self.bump();
                loop {
                    self.skip_ws();
                    match self.peek() {
                        Some(b']') => {
                            self.bump();
                            return Ok(());
                        }
                        Some(b',') => {
                            self.bump();
                        }
                        Some(_) => self.skip_value()?,
                        None => return Err("unterminated array".to_string()),
                    }
                }
            }
            Some(_) => {
                while let Some(byte) = self.peek() {
                    if matches!(byte, b',' | b'}' | b']') || byte.is_ascii_whitespace() {
                        break;
                    }
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err("unexpected end of input".to_string()),
        }
    }
}

fn utf8_width(first: u8) -> usize {
    match first {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    }
}

impl ShardManifest {
    /// Loads and parses a manifest from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|err| format!("read manifest {}: {}", path.display(), err))?;
        Self::parse_json(&text)
    }

    /// Parses a manifest from JSON text with a minimal std-only reader.
    pub fn parse_json(text: &str) -> Result<Self, String> {
        let mut cursor = JsonCursor::new(text);
        cursor.expect(b'{')?;
        let mut manifest = ShardManifest::default();
        loop {
            cursor.skip_ws();
            match cursor.peek() {
                Some(b'}') => {
                    cursor.bump();
                    break;
                }
                Some(b',') => {
                    cursor.bump();
                    continue;
                }
                Some(_) => {}
                None => return Err("manifest is truncated".to_string()),
            }
            let key = cursor.parse_string()?;
            cursor.expect(b':')?;
            match key.as_str() {
                "manifest_epoch" => manifest.manifest_epoch = cursor.parse_u64()? as u32,
                "shards" => {
                    cursor.expect(b'[')?;
                    loop {
                        cursor.skip_ws();
                        match cursor.peek() {
                            Some(b']') => {
                                cursor.bump();
                                break;
                            }
                            Some(b',') => {
                                cursor.bump();
                                continue;
                            }
                            Some(_) => {}
                            None => return Err("shard array is truncated".to_string()),
                        }
                        cursor.expect(b'{')?;
                        let mut entry = ShardManifestEntry::default();
                        loop {
                            cursor.skip_ws();
                            match cursor.peek() {
                                Some(b'}') => {
                                    cursor.bump();
                                    break;
                                }
                                Some(b',') => {
                                    cursor.bump();
                                    continue;
                                }
                                Some(_) => {}
                                None => return Err("shard entry is truncated".to_string()),
                            }
                            let field = cursor.parse_string()?;
                            cursor.expect(b':')?;
                            match field.as_str() {
                                "domain_id" => entry.domain_id = cursor.parse_u64()? as u16,
                                "name" => entry.name = cursor.parse_string()?,
                                "file" => entry.file = cursor.parse_string()?,
                                "fnv1a64" => {
                                    cursor.skip_ws();
                                    entry.fnv1a64 = if cursor.peek() == Some(b'"') {
                                        cursor.parse_string()?
                                    } else {
                                        format!("{:x}", cursor.parse_u64()?)
                                    };
                                }
                                _ => cursor.skip_value()?,
                            }
                        }
                        manifest.shards.push(entry);
                    }
                }
                _ => cursor.skip_value()?,
            }
        }
        Ok(manifest)
    }
}

// ---------------------------------------------------------------------------
// Live overlay persistence helpers
// ---------------------------------------------------------------------------

/// One persisted live-overlay fact together with its classification.
#[derive(Clone)]
struct LiveInput {
    input: ShardBuildInput,
    classification: u8,
}

/// One domain's live overlay: raw inputs plus the compiled overlay shard.
#[derive(Clone)]
struct LiveOverlay {
    inputs: Vec<LiveInput>,
    shard: Arc<LoadedShard>,
}

fn live_dir_filename(domain_id: u16) -> String {
    format!("domain_{}.jsonl", domain_id)
}

fn json_escape_into(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if (ch as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch => out.push(ch),
        }
    }
}

fn encode_live_jsonl_line(
    role: SlotRole,
    classification: u8,
    text: &str,
    keywords: &[String],
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{{\"role\":{},\"classification\":{},\"text\":\"",
        role_code_of(&role),
        classification
    ));
    json_escape_into(&mut out, text);
    out.push_str("\",\"keywords\":[");
    for (index, keyword) in keywords.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('"');
        json_escape_into(&mut out, keyword);
        out.push('"');
    }
    out.push_str("]}");
    out
}

fn parse_live_jsonl_line(line: &str) -> Result<(SlotRole, u8, String, Vec<String>), String> {
    let mut cursor = JsonCursor::new(line);
    cursor.expect(b'{')?;
    let mut role_code: Option<u64> = None;
    let mut classification: Option<u64> = None;
    let mut text: Option<String> = None;
    let mut keywords: Vec<String> = Vec::new();
    loop {
        cursor.skip_ws();
        match cursor.peek() {
            Some(b'}') => {
                cursor.bump();
                break;
            }
            Some(b',') => {
                cursor.bump();
                continue;
            }
            Some(_) => {}
            None => return Err("live jsonl line is truncated".to_string()),
        }
        let key = cursor.parse_string()?;
        cursor.expect(b':')?;
        match key.as_str() {
            "role" => role_code = Some(cursor.parse_u64()?),
            "classification" => classification = Some(cursor.parse_u64()?),
            "text" => text = Some(cursor.parse_string()?),
            "keywords" => {
                cursor.expect(b'[')?;
                let mut list = Vec::new();
                loop {
                    cursor.skip_ws();
                    match cursor.peek() {
                        Some(b']') => {
                            cursor.bump();
                            break;
                        }
                        Some(b',') => {
                            cursor.bump();
                            continue;
                        }
                        Some(_) => list.push(cursor.parse_string()?),
                        None => return Err("keywords array is truncated".to_string()),
                    }
                }
                keywords = list;
            }
            _ => cursor.skip_value()?,
        }
    }
    let role_code = role_code.ok_or("missing role")?;
    if role_code > 2 {
        return Err(format!("invalid role {}", role_code));
    }
    let classification = classification.ok_or("missing classification")?;
    if classification > 255 {
        return Err(format!("invalid classification {}", classification));
    }
    let text = text.ok_or("missing text")?;
    Ok((
        role_of_code(role_code as u8),
        classification as u8,
        text,
        keywords,
    ))
}

// ---------------------------------------------------------------------------
// Registry and hot swap
// ---------------------------------------------------------------------------

/// Immutable generation snapshot: manifest epoch plus loaded shards.
#[derive(Clone, Default)]
pub struct ShardRegistry {
    manifest_epoch: u32,
    shards: Vec<Arc<LoadedShard>>,
    live_overlays: BTreeMap<u16, LiveOverlay>,
}

impl ShardRegistry {
    pub fn new_empty() -> Self {
        Self::default()
    }

    pub fn from_shards(manifest_epoch: u32, mut shards: Vec<Arc<LoadedShard>>) -> Self {
        shards.sort_by_key(|shard| shard.domain_id());
        Self {
            manifest_epoch,
            shards,
            live_overlays: BTreeMap::new(),
        }
    }

    /// Current generation epoch.
    pub fn current(&self) -> u32 {
        self.manifest_epoch
    }

    pub fn shards(&self) -> &[Arc<LoadedShard>] {
        &self.shards
    }

    /// Static shards plus every live overlay shard, for query fan-out.
    pub fn all_shards(&self) -> Vec<Arc<LoadedShard>> {
        let mut all = self.shards.clone();
        all.extend(
            self.live_overlays
                .values()
                .map(|overlay| Arc::clone(&overlay.shard)),
        );
        all
    }

    /// Live overlay shards only (sorted by domain id).
    pub fn live_shards(&self) -> Vec<Arc<LoadedShard>> {
        self.live_overlays
            .values()
            .map(|overlay| Arc::clone(&overlay.shard))
            .collect()
    }

    fn static_chunk_count(&self, domain_id: u16) -> u32 {
        self.shards
            .iter()
            .filter(|shard| shard.domain_id() == domain_id)
            .map(|shard| shard.chunk_count())
            .fold(0u32, |acc, count| acc.saturating_add(count))
    }

    pub fn shard_by_domain(&self, domain_id: u16) -> Option<&Arc<LoadedShard>> {
        self.shards
            .iter()
            .find(|shard| shard.domain_id() == domain_id)
    }

    /// Replaces (or appends) one domain and bumps the generation epoch.
    pub fn hot_swap_shard(&mut self, shard: Arc<LoadedShard>) -> u32 {
        let domain_id = shard.domain_id();
        let mut replaced = false;
        for slot in self.shards.iter_mut() {
            if slot.domain_id() == domain_id {
                *slot = shard.clone();
                replaced = true;
                break;
            }
        }
        if !replaced {
            self.shards.push(shard.clone());
            self.shards.sort_by_key(|entry| entry.domain_id());
        }
        let next_epoch = self
            .manifest_epoch
            .saturating_add(1)
            .max(shard.shard_epoch());
        self.manifest_epoch = next_epoch;
        next_epoch
    }
}

/// Shared, atomically swappable registry handle.
#[derive(Clone)]
pub struct ShardRegistryHandle {
    inner: Arc<RwLock<Arc<ShardRegistry>>>,
}

impl ShardRegistryHandle {
    pub fn new(registry: ShardRegistry) -> Self {
        Self {
            inner: Arc::new(RwLock::new(Arc::new(registry))),
        }
    }

    pub fn new_empty() -> Self {
        Self::new(ShardRegistry::new_empty())
    }

    pub fn from_shards(manifest_epoch: u32, shards: Vec<Arc<LoadedShard>>) -> Self {
        Self::new(ShardRegistry::from_shards(manifest_epoch, shards))
    }

    /// Snapshot of the current generation (cheap `Arc` clone).
    pub fn current(&self) -> Arc<ShardRegistry> {
        match self.inner.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    pub fn current_epoch(&self) -> u32 {
        self.current().current()
    }

    /// Swaps one shard into a new generation without touching loaded readers.
    pub fn hot_swap_shard(&self, shard: Arc<LoadedShard>) -> u32 {
        let mut guard = match self.inner.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut next = (**guard).clone();
        let epoch = next.hot_swap_shard(shard);
        *guard = Arc::new(next);
        epoch
    }

    /// Rebuilds the registry from a manifest off-lock, reusing unchanged shards.
    ///
    /// Any corruption, missing file or hash mismatch returns `Err` and leaves the
    /// previous generation fully intact.
    pub fn reload_from_manifest(&self, manifest_path: &Path) -> Result<u32, String> {
        let manifest = ShardManifest::load_from_file(manifest_path)?;
        if manifest.shards.is_empty() {
            return Err("manifest contains no shards".to_string());
        }
        let base_dir = match manifest_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let snapshot = self.current();

        let mut loaded: Vec<Arc<LoadedShard>> = Vec::with_capacity(manifest.shards.len());
        let mut seen_domains: Vec<u16> = Vec::with_capacity(manifest.shards.len());
        let mut any_shard_changed = false;
        for entry in &manifest.shards {
            if seen_domains.contains(&entry.domain_id) {
                return Err(format!("duplicate domain {} in manifest", entry.domain_id));
            }
            seen_domains.push(entry.domain_id);
            let candidate = Path::new(&entry.file);
            let shard_path = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                base_dir.join(candidate)
            };
            let bytes = fs::read(&shard_path)
                .map_err(|err| format!("read shard {}: {}", shard_path.display(), err))?;
            let digest = fnv1a64(&bytes);
            let payload_digest = if bytes.len() >= SHARD_HEADER_LEN {
                Some(fnv1a64(&bytes[SHARD_HEADER_LEN..]))
            } else {
                None
            };
            if !entry.fnv1a64.trim().is_empty() {
                let expected = entry.fnv1a64.trim().to_ascii_lowercase();
                let expected = expected.strip_prefix("0x").unwrap_or(&expected).to_string();
                let payload_matches = payload_digest.is_some_and(|payload| {
                    expected == format!("{:016x}", payload)
                        || expected == format!("{}", payload)
                        || expected == format!("{:016X}", payload).to_ascii_lowercase()
                });
                let matches = expected == format!("{:016x}", digest)
                    || expected == format!("{}", digest)
                    || expected == format!("{:016X}", digest).to_ascii_lowercase()
                    || payload_matches;
                if !matches {
                    return Err(format!(
                        "shard {} does not match the manifest fnv1a64",
                        shard_path.display()
                    ));
                }
            }
            let reused = snapshot
                .shards()
                .iter()
                .find(|old| {
                    old.domain_id() == entry.domain_id
                        && payload_digest == Some(old.content_fnv1a64())
                })
                .map(Arc::clone);
            let shard = match reused {
                Some(old) => old,
                None => {
                    any_shard_changed = true;
                    Arc::new(
                        LoadedShard::load_from_bytes(&bytes)
                            .map_err(|err| format!("{}: {}", shard_path.display(), err))?,
                    )
                }
            };
            loaded.push(shard);
        }
        any_shard_changed |= loaded.len() != snapshot.shards().len();

        let old_epoch = snapshot.current();
        if !any_shard_changed && manifest.manifest_epoch <= old_epoch {
            return Ok(old_epoch);
        }
        let next_epoch = if manifest.manifest_epoch > old_epoch {
            manifest.manifest_epoch
        } else {
            old_epoch.saturating_add(1)
        };
        let mut next = ShardRegistry::from_shards(next_epoch, loaded);
        next.live_overlays = snapshot.live_overlays.clone();
        let mut guard = match self.inner.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Arc::new(next);
        Ok(next_epoch)
    }

    /// Ingests one fact into `domain_id`'s live overlay shard, preserving all
    /// static shards and previous live inputs. Returns
    /// `(new_epoch, first_chunk_id, added_chunks)`.
    pub fn ingest_live(
        &self,
        domain_id: u16,
        role: SlotRole,
        classification: u8,
        text: &str,
        keywords: &[String],
        live_dir: Option<&Path>,
    ) -> Result<(u32, u64, u32), String> {
        if text.trim().is_empty() {
            return Err("refusing to ingest empty text".to_string());
        }
        let new_input = ShardBuildInput {
            text: text.to_string(),
            keywords: keywords.to_vec(),
            role,
            access_tier: 0,
            doc_id: format!("live:{}", domain_id),
        };
        loop {
            let snapshot = self.current();
            let previous_overlay = snapshot.live_overlays.get(&domain_id);
            let prev_live_chunks = previous_overlay
                .map(|overlay| overlay.shard.chunk_count())
                .unwrap_or(0);
            let previous_live_epoch = previous_overlay
                .map(|overlay| overlay.shard.shard_epoch())
                .unwrap_or(0);
            let base_offset = snapshot.static_chunk_count(domain_id) as usize;
            let mut entries: Vec<LiveInput> = previous_overlay
                .map(|overlay| overlay.inputs.clone())
                .unwrap_or_default();
            entries.push(LiveInput {
                input: new_input.clone(),
                classification,
            });
            let new_epoch = snapshot
                .current()
                .max(previous_live_epoch)
                .saturating_add(1);
            let docs: Vec<(&ShardBuildInput, u8)> = entries
                .iter()
                .map(|entry| (&entry.input, entry.classification))
                .collect();
            let (bytes, stats) =
                build_shard_bytes_classified(domain_id, new_epoch, &docs, base_offset)?;
            let added_chunks = stats.chunk_count.saturating_sub(prev_live_chunks);
            if added_chunks == 0 {
                return Err("ingest produced no indexable chunks".to_string());
            }
            let shard = Arc::new(LoadedShard::load_from_bytes(&bytes)?);
            let first_chunk_id = chunk_id_for(domain_id, base_offset + prev_live_chunks as usize);

            let mut guard = match self.inner.write() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if (**guard).current() != snapshot.current() {
                continue;
            }
            if let Some(dir) = live_dir {
                fs::create_dir_all(dir)
                    .map_err(|err| format!("create live_dir {}: {}", dir.display(), err))?;
                let path = dir.join(live_dir_filename(domain_id));
                let mut line = encode_live_jsonl_line(role, classification, text, keywords);
                line.push('\n');
                let mut file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .map_err(|err| format!("open {}: {}", path.display(), err))?;
                file.write_all(line.as_bytes())
                    .map_err(|err| format!("append {}: {}", path.display(), err))?;
                file.flush()
                    .map_err(|err| format!("flush {}: {}", path.display(), err))?;
            }
            let mut next = (**guard).clone();
            next.manifest_epoch = new_epoch;
            next.live_overlays.insert(
                domain_id,
                LiveOverlay {
                    inputs: entries,
                    shard,
                },
            );
            *guard = Arc::new(next);
            return Ok((new_epoch, first_chunk_id, added_chunks));
        }
    }

    /// Loads every existing `<live_dir>/domain_<id>.jsonl` into live overlays.
    pub fn load_live_dir(&self, live_dir: &Path) -> Result<(), String> {
        if !live_dir.is_dir() {
            return Ok(());
        }
        let mut guard = match self.inner.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut next = (**guard).clone();
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(live_dir)
            .map_err(|err| format!("read_dir {}: {}", live_dir.display(), err))?
        {
            let entry = entry.map_err(|err| format!("read_dir entry: {}", err))?;
            paths.push(entry.path());
        }
        paths.sort();
        let mut loaded_any = false;
        for path in paths {
            if !path.is_file() {
                continue;
            }
            let file_name = match path.file_name().and_then(|name| name.to_str()) {
                Some(name) => name,
                None => continue,
            };
            let rest = match file_name.strip_prefix("domain_") {
                Some(rest) => rest,
                None => continue,
            };
            let id_text = match rest.strip_suffix(".jsonl") {
                Some(id_text) => id_text,
                None => continue,
            };
            let domain_id = match id_text.parse::<u16>() {
                Ok(domain_id) => domain_id,
                Err(_) => continue,
            };
            let content = fs::read_to_string(&path)
                .map_err(|err| format!("read live overlay {}: {}", path.display(), err))?;
            let mut inputs: Vec<LiveInput> = Vec::new();
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let (role, classification, text, keywords) = match parse_live_jsonl_line(line) {
                    Ok(parsed) => parsed,
                    Err(_) => continue,
                };
                if text.trim().is_empty() {
                    continue;
                }
                let doc_id = format!("live:{}:{}", domain_id, inputs.len());
                inputs.push(LiveInput {
                    input: ShardBuildInput {
                        text,
                        keywords,
                        role,
                        access_tier: 0,
                        doc_id,
                    },
                    classification,
                });
            }
            if inputs.is_empty() {
                continue;
            }
            let base_offset = next.static_chunk_count(domain_id) as usize;
            let shard_epoch = next.current().max(1);
            let docs: Vec<(&ShardBuildInput, u8)> = inputs
                .iter()
                .map(|entry| (&entry.input, entry.classification))
                .collect();
            let (bytes, stats) =
                build_shard_bytes_classified(domain_id, shard_epoch, &docs, base_offset)?;
            if stats.chunk_count == 0 {
                continue;
            }
            let shard = Arc::new(
                LoadedShard::load_from_bytes(&bytes)
                    .map_err(|err| format!("live overlay {}: {}", path.display(), err))?,
            );
            next.live_overlays.insert(
                domain_id,
                LiveOverlay {
                    inputs,
                    shard,
                },
            );
            if next.manifest_epoch == 0 {
                next.manifest_epoch = shard_epoch.max(1);
            }
            loaded_any = true;
        }
        if loaded_any {
            *guard = Arc::new(next);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

/// L2 server configuration.
#[derive(Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub worker_threads: usize,
    pub compress_responses: bool,
    pub manifest_path: Option<PathBuf>,
    pub reload_poll_ms: u64,
    pub auth_token: Option<String>,
    pub writable: bool,
    pub live_dir: Option<PathBuf>,
}

impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("bind_addr", &self.bind_addr)
            .field("worker_threads", &self.worker_threads)
            .field("compress_responses", &self.compress_responses)
            .field("manifest_path", &self.manifest_path)
            .field("reload_poll_ms", &self.reload_poll_ms)
            .field(
                "auth_token",
                &self.auth_token.as_ref().map(|_| "<redacted>"),
            )
            .field("writable", &self.writable)
            .field("live_dir", &self.live_dir)
            .finish()
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:0".to_string(),
            worker_threads: 2,
            compress_responses: true,
            manifest_path: None,
            reload_poll_ms: 0,
            auth_token: None,
            writable: false,
            live_dir: None,
        }
    }
}

/// Immutable per-server policy shared with every connection worker.
struct ConnectionPolicy {
    expected_proof: Option<[u8; 32]>,
    writable: bool,
    live_dir: Option<PathBuf>,
    compress: bool,
}

/// Live server handle returned by [`DatasetServer::start`].
pub struct ServerHandle {
    local_addr: SocketAddr,
    registry: ShardRegistryHandle,
    stop: Arc<AtomicBool>,
    acceptor: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
    poller: Option<JoinHandle<()>>,
    connections: Arc<Mutex<Vec<(u64, TcpStream)>>>,
}

impl ServerHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn registry(&self) -> ShardRegistryHandle {
        self.registry.clone()
    }

    /// Stops accepting, closes live connections and joins every thread.
    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.local_addr);
        if let Some(acceptor) = self.acceptor.take() {
            let _ = acceptor.join();
        }
        {
            let mut guard = match self.connections.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (_, stream) in guard.iter() {
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
            guard.clear();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        if let Some(poller) = self.poller.take() {
            let _ = poller.join();
        }
    }
}

/// L2 knowledge server front door.
pub struct DatasetServer;

impl DatasetServer {
    /// Binds, spawns the worker pool and returns a handle to the live server.
    pub fn start(
        config: ServerConfig,
        registry: ShardRegistryHandle,
    ) -> Result<ServerHandle, String> {
        if let Some(manifest_path) = config.manifest_path.as_ref() {
            let _ = registry.reload_from_manifest(manifest_path);
        }
        if let Some(live_dir) = config.live_dir.as_ref() {
            registry.load_live_dir(live_dir)?;
        }
        let expected_proof = config
            .auth_token
            .as_deref()
            .map(auth_proof_for_token);
        let policy = Arc::new(ConnectionPolicy {
            expected_proof,
            writable: config.writable,
            live_dir: config.live_dir.clone(),
            compress: config.compress_responses,
        });

        let listener = TcpListener::bind(&config.bind_addr)
            .map_err(|err| format!("bind {}: {}", config.bind_addr, err))?;
        let local_addr = listener
            .local_addr()
            .map_err(|err| format!("local_addr: {}", err))?;

        let stop = Arc::new(AtomicBool::new(false));
        let connections: Arc<Mutex<Vec<(u64, TcpStream)>>> = Arc::new(Mutex::new(Vec::new()));
        let (sender, receiver): (Sender<TcpStream>, Receiver<TcpStream>) = mpsc::channel();
        let receiver = Arc::new(Mutex::new(receiver));

        let worker_count = config.worker_threads.max(1);
        let mut workers: Vec<JoinHandle<()>> = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let receiver = Arc::clone(&receiver);
            let worker_registry = registry.clone();
            let worker_stop = Arc::clone(&stop);
            let worker_connections = Arc::clone(&connections);
            let worker_policy = Arc::clone(&policy);
            workers.push(thread::spawn(move || loop {
                let stream = {
                    let guard = match receiver.lock() {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard.recv()
                };
                let stream = match stream {
                    Ok(stream) => stream,
                    Err(_) => break,
                };
                if worker_stop.load(Ordering::SeqCst) {
                    break;
                }
                let connection_id = CONNECTION_SEQ.fetch_add(1, Ordering::SeqCst);
                if let Ok(clone) = stream.try_clone() {
                    if let Ok(mut guard) = worker_connections.lock() {
                        guard.push((connection_id, clone));
                    }
                }
                serve_connection(stream, &worker_registry, &worker_policy);
                if let Ok(mut guard) = worker_connections.lock() {
                    guard.retain(|(id, _stream)| *id != connection_id);
                }
                if worker_stop.load(Ordering::SeqCst) {
                    break;
                }
            }));
        }

        let acceptor_stop = Arc::clone(&stop);
        let acceptor = thread::spawn(move || {
            for incoming in listener.incoming() {
                if acceptor_stop.load(Ordering::SeqCst) {
                    break;
                }
                match incoming {
                    Ok(stream) => {
                        let _ = stream.set_nodelay(true);
                        if sender.send(stream).is_err() {
                            break;
                        }
                    }
                    Err(_) => continue,
                }
            }
        });

        let poller = match (config.manifest_path.clone(), config.reload_poll_ms) {
            (Some(manifest_path), poll_ms) if poll_ms > 0 => {
                let poll_registry = registry.clone();
                let poll_stop = Arc::clone(&stop);
                let interval = Duration::from_millis(poll_ms.max(50));
                Some(thread::spawn(move || {
                    while !poll_stop.load(Ordering::SeqCst) {
                        thread::sleep(interval);
                        if poll_stop.load(Ordering::SeqCst) {
                            break;
                        }
                        let _ = poll_registry.reload_from_manifest(&manifest_path);
                    }
                }))
            }
            _ => None,
        };

        Ok(ServerHandle {
            local_addr,
            registry,
            stop,
            acceptor: Some(acceptor),
            workers,
            poller,
            connections,
        })
    }
}

static CONNECTION_SEQ: AtomicU64 = AtomicU64::new(1);

fn serve_connection(
    mut stream: TcpStream,
    registry: &ShardRegistryHandle,
    policy: &ConnectionPolicy,
) {
    let _ = stream.set_nodelay(true);
    let mut authenticated = policy.expected_proof.is_none();
    while let Ok(frame) = Frame::read_from(&mut stream) {
        let snapshot = registry.current();
        let epoch = snapshot.current();
        let request_id = frame.header.request_id;
        let response = match frame.header.opcode {
            Opcode::AuthReq => match AuthReq::decode(&frame.payload) {
                Ok(request) => {
                    let accepted = match policy.expected_proof.as_ref() {
                        None => true,
                        Some(expected) => constant_time_eq_32(&request.proof, expected),
                    };
                    if accepted {
                        authenticated = true;
                        let auth_resp = AuthResp { status: 0 };
                        let mut payload = Vec::with_capacity(1);
                        if auth_resp.encode(&mut payload).is_err() {
                            error_frame(500, "auth encode failed", request_id, epoch)
                        } else {
                            Frame::new(Opcode::AuthResp, 0, request_id, epoch, payload)
                                .unwrap_or_else(|_| {
                                    error_frame(500, "frame payload too large", request_id, epoch)
                                })
                        }
                    } else {
                        error_frame(
                            ERR_UNAUTHORIZED,
                            "invalid auth token",
                            request_id,
                            epoch,
                        )
                    }
                }
                Err(err) => error_frame(
                    400,
                    &format!("auth decode: {}", err),
                    request_id,
                    epoch,
                ),
            },
            Opcode::IngestReq => {
                if !authenticated {
                    error_frame(
                        ERR_UNAUTHORIZED,
                        "authentication required",
                        request_id,
                        epoch,
                    )
                } else if !policy.writable {
                    error_frame(ERR_READ_ONLY, "server is read-only", request_id, epoch)
                } else {
                    match IngestReq::decode(&frame.payload) {
                        Ok(request) => match registry.ingest_live(
                            request.domain_id,
                            request.role,
                            request.classification,
                            &request.text,
                            &request.keywords,
                            policy.live_dir.as_deref(),
                        ) {
                            Ok((new_epoch, chunk_id, added_chunks)) => {
                                let ingest_resp = IngestResp {
                                    status: 0,
                                    shard_epoch: new_epoch,
                                    chunk_id,
                                    added_chunks,
                                };
                                let mut payload = Vec::with_capacity(17);
                                if ingest_resp.encode(&mut payload).is_err() {
                                    error_frame(500, "ingest encode failed", request_id, epoch)
                                } else {
                                    Frame::new(
                                        Opcode::IngestResp,
                                        FLAG_SHARD_EPOCH_CHANGED,
                                        request_id,
                                        new_epoch,
                                        payload,
                                    )
                                    .unwrap_or_else(|_| {
                                        error_frame(
                                            500,
                                            "frame payload too large",
                                            request_id,
                                            new_epoch,
                                        )
                                    })
                                }
                            }
                            Err(message) => {
                                error_frame(400, &message, request_id, epoch)
                            }
                        },
                        Err(err) => error_frame(
                            400,
                            &format!("ingest decode: {}", err),
                            request_id,
                            epoch,
                        ),
                    }
                }
            }
            Opcode::PrefetchReq | Opcode::TriggerReq | Opcode::RepackReq => {
                if !authenticated {
                    error_frame(
                        ERR_UNAUTHORIZED,
                        "authentication required",
                        request_id,
                        epoch,
                    )
                } else {
                    handle_frame(&frame, &snapshot, policy.compress)
                }
            }
            _ => handle_frame(&frame, &snapshot, policy.compress),
        };
        if response.write_to(&mut stream).is_err() {
            break;
        }
        if stream.flush().is_err() {
            break;
        }
    }
}

fn error_frame(error_code: u16, message: &str, request_id: u64, epoch: u32) -> Frame {
    let response = ErrorResp {
        error_code,
        message: message.to_string(),
    };
    let mut payload = Vec::with_capacity(64);
    let _ = response.encode(&mut payload);
    Frame::new(Opcode::ErrorResp, 0, request_id, epoch, payload).expect("error frame")
}

fn wanted_domains<D: std::fmt::Display>(domains: &[D]) -> Vec<String> {
    domains.iter().map(|domain| domain.to_string()).collect()
}

fn domain_is_selected(wanted: &[String], domain_id: u16) -> bool {
    wanted.is_empty() || wanted.iter().any(|item| item == &domain_id.to_string())
}

fn query_prefetch(registry: &ShardRegistry, request: &PrefetchReq) -> (Vec<WireChunk>, u32) {
    let wanted = wanted_domains(&request.domains);
    let max_chunks = request.max_chunks as usize;
    let budget = request.budget_tokens as u32;
    let max_tier = request.max_classification;
    let mut merged: Vec<WireChunk> = Vec::new();
    let mut total: u32 = 0;
    for shard in registry.all_shards() {
        if !domain_is_selected(&wanted, shard.domain_id()) {
            continue;
        }
        let (mut chunks, hits) = shard.search_bm25(&request.query, max_tier, max_chunks, budget);
        total = total.saturating_add(hits);
        merged.append(&mut chunks);
    }
    merged.sort_by(|left, right| {
        right
            .score_q16
            .cmp(&left.score_q16)
            .then(left.chunk_id.cmp(&right.chunk_id))
    });
    merged.truncate(max_chunks);
    (merged, total)
}

fn handle_frame(frame: &Frame, registry: &ShardRegistry, compress: bool) -> Frame {
    let epoch = registry.current();
    let request_id = frame.header.request_id;
    let mut flags: u16 = if compress {
        FLAG_COMPRESSED_RGB_LZSS
    } else {
        0
    };
    if frame.header.shard_epoch != 0 && frame.header.shard_epoch < epoch {
        flags |= FLAG_SHARD_EPOCH_CHANGED;
    }

    match frame.header.opcode {
        Opcode::Ping => Frame::new(Opcode::Pong, flags, request_id, epoch, frame.payload.clone())
            .unwrap_or_else(|_| error_frame(500, "frame payload too large", request_id, epoch)),
        Opcode::PrefetchReq => {
            let request = match PrefetchReq::decode(&frame.payload) {
                Ok(request) => request,
                Err(err) => {
                    return error_frame(400, &format!("prefetch decode: {}", err), request_id, epoch)
                }
            };
            let (chunks, total_hits) = query_prefetch(registry, &request);
            if total_hits == 0 {
                flags |= FLAG_INSUFFICIENT_U4;
            } else if (chunks.len() as u32) < total_hits {
                flags |= FLAG_BUDGET_TRUNCATED;
            }
            if chunks
                .iter()
                .any(|chunk| role_code_of(&chunk.role) == ROLE_INTENTION)
            {
                flags |= FLAG_HIGH_PRIORITY;
            }
            let response = PrefetchResp {
                status: 0,
                total_hits,
                chunks,
            };
            let mut payload = Vec::with_capacity(256);
            if response.encode(&mut payload, compress).is_err() {
                return error_frame(500, "prefetch encode failed", request_id, epoch);
            }
            Frame::new(Opcode::PrefetchResp, flags, request_id, epoch, payload)
                .unwrap_or_else(|_| error_frame(500, "frame payload too large", request_id, epoch))
        }
        Opcode::TriggerReq => {
            let request = match TriggerReq::decode(&frame.payload) {
                Ok(request) => request,
                Err(err) => {
                    return error_frame(400, &format!("trigger decode: {}", err), request_id, epoch)
                }
            };
            let active_domain = request.active_domain as u64;
            let max_chunks = request.max_chunks as usize;
            let max_tier = request.max_classification;
            let mut merged: Vec<WireChunk> = Vec::new();
            for shard in registry.all_shards() {
                if active_domain != 0 && active_domain != shard.domain_id() as u64 {
                    continue;
                }
                let mut chunks = shard.lookup_triggers(
                    &request.vocab_ids,
                    max_tier,
                    max_chunks,
                    &request.exclude_chunk_ids,
                );
                merged.append(&mut chunks);
            }
            merged.sort_by(|left, right| {
                right
                    .score_q16
                    .cmp(&left.score_q16)
                    .then(left.chunk_id.cmp(&right.chunk_id))
            });
            merged.truncate(max_chunks);
            if merged.is_empty() {
                flags |= FLAG_INSUFFICIENT_U4;
            }
            let response = TriggerResp {
                status: 0,
                chunks: merged,
            };
            let mut payload = Vec::with_capacity(256);
            if response.encode(&mut payload, compress).is_err() {
                return error_frame(500, "trigger encode failed", request_id, epoch);
            }
            Frame::new(Opcode::TriggerResp, flags, request_id, epoch, payload)
                .unwrap_or_else(|_| error_frame(500, "frame payload too large", request_id, epoch))
        }
        Opcode::RepackReq => {
            let request = match RepackReq::decode(&frame.payload) {
                Ok(request) => request,
                Err(err) => {
                    return error_frame(400, &format!("repack decode: {}", err), request_id, epoch)
                }
            };
            let wanted = wanted_domains(&request.domains);
            let max_chunks = 16usize;
            let budget = request.budget_tokens as u32;
            let max_tier = request.max_classification;
            let ident_keys: Vec<String> = request
                .ident_keys
                .iter()
                .map(|key| key.to_string())
                .collect();
            let spec_texts: Vec<String> = request
                .spec_texts
                .iter()
                .map(|text| text.to_string())
                .collect();
            let mut merged: Vec<WireChunk> = Vec::new();
            let mut total: u32 = 0;
            for shard in registry.all_shards() {
                if !domain_is_selected(&wanted, shard.domain_id()) {
                    continue;
                }
                let (mut chunks, hits) =
                    shard.search_repack(&ident_keys, &spec_texts, max_tier, max_chunks, budget);
                total = total.saturating_add(hits);
                merged.append(&mut chunks);
            }
            merged.sort_by(|left, right| {
                right
                    .score_q16
                    .cmp(&left.score_q16)
                    .then(left.chunk_id.cmp(&right.chunk_id))
            });
            merged.truncate(max_chunks);
            if total == 0 {
                flags |= FLAG_INSUFFICIENT_U4;
            }
            let repack_flags = if merged.is_empty() { 0 } else { 1 };
            let response = RepackResp {
                status: 0,
                repack_flags,
                total_hits: total,
                chunks: merged,
            };
            let mut payload = Vec::with_capacity(256);
            if response.encode(&mut payload, compress).is_err() {
                return error_frame(500, "repack encode failed", request_id, epoch);
            }
            Frame::new(Opcode::RepackResp, flags, request_id, epoch, payload)
                .unwrap_or_else(|_| error_frame(500, "frame payload too large", request_id, epoch))
        }
        _ => error_frame(404, "unsupported opcode", request_id, epoch),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net_proto::RepackEvent;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|delta| delta.as_nanos())
            .unwrap_or(0);
        let mut path = std::env::temp_dir();
        path.push(format!(
            "babelea_dataset_server_{}_{}_{}",
            tag,
            std::process::id(),
            nanos
        ));
        path
    }

    fn sample_inputs() -> Vec<ShardBuildInput> {
        vec![
            ShardBuildInput {
                text: "# 見出し\n[CURRENT] 東京リージョンは ap-northeast-1 に存在する。\n[PAST] 旧クラスタは廃止された。\n<|endoftext|> 記憶: 大阪リージョンを予定。"
                    .to_string(),
                keywords: vec!["東京リージョン".to_string()],
                role: SlotRole::CurrentFact,
                access_tier: 0,
                doc_id: "doc-1".to_string(),
            },
            ShardBuildInput {
                text: "根拠: レイテンシは 12ms である。".to_string(),
                keywords: Vec::new(),
                role: SlotRole::CurrentFact,
                access_tier: 1,
                doc_id: "doc-2".to_string(),
            },
        ]
    }

    #[test]
    fn corpus_builds_aligned_shard_with_bm25_hit() {
        let corpus = Path::new("examples/sample_qa_bench.jsonl");
        assert!(corpus.exists(), "missing corpus fixture examples/sample_qa_bench.jsonl");

        let out_path = unique_path("corpus.bshard");
        let stats = build_shard_from_corpus(corpus, 7, 1, &out_path).expect("build corpus shard");
        let bytes = fs::read(&out_path).expect("read built shard");

        assert_eq!(stats.byte_len, bytes.len());
        assert!(stats.chunk_count > 0, "shard must contain chunks");
        let header = ShardHeader::from_bytes(&bytes[..SHARD_HEADER_LEN]).expect("header parse");
        assert_eq!(header.magic, SHARD_MAGIC);
        assert_eq!(header.version, SHARD_VERSION);
        assert_eq!(header.domain_id, 7);
        assert_eq!(header.chunk_count, stats.chunk_count);
        assert!(header.verify_crc32c());

        let arena_len = bytes.len() - header.rgb_arena_off as usize;
        assert_eq!(arena_len % 3, 0, "rgb arena must be a multiple of three bytes");

        let (clean, hint) =
            sanitize_text("[PAST] 東京リージョンは ap-northeast-1 にある。\n# 見出し\n<|endoftext|>");
        assert!(!clean.contains("[PAST]"), "label must be stripped: {}", clean);
        assert!(!clean.contains("<|endoftext|>"), "sentinel must be stripped");
        assert!(!clean.contains('#'), "heading must be stripped");
        assert_eq!(hint.map(|role| role_code_of(&role)), Some(ROLE_PAST));

        let shard = LoadedShard::load_from_bytes(&bytes).expect("load built shard");
        let (chunks, total_hits) = shard.search_bm25("東京リージョン", 255, 8, 100_000);
        assert!(total_hits > 0, "expected BM25 hits for 東京リージョン");
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|chunk| chunk.domain_id == 7));

        let (none, none_hits) = shard.search_bm25("qzxjv_nonexistent_token", 255, 8, 100_000);
        assert_eq!(none_hits, 0);
        assert!(none.is_empty());

        let _ = fs::remove_file(&out_path);
    }

    #[test]
    fn corrupted_shard_is_rejected_and_registry_keeps_old_generation() {
        let (bytes, _stats) = build_shard_bytes(9, 3, &sample_inputs()).expect("build shard");
        let shard = Arc::new(LoadedShard::load_from_bytes(&bytes).expect("load shard"));
        let registry = ShardRegistryHandle::from_shards(3, vec![Arc::clone(&shard)]);
        let old_epoch = registry.current_epoch();
        let old_fnv = shard.content_fnv1a64();
        let old_chunks = shard.chunk_count();

        let mut body_flip = bytes.clone();
        body_flip[SHARD_HEADER_LEN + 3] ^= 0x01;
        assert!(
            LoadedShard::load_from_bytes(&body_flip).is_err(),
            "content fnv must reject a flipped bit"
        );

        let mut header_flip = bytes.clone();
        header_flip[10] ^= 0x01;
        assert!(
            LoadedShard::load_from_bytes(&header_flip).is_err(),
            "header crc32c must reject a flipped bit"
        );

        let directory = unique_path("hotswap");
        fs::create_dir_all(&directory).expect("create temp dir");
        let shard_path = directory.join("bad.bshard");
        fs::write(&shard_path, &body_flip).expect("write corrupted shard");

        let manifest_path = directory.join("shards.json");
        let body_digest = format!("{:016x}", fnv1a64(&body_flip));
        let manifest = format!(
            "{{\"manifest_epoch\":4,\"shards\":[{{\"domain_id\":9,\"name\":\"corrupt\",\"file\":\"bad.bshard\",\"fnv1a64\":\"{}\"}}]}}",
            body_digest
        );
        fs::write(&manifest_path, manifest).expect("write manifest");

        let outcome = registry.reload_from_manifest(&manifest_path);
        assert!(outcome.is_err(), "corrupted shard must not swap in");
        assert_eq!(registry.current_epoch(), old_epoch);
        assert_eq!(registry.current().shards().len(), 1);
        assert_eq!(registry.current().shards()[0].content_fnv1a64(), old_fnv);
        assert_eq!(registry.current().shards()[0].chunk_count(), old_chunks);
        assert!(Arc::ptr_eq(&shard, &registry.current().shards()[0]));

        let good_digest = format!("{:016x}", fnv1a64(&bytes));
        fs::write(&shard_path, &bytes).expect("rewrite valid shard");
        let manifest = format!(
            "{{\"manifest_epoch\":4,\"shards\":[{{\"domain_id\":9,\"name\":\"good\",\"file\":\"bad.bshard\",\"fnv1a64\":\"{}\"}}]}}",
            good_digest
        );
        fs::write(&manifest_path, manifest).expect("rewrite manifest");
        let new_epoch = registry
            .reload_from_manifest(&manifest_path)
            .expect("valid reload");
        assert_eq!(new_epoch, 4);
        assert_eq!(registry.current().shards()[0].content_fnv1a64(), old_fnv);
        assert_eq!(registry.current().shards()[0].chunk_count(), old_chunks);

        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn manifest_parser_handles_escapes_and_extra_fields() {
        let text = r#"{
            "manifest_epoch": 12,
            "generated_by": {"tool": "compiler", "safe": true},
            "shards": [
                {"domain_id": 1, "name": "a\u0042", "file": "a.bshard", "fnv1a64": "0f1e2d", "note": [1, 2]},
                {"domain_id": 2, "name": "b", "file": "b.bshard", "fnv1a64": 255}
            ]
        }"#;
        let manifest = ShardManifest::parse_json(text).expect("parse manifest");
        assert_eq!(manifest.manifest_epoch, 12);
        assert_eq!(manifest.shards.len(), 2);
        assert_eq!(manifest.shards[0].name, "aB");
        assert_eq!(manifest.shards[0].fnv1a64, "0f1e2d");
        assert_eq!(manifest.shards[1].domain_id, 2);
        assert_eq!(manifest.shards[1].fnv1a64, "ff");
    }

    #[test]
    fn loopback_server_serves_rpc_and_reports_hot_swap() {
        let (bytes, _stats) = build_shard_bytes(11, 1, &sample_inputs()).expect("build shard");
        let shard = Arc::new(LoadedShard::load_from_bytes(&bytes).expect("load shard"));
        let registry = ShardRegistryHandle::from_shards(1, vec![shard]);

        let config = ServerConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            worker_threads: 2,
            compress_responses: false,
            manifest_path: None,
            reload_poll_ms: 0,
            ..ServerConfig::default()
        };
        let server = DatasetServer::start(config, registry.clone()).expect("start server");
        let addr = server.local_addr();
        assert!(addr.ip().to_string().starts_with("127."));

        let mut stream = TcpStream::connect(addr).expect("connect");
        stream.set_nodelay(true).ok();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("read timeout");

        let ping = Frame::new(Opcode::Ping, 0, 41, 1, b"ping-nonce".to_vec()).expect("frame");
        ping.write_to(&mut stream).expect("write ping");
        stream.flush().expect("flush ping");
        let pong = Frame::read_from(&mut stream).expect("read pong");
        assert!(matches!(pong.header.opcode, Opcode::Pong));
        assert_eq!(pong.header.request_id, 41);
        assert_eq!(pong.payload, b"ping-nonce".to_vec());

        let prefetch_req = PrefetchReq {
            budget_tokens: 4096,
            max_chunks: 8,
            max_classification: 255,
            domains: vec![11],
            query: "東京リージョン".to_string(),
        };
        let mut prefetch_payload = Vec::new();
        prefetch_req
            .encode(&mut prefetch_payload)
            .expect("encode prefetch");
        let prefetch =
            Frame::new(Opcode::PrefetchReq, 0, 42, 1, prefetch_payload).expect("frame");
        prefetch.write_to(&mut stream).expect("write prefetch");
        stream.flush().expect("flush prefetch");
        let prefetch_response = Frame::read_from(&mut stream).expect("read prefetch response");
        assert!(matches!(prefetch_response.header.opcode, Opcode::PrefetchResp));
        assert_eq!(prefetch_response.header.flags & FLAG_SHARD_EPOCH_CHANGED, 0);
        assert_eq!(prefetch_response.header.flags & FLAG_COMPRESSED_RGB_LZSS, 0);
        let decoded = PrefetchResp::decode(&prefetch_response.payload, false).expect("decode resp");
        assert_eq!(decoded.status, 0);
        assert!(decoded.total_hits > 0, "prefetch must hit the built shard");
        assert!(!decoded.chunks.is_empty());

        let miss_req = PrefetchReq {
            budget_tokens: 4096,
            max_chunks: 8,
            max_classification: 255,
            domains: vec![11],
            query: "zzz_nonexistent_token_qqq".to_string(),
        };
        let mut miss_payload = Vec::new();
        miss_req.encode(&mut miss_payload).expect("encode miss");
        let miss = Frame::new(Opcode::PrefetchReq, 0, 43, 1, miss_payload).expect("frame");
        miss.write_to(&mut stream).expect("write miss");
        stream.flush().expect("flush miss");
        let miss_response = Frame::read_from(&mut stream).expect("read miss response");
        assert!(
            miss_response.header.flags & FLAG_INSUFFICIENT_U4 != 0,
            "0 hits must raise FLAG_INSUFFICIENT_U4"
        );
        let miss_decoded =
            PrefetchResp::decode(&miss_response.payload, false).expect("decode miss resp");
        assert_eq!(miss_decoded.total_hits, 0);
        assert!(miss_decoded.chunks.is_empty());

        let trigger_req = TriggerReq {
            active_domain: 11,
            max_chunks: 8,
            max_classification: 255,
            vocab_ids: vec![VocabTriggerId::from_content_unit("東京リージョン")],
            exclude_chunk_ids: Vec::new(),
        };
        let mut trigger_payload = Vec::new();
        trigger_req
            .encode(&mut trigger_payload)
            .expect("encode trigger");
        let trigger = Frame::new(Opcode::TriggerReq, 0, 44, 1, trigger_payload).expect("frame");
        trigger.write_to(&mut stream).expect("write trigger");
        stream.flush().expect("flush trigger");
        let trigger_response = Frame::read_from(&mut stream).expect("read trigger response");
        assert!(matches!(trigger_response.header.opcode, Opcode::TriggerResp));
        let trigger_decoded =
            TriggerResp::decode(&trigger_response.payload, false).expect("decode trigger resp");
        assert_eq!(trigger_decoded.status, 0);

        let repack_req = RepackReq {
            event: RepackEvent::from_u8(1).expect("repack event"),
            max_classification: 255,
            budget_tokens: 4096,
            domains: vec![11],
            ident_keys: vec!["東京リージョン".to_string()],
            spec_texts: vec!["ap-northeast-1".to_string()],
        };
        let mut repack_payload = Vec::new();
        repack_req.encode(&mut repack_payload).expect("encode repack");
        let repack = Frame::new(Opcode::RepackReq, 0, 45, 1, repack_payload).expect("frame");
        repack.write_to(&mut stream).expect("write repack");
        stream.flush().expect("flush repack");
        let repack_response = Frame::read_from(&mut stream).expect("read repack response");
        assert!(matches!(repack_response.header.opcode, Opcode::RepackResp));
        let repack_decoded =
            RepackResp::decode(&repack_response.payload, false).expect("decode repack resp");
        assert_eq!(repack_decoded.status, 0);
        assert!(repack_decoded.total_hits > 0);

        let (next_bytes, _next_stats) =
            build_shard_bytes(11, 2, &sample_inputs()).expect("rebuild shard");
        let next_shard = Arc::new(LoadedShard::load_from_bytes(&next_bytes).expect("load next"));
        let new_epoch = registry.hot_swap_shard(next_shard);
        assert!(new_epoch > 1);

        let mut after_payload = Vec::new();
        prefetch_req
            .encode(&mut after_payload)
            .expect("encode prefetch after swap");
        let after = Frame::new(Opcode::PrefetchReq, 0, 46, 1, after_payload).expect("frame");
        after.write_to(&mut stream).expect("write after swap");
        stream.flush().expect("flush after swap");
        let after_response = Frame::read_from(&mut stream).expect("read after swap");
        assert!(matches!(after_response.header.opcode, Opcode::PrefetchResp));
        assert!(
            after_response.header.flags & FLAG_SHARD_EPOCH_CHANGED != 0,
            "stale request epoch must raise FLAG_SHARD_EPOCH_CHANGED"
        );

        drop(stream);
        server.shutdown();
    }

    #[test]
    fn intention_ending_with_tsumori_da_is_built_as_intention_role() {
        let sentence = "雨の日の外出の話題が出たら折りたたみ傘を持っていくよう気にかけるつもりだ。";
        let inputs = vec![ShardBuildInput {
            text: sentence.to_string(),
            keywords: vec!["折りたたみ傘".to_string()],
            role: SlotRole::CurrentFact,
            access_tier: 0,
            doc_id: "doc-intention".to_string(),
        }];
        let (bytes, stats) = build_shard_bytes(3, 1, &inputs).expect("build intention shard");
        assert!(stats.chunk_count >= 1);
        let shard = LoadedShard::load_from_bytes(&bytes).expect("load intention shard");
        let (chunks, hits) = shard.search_bm25("折りたたみ傘", 255, 8, 100_000);
        assert!(hits > 0, "intention chunk must be searchable");
        assert!(
            chunks.iter().all(|c| c.role == SlotRole::Intention),
            "misclassified roles: {:?}",
            chunks.iter().map(|c| c.role).collect::<Vec<_>>()
        );
    }
}
