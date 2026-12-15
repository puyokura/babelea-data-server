//! BBL2 v1 binary wire protocol for the L1/L2 knowledge server link.
//!
//! Pure `std` implementation (zero external crates, zero `unsafe`):
//! - Fixed 32-byte LE frame header with CRC32C over header and payload.
//! - Pixel-aligned `RgbLzss` compression over 3-byte RGB pixels.
//! - `WireChunk` serialization with a 24-byte fixed header.
//! - RPC payload structs for PREFETCH / TRIGGER / REPACK / PING / ERROR.

use crate::exoskeleton::SlotRole;
use std::fmt;
use std::io::{self, Read, Write};

/// Frame magic bytes: `BBL2`.
pub const FRAME_MAGIC: [u8; 4] = *b"BBL2";
/// Protocol version.
pub const PROTO_VERSION: u8 = 1;
/// Fixed frame header size in bytes.
pub const FRAME_HEADER_LEN: usize = 32;
/// Maximum payload size (1 MiB).
pub const MAX_FRAME_PAYLOAD: u32 = 1_048_576;
/// Chunk RGB payload is encoded with `RgbLzss`.
pub const FLAG_COMPRESSED_RGB_LZSS: u16 = 0x0001;
/// Insufficient evidence for the U4 gate.
pub const FLAG_INSUFFICIENT_U4: u16 = 0x0002;
/// L2 shard epoch changed relative to L1's request epoch.
pub const FLAG_SHARD_EPOCH_CHANGED: u16 = 0x0004;
/// Results were truncated by the token budget.
pub const FLAG_BUDGET_TRUNCATED: u16 = 0x0008;
/// High-priority request/response.
pub const FLAG_HIGH_PRIORITY: u16 = 0x0010;

/// Error status: authentication missing or invalid.
pub const ERR_UNAUTHORIZED: u16 = 401;
/// Error status: ingest requested on a read-only server.
pub const ERR_READ_ONLY: u16 = 403;

/// Maximum trigger IDs carried by a single `WireChunk`.
const MAX_CHUNK_TRIGGERS: usize = 16;
/// Maximum `ident_keys` entries in `RepackReq`.
const MAX_REPACK_IDENTS: usize = 16;
/// Maximum `spec_texts` entries in `RepackReq`.
const MAX_REPACK_SPECS: usize = 8;

/// Compile-time CRC32C (Castagnoli) lookup table.
const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0usize;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78u32;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// CRC32C (Castagnoli, polynomial `0x82F6_3B78`).
pub const fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    while i < bytes.len() {
        let idx = ((crc ^ (bytes[i] as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
        i += 1;
    }
    !crc
}

/// FNV-1a 32-bit hash.
pub const fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

/// FNV-1a 64-bit hash.
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// SHA-256 round constants (FIPS 180-4).
const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

/// Pure-Rust FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded: Vec<u8> = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let base = i * 4;
            *word = u32::from_be_bytes([
                chunk[base],
                chunk[base + 1],
                chunk[base + 2],
                chunk[base + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Proof sent in `AuthReq`: `SHA-256("babelea-bbl2-auth-v1:" || token)`.
pub fn auth_proof_for_token(token: &str) -> [u8; 32] {
    const PREFIX: &[u8] = b"babelea-bbl2-auth-v1:";
    let mut data = Vec::with_capacity(PREFIX.len() + token.len());
    data.extend_from_slice(PREFIX);
    data.extend_from_slice(token.as_bytes());
    sha256(&data)
}

/// Constant-time equality check for two 32-byte digests.
pub fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (left, right) in a.iter().zip(b.iter()) {
        diff |= left ^ right;
    }
    diff == 0
}

/// Protocol errors.
#[derive(Debug)]
pub enum ProtoError {
    /// Underlying I/O failure.
    Io(io::Error),
    /// Frame magic is not `BBL2`.
    InvalidMagic,
    /// Unsupported protocol version.
    UnsupportedVersion(u8),
    /// Unknown opcode byte.
    InvalidOpcode(u8),
    /// Payload length exceeds `MAX_FRAME_PAYLOAD`.
    PayloadTooLarge(u32),
    /// Header CRC32C mismatch.
    HeaderChecksumMismatch,
    /// Payload CRC32C mismatch.
    PayloadChecksumMismatch,
    /// Input ended before a complete header or payload.
    TruncatedFrame,
    /// Text field is not valid UTF-8.
    InvalidUtf8,
    /// Malformed or truncated RGB LZSS stream.
    InvalidCompression,
    /// Unknown `SlotRole` discriminant.
    InvalidSlotRole(u8),
    /// Unknown `RepackEvent` discriminant.
    InvalidRepackEvent(u8),
    /// Structurally invalid payload.
    InvalidPayload(&'static str),
}

impl fmt::Display for ProtoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProtoError::Io(err) => write!(f, "I/O error: {err}"),
            ProtoError::InvalidMagic => write!(f, "invalid frame magic"),
            ProtoError::UnsupportedVersion(v) => {
                write!(f, "unsupported protocol version: {v}")
            }
            ProtoError::InvalidOpcode(v) => write!(f, "invalid opcode: 0x{v:02X}"),
            ProtoError::PayloadTooLarge(len) => {
                write!(f, "payload too large: {len} bytes")
            }
            ProtoError::HeaderChecksumMismatch => {
                write!(f, "header checksum mismatch")
            }
            ProtoError::PayloadChecksumMismatch => {
                write!(f, "payload checksum mismatch")
            }
            ProtoError::TruncatedFrame => write!(f, "truncated frame"),
            ProtoError::InvalidUtf8 => write!(f, "invalid UTF-8"),
            ProtoError::InvalidCompression => {
                write!(f, "invalid RgbLzss compressed stream")
            }
            ProtoError::InvalidSlotRole(v) => {
                write!(f, "invalid slot role: {v}")
            }
            ProtoError::InvalidRepackEvent(v) => {
                write!(f, "invalid repack event: {v}")
            }
            ProtoError::InvalidPayload(msg) => write!(f, "invalid payload: {msg}"),
        }
    }
}

impl std::error::Error for ProtoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ProtoError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for ProtoError {
    fn from(err: io::Error) -> Self {
        ProtoError::Io(err)
    }
}

/// BBL2 frame opcode.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opcode {
    PrefetchReq = 0x01,
    PrefetchResp = 0x81,
    TriggerReq = 0x02,
    TriggerResp = 0x82,
    RepackReq = 0x03,
    RepackResp = 0x83,
    Ping = 0x04,
    Pong = 0x84,
    AuthReq = 0x06,
    AuthResp = 0x86,
    IngestReq = 0x07,
    IngestResp = 0x87,
    ErrorResp = 0x7F,
}

impl Opcode {
    /// Parse an opcode byte.
    pub fn from_u8(v: u8) -> Result<Self, ProtoError> {
        match v {
            0x01 => Ok(Opcode::PrefetchReq),
            0x81 => Ok(Opcode::PrefetchResp),
            0x02 => Ok(Opcode::TriggerReq),
            0x82 => Ok(Opcode::TriggerResp),
            0x03 => Ok(Opcode::RepackReq),
            0x83 => Ok(Opcode::RepackResp),
            0x04 => Ok(Opcode::Ping),
            0x84 => Ok(Opcode::Pong),
            0x06 => Ok(Opcode::AuthReq),
            0x86 => Ok(Opcode::AuthResp),
            0x07 => Ok(Opcode::IngestReq),
            0x87 => Ok(Opcode::IngestResp),
            0x7F => Ok(Opcode::ErrorResp),
            other => Err(ProtoError::InvalidOpcode(other)),
        }
    }

    /// Return the wire byte for this opcode.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// REPACK trigger event kind.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepackEvent {
    OnError = 1,
    StageBoundary = 2,
}

impl RepackEvent {
    /// Parse a repack event byte.
    pub fn from_u8(v: u8) -> Result<Self, ProtoError> {
        match v {
            1 => Ok(RepackEvent::OnError),
            2 => Ok(RepackEvent::StageBoundary),
            other => Err(ProtoError::InvalidRepackEvent(other)),
        }
    }
}

/// Trigger identifier: raw RGB pixel (MSB 0) or content-unit hash (MSB 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VocabTriggerId(pub u32);

impl VocabTriggerId {
    /// Raw 24-bit RGB pixel trigger `0x00RRGGBB`.
    pub const fn from_rgb(rgb: [u8; 3]) -> Self {
        Self(((rgb[0] as u32) << 16) | ((rgb[1] as u32) << 8) | (rgb[2] as u32))
    }

    /// Deterministic content-unit hash trigger with bit 31 set.
    pub const fn from_content_unit(unit: &str) -> Self {
        Self(0x8000_0000 | (fnv1a32(unit.as_bytes()) & 0x7FFF_FFFF))
    }

    /// Whether this trigger is a content-unit hash rather than a raw RGB pixel.
    pub const fn is_content_unit(self) -> bool {
        (self.0 & 0x8000_0000) != 0
    }
}

/// Fixed 32-byte BBL2 frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub version: u8,
    pub opcode: Opcode,
    pub flags: u16,
    pub request_id: u64,
    pub shard_epoch: u32,
    pub payload_len: u32,
    pub header_crc32c: u32,
    pub payload_crc32c: u32,
}

impl FrameHeader {
    /// Encode the header to its fixed 32-byte little-endian form.
    /// The header CRC32C is computed over bytes `0..24`.
    pub fn encode(&self) -> [u8; FRAME_HEADER_LEN] {
        let mut raw = [0u8; FRAME_HEADER_LEN];
        raw[0..4].copy_from_slice(&FRAME_MAGIC);
        raw[4] = self.version;
        raw[5] = self.opcode as u8;
        raw[6..8].copy_from_slice(&self.flags.to_le_bytes());
        raw[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        raw[16..20].copy_from_slice(&self.shard_epoch.to_le_bytes());
        raw[20..24].copy_from_slice(&self.payload_len.to_le_bytes());
        let header_crc = crc32c(&raw[..24]);
        raw[24..28].copy_from_slice(&header_crc.to_le_bytes());
        raw[28..32].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        raw
    }

    /// Decode and validate a fixed 32-byte header.
    pub fn decode(raw: &[u8; FRAME_HEADER_LEN]) -> Result<Self, ProtoError> {
        if raw[0..4] != FRAME_MAGIC {
            return Err(ProtoError::InvalidMagic);
        }
        let version = raw[4];
        if version != PROTO_VERSION {
            return Err(ProtoError::UnsupportedVersion(version));
        }
        let opcode = Opcode::from_u8(raw[5])?;

        let mut flags_b = [0u8; 2];
        flags_b.copy_from_slice(&raw[6..8]);
        let flags = u16::from_le_bytes(flags_b);

        let mut rid_b = [0u8; 8];
        rid_b.copy_from_slice(&raw[8..16]);
        let request_id = u64::from_le_bytes(rid_b);

        let mut epoch_b = [0u8; 4];
        epoch_b.copy_from_slice(&raw[16..20]);
        let shard_epoch = u32::from_le_bytes(epoch_b);

        let mut plen_b = [0u8; 4];
        plen_b.copy_from_slice(&raw[20..24]);
        let payload_len = u32::from_le_bytes(plen_b);

        let mut hcrc_b = [0u8; 4];
        hcrc_b.copy_from_slice(&raw[24..28]);
        let header_crc32c = u32::from_le_bytes(hcrc_b);

        let mut pcrc_b = [0u8; 4];
        pcrc_b.copy_from_slice(&raw[28..32]);
        let payload_crc32c = u32::from_le_bytes(pcrc_b);

        if header_crc32c != crc32c(&raw[..24]) {
            return Err(ProtoError::HeaderChecksumMismatch);
        }
        if payload_len > MAX_FRAME_PAYLOAD {
            return Err(ProtoError::PayloadTooLarge(payload_len));
        }

        Ok(FrameHeader {
            version,
            opcode,
            flags,
            request_id,
            shard_epoch,
            payload_len,
            header_crc32c,
            payload_crc32c,
        })
    }
}

/// Complete BBL2 frame (header + payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub header: FrameHeader,
    pub payload: Vec<u8>,
}

impl Frame {
    /// Construct a frame, computing header and payload CRC32C values.
    pub fn new(
        opcode: Opcode,
        flags: u16,
        request_id: u64,
        shard_epoch: u32,
        payload: Vec<u8>,
    ) -> Result<Self, ProtoError> {
        let payload_len = match u32::try_from(payload.len()) {
            Ok(len) => len,
            Err(_) => return Err(ProtoError::PayloadTooLarge(u32::MAX)),
        };
        if payload_len > MAX_FRAME_PAYLOAD {
            return Err(ProtoError::PayloadTooLarge(payload_len));
        }
        let payload_crc32c = if payload.is_empty() {
            0
        } else {
            crc32c(&payload)
        };
        let mut header = FrameHeader {
            version: PROTO_VERSION,
            opcode,
            flags,
            request_id,
            shard_epoch,
            payload_len,
            header_crc32c: 0,
            payload_crc32c,
        };
        let raw = header.encode();
        let mut crc_b = [0u8; 4];
        crc_b.copy_from_slice(&raw[24..28]);
        header.header_crc32c = u32::from_le_bytes(crc_b);
        Ok(Frame { header, payload })
    }

    /// Write the complete frame to a writer.
    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), ProtoError> {
        let raw = self.header.encode();
        w.write_all(&raw)?;
        w.write_all(&self.payload)?;
        Ok(())
    }

    /// Read and validate a complete frame from a reader.
    pub fn read_from<R: Read>(r: &mut R) -> Result<Self, ProtoError> {
        let mut raw = [0u8; FRAME_HEADER_LEN];
        match r.read_exact(&mut raw) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => {
                return Err(ProtoError::TruncatedFrame);
            }
            Err(err) => return Err(ProtoError::Io(err)),
        }
        let header = FrameHeader::decode(&raw)?;
        let mut payload = vec![0u8; header.payload_len as usize];
        if !payload.is_empty() {
            match r.read_exact(&mut payload) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => {
                    return Err(ProtoError::TruncatedFrame);
                }
                Err(err) => return Err(ProtoError::Io(err)),
            }
        }
        let expected_crc = if payload.is_empty() {
            0
        } else {
            crc32c(&payload)
        };
        if expected_crc != header.payload_crc32c {
            return Err(ProtoError::PayloadChecksumMismatch);
        }
        Ok(Frame { header, payload })
    }
}

fn find_rgb_match(pixels: &[[u8; 3]], pos: usize) -> Option<(usize, usize)> {
    let max_len = 17usize.min(pixels.len() - pos);
    if max_len < 2 {
        return None;
    }
    let window_start = pos.saturating_sub(4096);
    let mut best_len = 0usize;
    let mut best_off = 0usize;
    let mut cand = pos;
    while cand > window_start {
        cand -= 1;
        if pixels[cand] != pixels[pos] {
            continue;
        }
        let mut len = 1usize;
        while len < max_len && pixels[cand + len] == pixels[pos + len] {
            len += 1;
        }
        if len >= 2 && len > best_len {
            best_len = len;
            best_off = pos - cand;
            if len == max_len {
                break;
            }
        }
    }
    if best_len >= 2 {
        Some((best_off, best_len))
    } else {
        None
    }
}

/// Compress RGB pixels with pixel-aligned LZSS.
///
/// Each control byte describes up to 8 tokens (bit `i`): `0` is a literal
/// 3-byte pixel and `1` is a 2-byte LE back-reference where
/// `offset = (word >> 4) + 1` and `len = (word & 0x0F) + 2`.
pub fn compress_rgb_lzss(pixels: &[[u8; 3]]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    while pos < pixels.len() {
        let ctrl_pos = out.len();
        out.push(0u8);
        let mut ctrl = 0u8;
        let mut count = 0u8;
        while count < 8 && pos < pixels.len() {
            match find_rgb_match(pixels, pos) {
                Some((offset, len)) => {
                    ctrl |= 1u8 << count;
                    let word = (((offset - 1) as u16) << 4) | ((len - 2) as u16);
                    out.extend_from_slice(&word.to_le_bytes());
                    pos += len;
                }
                None => {
                    out.extend_from_slice(&pixels[pos]);
                    pos += 1;
                }
            }
            count += 1;
        }
        out[ctrl_pos] = ctrl;
    }
    out
}

/// Decompress pixel-aligned LZSS into exactly `expected_pixels` pixels.
pub fn decompress_rgb_lzss(
    data: &[u8],
    expected_pixels: usize,
) -> Result<Vec<[u8; 3]>, ProtoError> {
    let mut out: Vec<[u8; 3]> = Vec::new();
    let mut idx = 0usize;
    while out.len() < expected_pixels {
        if idx >= data.len() {
            return Err(ProtoError::InvalidCompression);
        }
        let control = data[idx];
        idx += 1;
        for bit in 0..8u8 {
            if out.len() >= expected_pixels {
                break;
            }
            if (control & (1u8 << bit)) == 0 {
                let end = idx
                    .checked_add(3)
                    .ok_or(ProtoError::InvalidCompression)?;
                let slice = data
                    .get(idx..end)
                    .ok_or(ProtoError::InvalidCompression)?;
                out.push([slice[0], slice[1], slice[2]]);
                idx = end;
            } else {
                let end = idx
                    .checked_add(2)
                    .ok_or(ProtoError::InvalidCompression)?;
                let slice = data
                    .get(idx..end)
                    .ok_or(ProtoError::InvalidCompression)?;
                let word = u16::from_le_bytes([slice[0], slice[1]]) as usize;
                idx = end;
                let offset = (word >> 4) + 1;
                let len = (word & 0x0F) + 2;
                if offset > out.len() {
                    return Err(ProtoError::InvalidCompression);
                }
                let target_end = out
                    .len()
                    .checked_add(len)
                    .ok_or(ProtoError::InvalidCompression)?;
                if target_end > expected_pixels {
                    return Err(ProtoError::InvalidCompression);
                }
                for _ in 0..len {
                    let src = out.len() - offset;
                    let pixel = out[src];
                    out.push(pixel);
                }
            }
        }
    }
    if idx != data.len() {
        return Err(ProtoError::InvalidCompression);
    }
    Ok(out)
}

fn slot_role_to_u8(role: SlotRole) -> u8 {
    match role {
        SlotRole::CurrentFact => 0,
        SlotRole::PastFact => 1,
        SlotRole::Intention => 2,
    }
}

fn slot_role_from_u8(v: u8) -> Result<SlotRole, ProtoError> {
    match v {
        0 => Ok(SlotRole::CurrentFact),
        1 => Ok(SlotRole::PastFact),
        2 => Ok(SlotRole::Intention),
        other => Err(ProtoError::InvalidSlotRole(other)),
    }
}

/// Common binary chunk carried in response payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireChunk {
    pub chunk_id: u64,
    pub domain_id: u16,
    pub role: SlotRole,
    pub classification: u8,
    pub token_cost: u16,
    pub score_q16: u16,
    pub raw_trim_len: u16,
    pub trigger_ids: Vec<VocabTriggerId>,
    pub aligned_pixels: Vec<[u8; 3]>,
}

impl WireChunk {
    /// Encode this chunk into `out`.
    pub fn encode(&self, out: &mut Vec<u8>, compress: bool) -> Result<(), ProtoError> {
        let pixel_count = self.aligned_pixels.len();
        if pixel_count > u16::MAX as usize {
            return Err(ProtoError::InvalidPayload("pixel_count exceeds u16"));
        }
        if self.trigger_ids.len() > MAX_CHUNK_TRIGGERS {
            return Err(ProtoError::InvalidPayload("trigger_ids exceeds 16"));
        }
        let pixel_bytes = pixel_count
            .checked_mul(3)
            .ok_or(ProtoError::InvalidPayload("pixel byte length overflow"))?;
        if self.raw_trim_len as usize > pixel_bytes {
            return Err(ProtoError::InvalidPayload(
                "raw_trim_len exceeds pixel bytes",
            ));
        }
        let rgb_data = if compress {
            compress_rgb_lzss(&self.aligned_pixels)
        } else {
            let mut raw = Vec::with_capacity(pixel_bytes);
            for px in &self.aligned_pixels {
                raw.extend_from_slice(px);
            }
            raw
        };
        if rgb_data.len() > u16::MAX as usize {
            return Err(ProtoError::InvalidPayload("rgb payload exceeds u16"));
        }
        let trigger_count = self.trigger_ids.len() as u16;
        let comp_byte_len = rgb_data.len() as u16;

        let mut buf: Vec<u8> = Vec::with_capacity(24 + 4 * self.trigger_ids.len() + rgb_data.len());
        put_u64(&mut buf, self.chunk_id);
        put_u16(&mut buf, self.domain_id);
        buf.push(slot_role_to_u8(self.role));
        buf.push(self.classification);
        put_u16(&mut buf, self.token_cost);
        put_u16(&mut buf, self.score_q16);
        put_u16(&mut buf, pixel_count as u16);
        put_u16(&mut buf, self.raw_trim_len);
        put_u16(&mut buf, trigger_count);
        put_u16(&mut buf, comp_byte_len);
        for trig in &self.trigger_ids {
            put_u32(&mut buf, trig.0);
        }
        buf.extend_from_slice(&rgb_data);
        out.extend_from_slice(&buf);
        Ok(())
    }

    /// Decode one chunk from `buf`, advancing `cursor` on success.
    pub fn decode(buf: &[u8], cursor: &mut usize, compressed: bool) -> Result<Self, ProtoError> {
        let start = *cursor;
        let hdr_end = start
            .checked_add(24)
            .ok_or(ProtoError::TruncatedFrame)?;
        let header = buf
            .get(start..hdr_end)
            .ok_or(ProtoError::TruncatedFrame)?;

        let chunk_id = get_u64(header, 0)?;
        let domain_id = get_u16(header, 8)?;
        let role = slot_role_from_u8(header[10])?;
        let classification = header[11];
        let token_cost = get_u16(header, 12)?;
        let score_q16 = get_u16(header, 14)?;
        let pixel_count = get_u16(header, 16)? as usize;
        let raw_trim_len = get_u16(header, 18)?;
        let trigger_count = get_u16(header, 20)? as usize;
        let comp_byte_len = get_u16(header, 22)? as usize;

        if trigger_count > MAX_CHUNK_TRIGGERS {
            return Err(ProtoError::InvalidPayload(
                "trigger_count exceeds 16",
            ));
        }

        let triggers_end = hdr_end
            .checked_add(trigger_count.saturating_mul(4))
            .ok_or(ProtoError::TruncatedFrame)?;
        if triggers_end > buf.len() {
            return Err(ProtoError::TruncatedFrame);
        }
        let mut trigger_ids = Vec::with_capacity(trigger_count);
        for i in 0..trigger_count {
            let off = hdr_end + i * 4;
            trigger_ids.push(VocabTriggerId(get_u32(buf, off)?));
        }
        let rgb_end = triggers_end
            .checked_add(comp_byte_len)
            .ok_or(ProtoError::TruncatedFrame)?;
        if rgb_end > buf.len() {
            return Err(ProtoError::TruncatedFrame);
        }
        let rgb_data = &buf[triggers_end..rgb_end];

        let aligned_pixels = if compressed {
            decompress_rgb_lzss(rgb_data, pixel_count)?
        } else {
            if rgb_data.len() != pixel_count.saturating_mul(3) {
                return Err(ProtoError::InvalidCompression);
            }
            let mut pixels = Vec::with_capacity(pixel_count);
            for px in rgb_data.chunks_exact(3) {
                pixels.push([px[0], px[1], px[2]]);
            }
            pixels
        };

        if raw_trim_len as usize > aligned_pixels.len().saturating_mul(3) {
            return Err(ProtoError::InvalidPayload(
                "raw_trim_len exceeds pixel bytes",
            ));
        }

        *cursor = rgb_end;
        Ok(WireChunk {
            chunk_id,
            domain_id,
            role,
            classification,
            token_cost,
            score_q16,
            raw_trim_len,
            trigger_ids,
            aligned_pixels,
        })
    }

    /// Return the trimmed chunk text as UTF-8.
    pub fn text_utf8(&self) -> Result<String, ProtoError> {
        let available = self.aligned_pixels.len().saturating_mul(3);
        let take = self.raw_trim_len as usize;
        if take > available {
            return Err(ProtoError::InvalidPayload(
                "raw_trim_len exceeds pixel bytes",
            ));
        }
        let mut bytes = Vec::with_capacity(take);
        for px in &self.aligned_pixels {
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
        String::from_utf8(bytes).map_err(|_| ProtoError::InvalidUtf8)
    }
}

/// PREFETCH request payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefetchReq {
    pub budget_tokens: u16,
    pub max_chunks: u16,
    pub max_classification: u8,
    pub domains: Vec<u16>,
    pub query: String,
}

impl PrefetchReq {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        let domain_count = u8::try_from(self.domains.len())
            .map_err(|_| ProtoError::InvalidPayload("domain_count exceeds u8"))?;
        let query_bytes = self.query.as_bytes();
        let query_len = u16::try_from(query_bytes.len())
            .map_err(|_| ProtoError::InvalidPayload("query exceeds u16 bytes"))?;
        let mut buf = Vec::new();
        put_u16(&mut buf, self.budget_tokens);
        put_u16(&mut buf, self.max_chunks);
        buf.push(self.max_classification);
        buf.push(domain_count);
        put_u16(&mut buf, query_len);
        for &domain in &self.domains {
            put_u16(&mut buf, domain);
        }
        buf.extend_from_slice(query_bytes);
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < 8 {
            return Err(ProtoError::TruncatedFrame);
        }
        let budget_tokens = get_u16(buf, 0)?;
        let max_chunks = get_u16(buf, 2)?;
        let max_classification = buf[4];
        let domain_count = buf[5] as usize;
        let query_len = get_u16(buf, 6)? as usize;
        let domains_bytes = domain_count
            .checked_mul(2)
            .ok_or(ProtoError::TruncatedFrame)?;
        let domains_end = 8usize
            .checked_add(domains_bytes)
            .ok_or(ProtoError::TruncatedFrame)?;
        if domains_end > buf.len() {
            return Err(ProtoError::TruncatedFrame);
        }
        let mut domains = Vec::with_capacity(domain_count);
        for i in 0..domain_count {
            domains.push(get_u16(buf, 8 + i * 2)?);
        }
        let query_end = domains_end
            .checked_add(query_len)
            .ok_or(ProtoError::TruncatedFrame)?;
        if query_end > buf.len() {
            return Err(ProtoError::TruncatedFrame);
        }
        let query = String::from_utf8(buf[domains_end..query_end].to_vec())
            .map_err(|_| ProtoError::InvalidUtf8)?;
        if query_end != buf.len() {
            return Err(ProtoError::InvalidPayload("trailing bytes in PrefetchReq"));
        }
        Ok(PrefetchReq {
            budget_tokens,
            max_chunks,
            max_classification,
            domains,
            query,
        })
    }
}

/// PREFETCH response payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefetchResp {
    pub status: u8,
    pub total_hits: u32,
    pub chunks: Vec<WireChunk>,
}

impl PrefetchResp {
    pub fn encode(&self, out: &mut Vec<u8>, compress: bool) -> Result<(), ProtoError> {
        let chunk_count = u16::try_from(self.chunks.len())
            .map_err(|_| ProtoError::InvalidPayload("chunk_count exceeds u16"))?;
        let mut buf = Vec::new();
        buf.push(self.status);
        buf.push(0u8);
        put_u16(&mut buf, chunk_count);
        put_u32(&mut buf, self.total_hits);
        for chunk in &self.chunks {
            chunk.encode(&mut buf, compress)?;
        }
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8], compressed: bool) -> Result<Self, ProtoError> {
        if buf.len() < 8 {
            return Err(ProtoError::TruncatedFrame);
        }
        let status = buf[0];
        let chunk_count = get_u16(buf, 2)? as usize;
        let total_hits = get_u32(buf, 4)?;
        let mut cursor = 8usize;
        let mut chunks = Vec::new();
        for _ in 0..chunk_count {
            chunks.push(WireChunk::decode(buf, &mut cursor, compressed)?);
        }
        if cursor != buf.len() {
            return Err(ProtoError::InvalidPayload("trailing bytes in PrefetchResp"));
        }
        Ok(PrefetchResp {
            status,
            total_hits,
            chunks,
        })
    }
}

/// TRIGGER request payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriggerReq {
    pub active_domain: u16,
    pub max_chunks: u8,
    pub max_classification: u8,
    pub vocab_ids: Vec<VocabTriggerId>,
    pub exclude_chunk_ids: Vec<u64>,
}

impl TriggerReq {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        let vocab_count = u16::try_from(self.vocab_ids.len())
            .map_err(|_| ProtoError::InvalidPayload("vocab_count exceeds u16"))?;
        let exclude_count = u16::try_from(self.exclude_chunk_ids.len())
            .map_err(|_| ProtoError::InvalidPayload("exclude_count exceeds u16"))?;
        let mut buf = Vec::new();
        put_u16(&mut buf, self.active_domain);
        buf.push(self.max_chunks);
        buf.push(self.max_classification);
        put_u16(&mut buf, vocab_count);
        put_u16(&mut buf, exclude_count);
        for id in &self.vocab_ids {
            put_u32(&mut buf, id.0);
        }
        for id in &self.exclude_chunk_ids {
            put_u64(&mut buf, *id);
        }
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < 8 {
            return Err(ProtoError::TruncatedFrame);
        }
        let active_domain = get_u16(buf, 0)?;
        let max_chunks = buf[2];
        let max_classification = buf[3];
        let vocab_count = get_u16(buf, 4)? as usize;
        let exclude_count = get_u16(buf, 6)? as usize;
        let vocab_bytes = vocab_count
            .checked_mul(4)
            .ok_or(ProtoError::TruncatedFrame)?;
        let exclude_bytes = exclude_count
            .checked_mul(8)
            .ok_or(ProtoError::TruncatedFrame)?;
        let total = 8usize
            .checked_add(vocab_bytes)
            .and_then(|v| v.checked_add(exclude_bytes))
            .ok_or(ProtoError::TruncatedFrame)?;
        if total > buf.len() {
            return Err(ProtoError::TruncatedFrame);
        }
        let mut cursor = 8usize;
        let mut vocab_ids = Vec::with_capacity(vocab_count);
        for _ in 0..vocab_count {
            vocab_ids.push(VocabTriggerId(get_u32(buf, cursor)?));
            cursor += 4;
        }
        let mut exclude_chunk_ids = Vec::with_capacity(exclude_count);
        for _ in 0..exclude_count {
            exclude_chunk_ids.push(get_u64(buf, cursor)?);
            cursor += 8;
        }
        if cursor != buf.len() {
            return Err(ProtoError::InvalidPayload("trailing bytes in TriggerReq"));
        }
        Ok(TriggerReq {
            active_domain,
            max_chunks,
            max_classification,
            vocab_ids,
            exclude_chunk_ids,
        })
    }
}

/// TRIGGER response payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriggerResp {
    pub status: u8,
    pub chunks: Vec<WireChunk>,
}

impl TriggerResp {
    pub fn encode(&self, out: &mut Vec<u8>, compress: bool) -> Result<(), ProtoError> {
        let chunk_count = u16::try_from(self.chunks.len())
            .map_err(|_| ProtoError::InvalidPayload("chunk_count exceeds u16"))?;
        let mut buf = Vec::new();
        buf.push(self.status);
        buf.push(0u8);
        put_u16(&mut buf, chunk_count);
        for chunk in &self.chunks {
            chunk.encode(&mut buf, compress)?;
        }
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8], compressed: bool) -> Result<Self, ProtoError> {
        if buf.len() < 4 {
            return Err(ProtoError::TruncatedFrame);
        }
        let status = buf[0];
        let chunk_count = get_u16(buf, 2)? as usize;
        let mut cursor = 4usize;
        let mut chunks = Vec::new();
        for _ in 0..chunk_count {
            chunks.push(WireChunk::decode(buf, &mut cursor, compressed)?);
        }
        if cursor != buf.len() {
            return Err(ProtoError::InvalidPayload("trailing bytes in TriggerResp"));
        }
        Ok(TriggerResp { status, chunks })
    }
}

/// REPACK request payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepackReq {
    pub event: RepackEvent,
    pub max_classification: u8,
    pub budget_tokens: u16,
    pub domains: Vec<u16>,
    pub ident_keys: Vec<String>,
    pub spec_texts: Vec<String>,
}

impl RepackReq {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        let domain_count = u8::try_from(self.domains.len())
            .map_err(|_| ProtoError::InvalidPayload("domain_count exceeds u8"))?;
        if self.ident_keys.len() > MAX_REPACK_IDENTS {
            return Err(ProtoError::InvalidPayload("ident_count exceeds 16"));
        }
        if self.spec_texts.len() > MAX_REPACK_SPECS {
            return Err(ProtoError::InvalidPayload("spec_count exceeds 8"));
        }
        let ident_count = self.ident_keys.len() as u8;
        let spec_count = self.spec_texts.len() as u8;
        let event_kind = match self.event {
            RepackEvent::OnError => 1u8,
            RepackEvent::StageBoundary => 2u8,
        };
        let mut buf = Vec::new();
        buf.push(event_kind);
        buf.push(self.max_classification);
        put_u16(&mut buf, self.budget_tokens);
        buf.push(domain_count);
        buf.push(ident_count);
        buf.push(spec_count);
        buf.push(0u8);
        for &domain in &self.domains {
            put_u16(&mut buf, domain);
        }
        for key in &self.ident_keys {
            encode_len_u16_str(&mut buf, key)?;
        }
        for text in &self.spec_texts {
            encode_len_u16_str(&mut buf, text)?;
        }
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < 8 {
            return Err(ProtoError::TruncatedFrame);
        }
        let event = RepackEvent::from_u8(buf[0])?;
        let max_classification = buf[1];
        let budget_tokens = get_u16(buf, 2)?;
        let domain_count = buf[4] as usize;
        let ident_count = buf[5] as usize;
        let spec_count = buf[6] as usize;
        if ident_count > MAX_REPACK_IDENTS {
            return Err(ProtoError::InvalidPayload("ident_count exceeds 16"));
        }
        if spec_count > MAX_REPACK_SPECS {
            return Err(ProtoError::InvalidPayload("spec_count exceeds 8"));
        }
        let domains_end = 8usize
            .checked_add(domain_count.saturating_mul(2))
            .ok_or(ProtoError::TruncatedFrame)?;
        if domains_end > buf.len() {
            return Err(ProtoError::TruncatedFrame);
        }
        let mut domains = Vec::with_capacity(domain_count);
        let mut cursor = 8usize;
        for _ in 0..domain_count {
            domains.push(get_u16(buf, cursor)?);
            cursor += 2;
        }
        let mut ident_keys = Vec::with_capacity(ident_count);
        for _ in 0..ident_count {
            ident_keys.push(read_len_u16_utf8(buf, &mut cursor)?);
        }
        let mut spec_texts = Vec::with_capacity(spec_count);
        for _ in 0..spec_count {
            spec_texts.push(read_len_u16_utf8(buf, &mut cursor)?);
        }
        if cursor != buf.len() {
            return Err(ProtoError::InvalidPayload("trailing bytes in RepackReq"));
        }
        Ok(RepackReq {
            event,
            max_classification,
            budget_tokens,
            domains,
            ident_keys,
            spec_texts,
        })
    }
}

/// REPACK response payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepackResp {
    pub status: u8,
    pub repack_flags: u8,
    pub total_hits: u32,
    pub chunks: Vec<WireChunk>,
}

impl RepackResp {
    pub fn encode(&self, out: &mut Vec<u8>, compress: bool) -> Result<(), ProtoError> {
        let chunk_count = u16::try_from(self.chunks.len())
            .map_err(|_| ProtoError::InvalidPayload("chunk_count exceeds u16"))?;
        let mut buf = Vec::new();
        buf.push(self.status);
        buf.push(self.repack_flags);
        put_u16(&mut buf, chunk_count);
        put_u32(&mut buf, self.total_hits);
        for chunk in &self.chunks {
            chunk.encode(&mut buf, compress)?;
        }
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8], compressed: bool) -> Result<Self, ProtoError> {
        if buf.len() < 8 {
            return Err(ProtoError::TruncatedFrame);
        }
        let status = buf[0];
        let repack_flags = buf[1];
        let chunk_count = get_u16(buf, 2)? as usize;
        let total_hits = get_u32(buf, 4)?;
        let mut cursor = 8usize;
        let mut chunks = Vec::new();
        for _ in 0..chunk_count {
            chunks.push(WireChunk::decode(buf, &mut cursor, compressed)?);
        }
        if cursor != buf.len() {
            return Err(ProtoError::InvalidPayload("trailing bytes in RepackResp"));
        }
        Ok(RepackResp {
            status,
            repack_flags,
            total_hits,
            chunks,
        })
    }
}

/// ERROR_RESP payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorResp {
    pub error_code: u16,
    pub message: String,
}

impl ErrorResp {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        let msg_bytes = self.message.as_bytes();
        let msg_len = u16::try_from(msg_bytes.len())
            .map_err(|_| ProtoError::InvalidPayload("message exceeds u16 bytes"))?;
        let mut buf = Vec::new();
        put_u16(&mut buf, self.error_code);
        put_u16(&mut buf, msg_len);
        buf.extend_from_slice(msg_bytes);
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < 4 {
            return Err(ProtoError::TruncatedFrame);
        }
        let error_code = get_u16(buf, 0)?;
        let msg_len = get_u16(buf, 2)? as usize;
        let end = 4usize
            .checked_add(msg_len)
            .ok_or(ProtoError::TruncatedFrame)?;
        if end > buf.len() {
            return Err(ProtoError::TruncatedFrame);
        }
        if end != buf.len() {
            return Err(ProtoError::InvalidPayload("trailing bytes in ErrorResp"));
        }
        let message = String::from_utf8(buf[4..end].to_vec())
            .map_err(|_| ProtoError::InvalidUtf8)?;
        Ok(ErrorResp {
            error_code,
            message,
        })
    }
}

/// AUTH request payload: 32-byte proof of the shared secret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthReq {
    pub proof: [u8; 32],
}

impl AuthReq {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        out.extend_from_slice(&self.proof);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < 32 {
            return Err(ProtoError::TruncatedFrame);
        }
        if buf.len() > 32 {
            return Err(ProtoError::InvalidPayload("trailing bytes in AuthReq"));
        }
        let mut proof = [0u8; 32];
        proof.copy_from_slice(&buf[..32]);
        Ok(AuthReq { proof })
    }
}

/// AUTH response payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthResp {
    pub status: u8,
}

impl AuthResp {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        out.push(self.status);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.is_empty() {
            return Err(ProtoError::TruncatedFrame);
        }
        if buf.len() > 1 {
            return Err(ProtoError::InvalidPayload("trailing bytes in AuthResp"));
        }
        Ok(AuthResp { status: buf[0] })
    }
}

/// INGRESS request payload pushing one fact into a live overlay domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IngestReq {
    pub domain_id: u16,
    pub role: SlotRole,
    pub classification: u8,
    pub text: String,
    pub keywords: Vec<String>,
}

impl IngestReq {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        if self.keywords.len() > u16::MAX as usize {
            return Err(ProtoError::InvalidPayload("keyword_count exceeds u16"));
        }
        let mut buf = Vec::new();
        put_u16(&mut buf, self.domain_id);
        buf.push(slot_role_to_u8(self.role));
        buf.push(self.classification);
        encode_len_u16_str(&mut buf, &self.text)?;
        put_u16(&mut buf, self.keywords.len() as u16);
        for keyword in &self.keywords {
            encode_len_u16_str(&mut buf, keyword)?;
        }
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < 4 {
            return Err(ProtoError::TruncatedFrame);
        }
        let domain_id = get_u16(buf, 0)?;
        let role = slot_role_from_u8(buf[2])?;
        let classification = buf[3];
        let mut cursor = 4usize;
        let text = read_len_u16_utf8(buf, &mut cursor)?;
        let keyword_count = get_u16(buf, cursor)? as usize;
        cursor = cursor
            .checked_add(2)
            .ok_or(ProtoError::TruncatedFrame)?;
        let mut keywords = Vec::with_capacity(keyword_count);
        for _ in 0..keyword_count {
            keywords.push(read_len_u16_utf8(buf, &mut cursor)?);
        }
        if cursor != buf.len() {
            return Err(ProtoError::InvalidPayload("trailing bytes in IngestReq"));
        }
        Ok(IngestReq {
            domain_id,
            role,
            classification,
            text,
            keywords,
        })
    }
}

/// INGRESS response payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IngestResp {
    pub status: u8,
    pub shard_epoch: u32,
    pub chunk_id: u64,
    pub added_chunks: u32,
}

impl IngestResp {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        let mut buf = Vec::with_capacity(17);
        buf.push(self.status);
        put_u32(&mut buf, self.shard_epoch);
        put_u64(&mut buf, self.chunk_id);
        put_u32(&mut buf, self.added_chunks);
        out.extend_from_slice(&buf);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < 17 {
            return Err(ProtoError::TruncatedFrame);
        }
        if buf.len() > 17 {
            return Err(ProtoError::InvalidPayload("trailing bytes in IngestResp"));
        }
        Ok(IngestResp {
            status: buf[0],
            shard_epoch: get_u32(buf, 1)?,
            chunk_id: get_u64(buf, 5)?,
            added_chunks: get_u32(buf, 13)?,
        })
    }
}

/// PING / PONG payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PingPayload {
    pub timestamp_ns: u64,
}

impl PingPayload {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), ProtoError> {
        out.extend_from_slice(&self.timestamp_ns.to_le_bytes());
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtoError> {
        if buf.len() < 8 {
            return Err(ProtoError::TruncatedFrame);
        }
        if buf.len() > 8 {
            return Err(ProtoError::InvalidPayload("trailing bytes in PingPayload"));
        }
        Ok(PingPayload {
            timestamp_ns: get_u64(buf, 0)?,
        })
    }
}

fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn get_u16(buf: &[u8], off: usize) -> Result<u16, ProtoError> {
    let end = off
        .checked_add(2)
        .ok_or(ProtoError::TruncatedFrame)?;
    let slice = buf
        .get(off..end)
        .ok_or(ProtoError::TruncatedFrame)?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_| ProtoError::TruncatedFrame)?;
    Ok(u16::from_le_bytes(arr))
}

fn get_u32(buf: &[u8], off: usize) -> Result<u32, ProtoError> {
    let end = off
        .checked_add(4)
        .ok_or(ProtoError::TruncatedFrame)?;
    let slice = buf
        .get(off..end)
        .ok_or(ProtoError::TruncatedFrame)?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| ProtoError::TruncatedFrame)?;
    Ok(u32::from_le_bytes(arr))
}

fn get_u64(buf: &[u8], off: usize) -> Result<u64, ProtoError> {
    let end = off
        .checked_add(8)
        .ok_or(ProtoError::TruncatedFrame)?;
    let slice = buf
        .get(off..end)
        .ok_or(ProtoError::TruncatedFrame)?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| ProtoError::TruncatedFrame)?;
    Ok(u64::from_le_bytes(arr))
}

fn encode_len_u16_str(buf: &mut Vec<u8>, s: &str) -> Result<(), ProtoError> {
    let bytes = s.as_bytes();
    let len = u16::try_from(bytes.len())
        .map_err(|_| ProtoError::InvalidPayload("string exceeds u16 bytes"))?;
    put_u16(buf, len);
    buf.extend_from_slice(bytes);
    Ok(())
}

fn read_len_u16_utf8(buf: &[u8], cursor: &mut usize) -> Result<String, ProtoError> {
    let start = *cursor;
    let len = get_u16(buf, start)? as usize;
    let data_start = start
        .checked_add(2)
        .ok_or(ProtoError::TruncatedFrame)?;
    let data_end = data_start
        .checked_add(len)
        .ok_or(ProtoError::TruncatedFrame)?;
    let slice = buf
        .get(data_start..data_end)
        .ok_or(ProtoError::TruncatedFrame)?;
    let s = String::from_utf8(slice.to_vec()).map_err(|_| ProtoError::InvalidUtf8)?;
    *cursor = data_end;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sample_pixels(text: &str) -> (Vec<[u8; 3]>, u16) {
        let raw = text.as_bytes();
        let trim_len = raw.len() as u16;
        let mut padded = raw.to_vec();
        while !padded.len().is_multiple_of(3) {
            padded.push(b' ');
        }
        let mut pixels = Vec::with_capacity(padded.len() / 3);
        for chunk in padded.chunks_exact(3) {
            pixels.push([chunk[0], chunk[1], chunk[2]]);
        }
        (pixels, trim_len)
    }

    fn sample_chunk(text: &str) -> WireChunk {
        let (aligned_pixels, raw_trim_len) = sample_pixels(text);
        WireChunk {
            chunk_id: 0x1234_5678_9ABC_DEF0,
            domain_id: 2,
            role: SlotRole::PastFact,
            classification: 1,
            token_cost: 42,
            score_q16: 0xC000,
            raw_trim_len,
            trigger_ids: vec![
                VocabTriggerId::from_rgb([0x12, 0x34, 0x56]),
                VocabTriggerId::from_content_unit("rust"),
            ],
            aligned_pixels,
        }
    }

    #[test]
    fn crc32c_standard_vector() {
        const CHECK: u32 = crc32c(b"123456789");
        assert_eq!(CHECK, 0xE306_9283);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0);
    }

    #[test]
    fn hash_and_trigger_ids() {
        assert_eq!(fnv1a32(b""), 0x811c_9dc5);
        assert_eq!(fnv1a32(b"a"), 0xE40C_292C);
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        let rgb = VocabTriggerId::from_rgb([0x12, 0x34, 0x56]);
        assert_eq!(rgb.0, 0x0012_3456);
        assert!(!rgb.is_content_unit());
        let unit = VocabTriggerId::from_content_unit("Rust");
        assert!(unit.is_content_unit());
        assert_eq!(unit.0 & 0x8000_0000, 0x8000_0000);
    }

    #[allow(dead_code)]
    fn frame_bytes(opcode: Opcode, flags: u16, payload: Vec<u8>) -> Vec<u8> {
        let frame = Frame::new(opcode, flags, 77, 3, payload).unwrap();
        let mut bytes = Vec::new();
        frame.write_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn frame_roundtrip_and_checksum_bit_flips() {
        let payload = 0x0102_0304_0506_0708u64.to_le_bytes().to_vec();
        let frame = Frame::new(Opcode::Ping, FLAG_HIGH_PRIORITY, 99, 11, payload).unwrap();
        let mut bytes = Vec::new();
        frame.write_to(&mut bytes).unwrap();
        assert_eq!(bytes.len(), FRAME_HEADER_LEN + 8);
        let mut reader = Cursor::new(&bytes);
        let decoded = Frame::read_from(&mut reader).unwrap();
        assert_eq!(frame, decoded);

        let mut bad_header = bytes.clone();
        bad_header[6] ^= 0x01;
        let mut reader = Cursor::new(&bad_header);
        assert!(matches!(
            Frame::read_from(&mut reader),
            Err(ProtoError::HeaderChecksumMismatch)
        ));

        let mut bad_payload = bytes.clone();
        let last = bad_payload.len() - 1;
        bad_payload[last] ^= 0x01;
        let mut reader = Cursor::new(&bad_payload);
        assert!(matches!(
            Frame::read_from(&mut reader),
            Err(ProtoError::PayloadChecksumMismatch)
        ));

        let mut truncated = bytes.clone();
        truncated.pop();
        let mut reader = Cursor::new(&truncated);
        assert!(matches!(
            Frame::read_from(&mut reader),
            Err(ProtoError::TruncatedFrame)
        ));
    }

    #[test]
    fn frame_header_rejects_bad_fields_and_oversize_payload() {
        let mut raw = [0u8; FRAME_HEADER_LEN];
        raw[0..4].copy_from_slice(&FRAME_MAGIC);
        raw[4] = PROTO_VERSION;
        raw[5] = Opcode::Ping as u8;
        raw[20..24].copy_from_slice(&(MAX_FRAME_PAYLOAD + 1).to_le_bytes());
        let crc = crc32c(&raw[..24]);
        raw[24..28].copy_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            FrameHeader::decode(&raw),
            Err(ProtoError::PayloadTooLarge(v)) if v == MAX_FRAME_PAYLOAD + 1
        ));

        let too_large = vec![0u8; MAX_FRAME_PAYLOAD as usize + 1];
        assert!(matches!(
            Frame::new(Opcode::Ping, 0, 1, 0, too_large),
            Err(ProtoError::PayloadTooLarge(_))
        ));

        let mut bad_magic = raw;
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            FrameHeader::decode(&bad_magic),
            Err(ProtoError::InvalidMagic)
        ));
        let mut bad_opcode = raw;
        bad_opcode[5] = 0x55;
        let crc2 = crc32c(&bad_opcode[..24]);
        bad_opcode[24..28].copy_from_slice(&crc2.to_le_bytes());
        assert!(matches!(
            FrameHeader::decode(&bad_opcode),
            Err(ProtoError::InvalidOpcode(0x55))
        ));
        assert!(matches!(Opcode::from_u8(0x00), Err(ProtoError::InvalidOpcode(0x00))));
        assert!(matches!(
            RepackEvent::from_u8(9),
            Err(ProtoError::InvalidRepackEvent(9))
        ));
    }

    #[test]
    fn rgb_lzss_roundtrip_and_malformed_rejection() {
        let mut pixels = Vec::new();
        for i in 0..80u8 {
            pixels.push([i, i.wrapping_mul(3), i ^ 0x55]);
        }
        for _ in 0..60 {
            pixels.push([b'R', b'G', b'B']);
        }
        let compressed = compress_rgb_lzss(&pixels);
        assert!(!compressed.is_empty());
        assert!(compressed.len() < pixels.len() * 3);
        let decoded = decompress_rgb_lzss(&compressed, pixels.len()).unwrap();
        assert_eq!(decoded, pixels);

        assert!(compress_rgb_lzss(&[]).is_empty());
        assert_eq!(
            decompress_rgb_lzss(&[], 0).unwrap(),
            Vec::<[u8; 3]>::new()
        );

        assert!(decompress_rgb_lzss(&[0x00], 1).is_err());
        assert!(decompress_rgb_lzss(&[0x00, 1, 2, 3, 4], 2).is_err());
        assert!(decompress_rgb_lzss(&[0x01, 0x10, 0x00], 2).is_err());
        assert!(decompress_rgb_lzss(&[0x02, 1, 2, 3, 0, 0], 2).is_err());
        assert!(decompress_rgb_lzss(&[0x00, 1, 2, 3, 4, 5, 6], 1).is_err());
    }

    #[test]
    fn wire_chunk_roundtrip_compressed_and_uncompressed() {
        let chunk = sample_chunk("Rust TCP protocol");
        for compress in [false, true] {
            let mut buf = Vec::new();
            chunk.encode(&mut buf, compress).unwrap();
            let mut cursor = 0usize;
            let decoded = WireChunk::decode(&buf, &mut cursor, compress).unwrap();
            assert_eq!(decoded, chunk);
            assert_eq!(cursor, buf.len());
            assert_eq!(decoded.text_utf8().unwrap(), "Rust TCP protocol");
        }

        let jp = sample_chunk("日本語の知識チャンク");
        for compress in [false, true] {
            let mut buf = Vec::new();
            jp.encode(&mut buf, compress).unwrap();
            let mut cursor = 0usize;
            let decoded = WireChunk::decode(&buf, &mut cursor, compress).unwrap();
            assert_eq!(decoded, jp);
            assert_eq!(decoded.text_utf8().unwrap(), "日本語の知識チャンク");
        }
    }

    #[test]
    fn wire_chunk_rejects_invalid_role_and_utf8() {
        let chunk = sample_chunk("abc");
        let mut buf = Vec::new();
        chunk.encode(&mut buf, false).unwrap();
        buf[10] = 9;
        let mut cursor = 0usize;
        assert!(matches!(
            WireChunk::decode(&buf, &mut cursor, false),
            Err(ProtoError::InvalidSlotRole(9))
        ));

        let bad_utf8 = WireChunk {
            chunk_id: 1,
            domain_id: 1,
            role: SlotRole::CurrentFact,
            classification: 0,
            token_cost: 1,
            score_q16: 0,
            raw_trim_len: 3,
            trigger_ids: Vec::new(),
            aligned_pixels: vec![[0xFF, 0xFE, 0xFD]],
        };
        assert!(matches!(bad_utf8.text_utf8(), Err(ProtoError::InvalidUtf8)));
    }

    #[test]
    fn prefetch_req_resp_roundtrip() {
        let req = PrefetchReq {
            budget_tokens: 100,
            max_chunks: 16,
            max_classification: 2,
            domains: vec![1, 2, 3],
            query: "Rust の TCP 設計".to_string(),
        };
        let mut req_buf = Vec::new();
        req.encode(&mut req_buf).unwrap();
        assert_eq!(PrefetchReq::decode(&req_buf).unwrap(), req);

        let resp = PrefetchResp {
            status: 0,
            total_hits: 7,
            chunks: vec![sample_chunk("chunk one"), sample_chunk("chunk two")],
        };
        for compress in [false, true] {
            let mut resp_buf = Vec::new();
            resp.encode(&mut resp_buf, compress).unwrap();
            assert_eq!(PrefetchResp::decode(&resp_buf, compress).unwrap(), resp);
        }
    }

    #[test]
    fn trigger_req_resp_roundtrip() {
        let req = TriggerReq {
            active_domain: 2,
            max_chunks: 4,
            max_classification: 1,
            vocab_ids: vec![
                VocabTriggerId::from_rgb([1, 2, 3]),
                VocabTriggerId::from_content_unit("漢字"),
            ],
            exclude_chunk_ids: vec![10, 20, 30],
        };
        let mut buf = Vec::new();
        req.encode(&mut buf).unwrap();
        assert_eq!(TriggerReq::decode(&buf).unwrap(), req);

        let resp = TriggerResp {
            status: 1,
            chunks: vec![sample_chunk("trigger one")],
        };
        for compress in [false, true] {
            let mut resp_buf = Vec::new();
            resp.encode(&mut resp_buf, compress).unwrap();
            assert_eq!(TriggerResp::decode(&resp_buf, compress).unwrap(), resp);
        }
    }

    #[test]
    fn repack_req_resp_roundtrip() {
        let req = RepackReq {
            event: RepackEvent::StageBoundary,
            max_classification: 2,
            budget_tokens: 100,
            domains: vec![1, 3],
            ident_keys: vec!["E1234".to_string(), "foo::bar".to_string()],
            spec_texts: vec!["不足している仕様語彙".to_string()],
        };
        let mut buf = Vec::new();
        req.encode(&mut buf).unwrap();
        assert_eq!(RepackReq::decode(&buf).unwrap(), req);

        let mut bad = buf.clone();
        bad[0] = 9;
        assert!(matches!(
            RepackReq::decode(&bad),
            Err(ProtoError::InvalidRepackEvent(9))
        ));

        let resp = RepackResp {
            status: 0,
            repack_flags: 1,
            total_hits: 3,
            chunks: vec![sample_chunk("repack one"), sample_chunk("repack two")],
        };
        for compress in [false, true] {
            let mut resp_buf = Vec::new();
            resp.encode(&mut resp_buf, compress).unwrap();
            assert_eq!(RepackResp::decode(&resp_buf, compress).unwrap(), resp);
        }
    }

    #[test]
    fn sha256_nist_abc_vector() {
        let digest = sha256(b"abc");
        let expected = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(digest, expected);
        let empty = sha256(b"");
        assert_eq!(
            empty[..4],
            [0xe3, 0xb0, 0xc4, 0x42],
            "empty string SHA-256 prefix mismatch"
        );
        let proof = auth_proof_for_token("s3cr3t-test-token");
        assert_ne!(proof, sha256(b"s3cr3t-test-token"));
        assert_eq!(proof, sha256(b"babelea-bbl2-auth-v1:s3cr3t-test-token"));
    }

    #[test]
    fn constant_time_eq_32_matches_digests() {
        let mut left = auth_proof_for_token("token-a");
        let left_copy = left;
        assert!(constant_time_eq_32(&left, &left_copy));
        left[31] ^= 0x80;
        assert!(!constant_time_eq_32(&left, &left_copy));
        let mut differing = left_copy;
        differing[0] ^= 0x01;
        assert!(!constant_time_eq_32(&left, &differing));
    }

    #[test]
    fn auth_req_resp_roundtrip() {
        let req = AuthReq {
            proof: auth_proof_for_token("secret"),
        };
        let mut buf = Vec::new();
        req.encode(&mut buf).unwrap();
        assert_eq!(buf.len(), 32);
        assert_eq!(AuthReq::decode(&buf).unwrap(), req);
        assert!(matches!(
            AuthReq::decode(&buf[..31]),
            Err(ProtoError::TruncatedFrame)
        ));
        buf.push(0);
        assert!(matches!(
            AuthReq::decode(&buf),
            Err(ProtoError::InvalidPayload(_))
        ));

        let resp = AuthResp { status: 0 };
        let mut buf = Vec::new();
        resp.encode(&mut buf).unwrap();
        assert_eq!(buf.len(), 1);
        assert_eq!(AuthResp::decode(&buf).unwrap(), resp);
        assert!(matches!(
            AuthResp::decode(&[]),
            Err(ProtoError::TruncatedFrame)
        ));
        assert!(matches!(
            AuthResp::decode(&[0, 1]),
            Err(ProtoError::InvalidPayload(_))
        ));
    }

    #[test]
    fn ingest_req_resp_roundtrip() {
        let req = IngestReq {
            domain_id: 3,
            role: SlotRole::Intention,
            classification: 2,
            text: "新しい事実は東京リージョンで稼働する。".to_string(),
            keywords: vec!["東京リージョン".to_string(), "fact".to_string()],
        };
        let mut buf = Vec::new();
        req.encode(&mut buf).unwrap();
        assert_eq!(IngestReq::decode(&buf).unwrap(), req);

        let mut bad_role = buf.clone();
        bad_role[2] = 9;
        assert!(matches!(
            IngestReq::decode(&bad_role),
            Err(ProtoError::InvalidSlotRole(9))
        ));
        let mut trailing = buf.clone();
        trailing.push(0);
        assert!(matches!(
            IngestReq::decode(&trailing),
            Err(ProtoError::InvalidPayload(_))
        ));

        let resp = IngestResp {
            status: 0,
            shard_epoch: 42,
            chunk_id: 0x0003_0000_0000_0007,
            added_chunks: 2,
        };
        let mut resp_buf = Vec::new();
        resp.encode(&mut resp_buf).unwrap();
        assert_eq!(resp_buf.len(), 17);
        assert_eq!(IngestResp::decode(&resp_buf).unwrap(), resp);
        assert!(matches!(
            IngestResp::decode(&resp_buf[..16]),
            Err(ProtoError::TruncatedFrame)
        ));
        resp_buf.push(0);
        assert!(matches!(
            IngestResp::decode(&resp_buf),
            Err(ProtoError::InvalidPayload(_))
        ));
    }

    #[test]
    fn error_and_ping_roundtrip() {
        let err = ErrorResp {
            error_code: 404,
            message: "unknown domain".to_string(),
        };
        let mut buf = Vec::new();
        err.encode(&mut buf).unwrap();
        assert_eq!(ErrorResp::decode(&buf).unwrap(), err);

        let ping = PingPayload {
            timestamp_ns: 0x0123_4567_89AB_CDEF,
        };
        let mut buf = Vec::new();
        ping.encode(&mut buf).unwrap();
        assert_eq!(buf.len(), 8);
        assert_eq!(PingPayload::decode(&buf).unwrap(), ping);
    }
}
