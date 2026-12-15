//! Pure-Rust `MinidoraForJapaneseSpeech` (`summerAIO/Minidora-Audio`, revision `9b5b140`,
//! `178,622` speech parameters on top of the frozen `3,420,160`-parameter `PNRLM4` backbone).
//!
//! This module is a faithful port of `modeling_pnrlm4.py` lines 304-882:
//! - dictionary-free **kana -> HTS full-context** frontend (`kana_labels`, `split_ja_chunks`);
//! - outer-`*` / single-`?` **wildcard context predicates** (`WildcardPattern`);
//! - the **sparse threshold network** that turns Minidora's programmed RGB head into
//!   per-state leaf selection (`MinidoraSpeechEngine`);
//! - **5 ms duration allocation** + **pentadiagonal banded Cholesky MLPG** + **global variance**
//!   postfilter (`trajectory`);
//! - a **warped minimum-phase mel-cepstrum vocoder** at 48 kHz with 2x anti-aliased decimation
//!   to 24 kHz, plus a 16-bit PCM `RIFF/WAVE` writer carrying the CC BY 3.0 attribution
//!   `LIST/INFO/ICMT` chunk (`vocode`, `speak_to_wav`).
//!
//! Constraints: `std` only, no external crates, no `unsafe`.
//!
//! The voice tensors adapt HTS Voice "Mei" (CC BY 3.0, Nagoya Institute of Technology /
//! MMDAgent Project Team); the credit string travels with every generated WAV file.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::pnrlm4::{AgentState, Pnrlm4Model, XorShift64, E};
use crate::safetensors::SafeTensors;

/// Default output sample rate of `MinidoraForJapaneseSpeech`.
pub const DEFAULT_SAMPLE_RATE: u32 = 24_000;
/// Analysis/synthesis hop (5 ms at 24 kHz).
pub const SPEECH_HOP: usize = 240;
/// FFT size of the warped mel-cepstrum vocoder.
pub const SPEECH_NFFT: usize = 1024;
/// Number of mel-cepstrum orders kept by the vocoder.
pub const MCP_ORDER: usize = 35;
/// Number of excitation filter taps kept per frame.
pub const LPF_TAPS: usize = 31;
/// First-order all-pass warping coefficient of the 48 kHz mel-cepstrum basis.
pub const WARP_ALPHA: f64 = 0.55;
/// Group delay (in samples) applied to the noise branch of the vocoder.
pub const WARP_GROUP_DELAY: usize = 15;
/// Number of leaves of each gate group (`1 + 5 + 5 + 5 + 1 + 1`).
pub const GATE_GROUPS: usize = 18;
/// Mel-cepstrum PDF width (`6 x 35`).
const MCP_DIM: usize = 210;
/// Duration PDF width (`6` statistics x `5` states, only the first `5` means are used).
const DUR_DIM: usize = 10;
/// log-F0 PDF width (`6` statistics + `1` voicing flag).
const LF0_DIM: usize = 7;
/// Excitation filter PDF width (`2 x 31`).
const LPF_DIM: usize = 62;
/// Global-variance PDF width of the mel-cepstrum (`2 x 35`).
const GV_MCP_DIM: usize = 70;
/// Global-variance PDF width of the log-F0 (`2 x 1`).
const GV_LF0_DIM: usize = 2;
/// Vocoder synthesis rate (twice the output rate) used by the pulse/noise excitation.
const SYNTH_RATE: f64 = 48_000.0;
/// Anti-aliasing low-pass corner as a fraction of the *post*-decimation Nyquist.
const DECIM_FC: f64 = 0.45;
/// Anti-aliasing FIR length (odd, so the filter is symmetric around a sample).
const DECIM_TAPS: usize = 63;
/// High-pass corner applied after decimation.
const HIGHPASS_HZ: f64 = 50.0;

// ---------------------------------------------------------------------------------------------
// WSP-JA configuration
// ---------------------------------------------------------------------------------------------

/// `wsp_ja` section of the `MinidoraForJapaneseSpeech` `config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WspJaConfig {
    /// 53 HTS phone symbols (`A` .. `zy`), in the exact order of the 253-row gate network.
    pub phones: Vec<String>,
    /// Context wildcard patterns (outer `*` only, single-character `?`).
    pub patterns: Vec<String>,
    /// 19 cumulative leaf offsets delimiting the 18 gate groups.
    pub offsets: Vec<usize>,
    /// Number of compiled context questions (`441`).
    pub num_context: usize,
    /// CC BY 3.0 attribution written into every WAV file.
    pub credit: String,
    /// Output sample rate (`24000`).
    pub sample_rate: u32,
}

impl WspJaConfig {
    /// Reads and parses a `config.json`, searching for the nested `wsp_ja` object.
    pub fn load_from_json(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    /// Parses the `wsp_ja` section out of a full HuggingFace `config.json` string.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let root = JsonParser::new(raw).parse_document()?;
        let obj = root.get("wsp_ja").unwrap_or(&root);

        let phones = obj
            .get("phones")
            .ok_or_else(|| "wsp_ja.phones is missing".to_string())?
            .as_array()
            .ok_or_else(|| "wsp_ja.phones must be an array".to_string())?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| "wsp_ja.phones entries must be strings".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;

        let patterns = match obj.get("patterns").and_then(Json::as_array) {
            Some(items) => items
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(|s| s.to_string())
                        .ok_or_else(|| "wsp_ja.patterns entries must be strings".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?,
            None => Vec::new(),
        };

        let offsets = obj
            .get("offsets")
            .ok_or_else(|| "wsp_ja.offsets is missing".to_string())?
            .as_array()
            .ok_or_else(|| "wsp_ja.offsets must be an array".to_string())?
            .iter()
            .map(|v| {
                v.as_usize()
                    .ok_or_else(|| "wsp_ja.offsets entries must be non-negative integers".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;

        let num_context = obj
            .get("num_context")
            .and_then(Json::as_usize)
            .ok_or_else(|| "wsp_ja.num_context is missing".to_string())?;

        let credit = obj
            .get("credit")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();

        let sample_rate = obj
            .get("sample_rate")
            .and_then(Json::as_usize)
            .unwrap_or(DEFAULT_SAMPLE_RATE as usize) as u32;

        let cfg = Self {
            phones,
            patterns,
            offsets,
            num_context,
            credit,
            sample_rate,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Structural validation shared by both constructors.
    pub fn validate(&self) -> Result<(), String> {
        if self.phones.is_empty() {
            return Err("wsp_ja.phones must not be empty".into());
        }
        if self.sample_rate == 0 {
            return Err("wsp_ja.sample_rate must be positive".into());
        }
        if self.num_context == 0 {
            return Err("wsp_ja.num_context must be positive".into());
        }
        if self.offsets.len() != GATE_GROUPS + 1 {
            return Err(format!(
                "wsp_ja.offsets must hold {} cumulative offsets, got {}",
                GATE_GROUPS + 1,
                self.offsets.len()
            ));
        }
        for w in self.offsets.windows(2) {
            if w[1] < w[0] {
                return Err("wsp_ja.offsets must be non-decreasing".into());
            }
        }
        Ok(())
    }

    /// Resolves `config.json` next to a weights file, unless an explicit path was provided.
    pub fn resolve_config_path(
        weights_path: &Path,
        explicit: Option<&Path>,
    ) -> Result<PathBuf, String> {
        if let Some(p) = explicit {
            return Ok(p.to_path_buf());
        }
        let candidate = weights_path.with_file_name("config.json");
        if candidate.is_file() {
            Ok(candidate)
        } else {
            Err(format!(
                "no config.json next to {}; pass the path explicitly",
                weights_path.display()
            ))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Minimal JSON reader (nested objects, arrays, escapes, surrogate pairs)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Json {
    Null,
    /// Parsed for completeness; `wsp_ja` carries no boolean fields.
    #[allow(dead_code)]
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    fn as_array(&self) -> Option<&[Json]> {
        if let Json::Arr(items) = self {
            Some(items.as_slice())
        } else {
            None
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Json::Num(n) if n.is_finite() && *n >= 0.0 => Some(*n as usize),
            Json::Str(s) => s.parse::<usize>().ok(),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn parse_document(mut self) -> Result<Json, String> {
        let value = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!("trailing JSON content at byte {}", self.pos));
        }
        Ok(value)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.bytes.get(self.pos) {
            None => Err("unexpected end of JSON".into()),
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => Ok(Json::Str(self.parse_string()?)),
            Some(b't') => self.parse_literal("true", Json::Bool(true)),
            Some(b'f') => self.parse_literal("false", Json::Bool(false)),
            Some(b'n') => self.parse_literal("null", Json::Null),
            Some(_) => self.parse_number(),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(literal.as_bytes()) {
            self.pos += literal.len();
            Ok(value)
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut fields = Vec::new();
        loop {
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Obj(fields));
                }
                Some(b',') => self.pos += 1,
                Some(b'"') => {
                    let key = self.parse_string()?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return Err(format!("expected ':' at byte {}", self.pos));
                    }
                    self.pos += 1;
                    let value = self.parse_value()?;
                    fields.push((key, value));
                }
                _ => return Err(format!("expected object key at byte {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Arr(items));
                }
                Some(b',') => self.pos += 1,
                None => return Err("unterminated JSON array".into()),
                Some(_) => items.push(self.parse_value()?),
            }
        }
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
            )
        {
            self.pos += 1;
        }
        if start == self.pos {
            return Err(format!("expected JSON number at byte {start}"));
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| format!("invalid number encoding: {e}"))?;
        text.parse::<f64>()
            .map(Json::Num)
            .map_err(|e| format!("invalid JSON number {text:?}: {e}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "unterminated JSON escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut cp = self.parse_hex4()?;
                            if (0xD800..0xDC00).contains(&cp) {
                                if self.bytes.get(self.pos) == Some(&b'\\')
                                    && self.bytes.get(self.pos + 1) == Some(&b'u')
                                {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if !(0xDC00..0xE000).contains(&low) {
                                        return Err("invalid \\u low surrogate".into());
                                    }
                                    cp = 0x1_0000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                                } else {
                                    return Err("unpaired \\u high surrogate".into());
                                }
                            }
                            out.push(
                                char::from_u32(cp)
                                    .ok_or_else(|| format!("invalid code point U+{cp:04X}"))?,
                            );
                        }
                        other => {
                            return Err(format!("invalid JSON escape \\{}", other as char));
                        }
                    }
                }
                _ => {
                    let start = self.pos;
                    while self.pos < self.bytes.len()
                        && self.bytes[self.pos] != b'"'
                        && self.bytes[self.pos] != b'\\'
                    {
                        self.pos += 1;
                    }
                    out.push_str(
                        std::str::from_utf8(&self.bytes[start..self.pos])
                            .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?,
                    );
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value = 0u32;
        for _ in 0..4 {
            let c = *self
                .bytes
                .get(self.pos)
                .ok_or_else(|| "truncated \\u escape".to_string())?;
            self.pos += 1;
            let digit = match c {
                b'0'..=b'9' => (c - b'0') as u32,
                b'a'..=b'f' => (c - b'a' + 10) as u32,
                b'A'..=b'F' => (c - b'A' + 10) as u32,
                _ => return Err("invalid hex digit in \\u escape".into()),
            };
            value = value * 16 + digit;
        }
        Ok(value)
    }
}

// ---------------------------------------------------------------------------------------------
// Kana -> HTS full-context frontend
// ---------------------------------------------------------------------------------------------

/// One mora, factored into onset and nucleus (or a single standalone phoneme).
type Mora = Vec<&'static str>;

fn kana_map() -> &'static HashMap<String, Mora> {
    static MAP: OnceLock<HashMap<String, Mora>> = OnceLock::new();
    MAP.get_or_init(kana_inventory)
}

fn kana_inventory() -> HashMap<String, Mora> {
    // Kana are factored into onset and nucleus. A standalone mora can have one phoneme.
    let mut table: HashMap<String, Mora> = HashMap::new();
    let rows: [(&str, &str); 13] = [
        ("アイウエオ", ""),
        ("カキクケコ", "k"),
        ("ガギグゲゴ", "g"),
        ("サシスセソ", "s"),
        ("ザジズゼゾ", "z"),
        ("タチツテト", "t"),
        ("ダヂヅデド", "d"),
        ("ナニヌネノ", "n"),
        ("ハヒフヘホ", "h"),
        ("バビブベボ", "b"),
        ("パピプペポ", "p"),
        ("マミムメモ", "m"),
        ("ラリルレロ", "r"),
    ];
    for (chars, onset) in rows {
        for (ch, vowel) in chars.chars().zip(["a", "i", "u", "e", "o"]) {
            let phones = if onset.is_empty() {
                vec![vowel]
            } else {
                vec![onset, vowel]
            };
            table.insert(ch.to_string(), phones);
        }
    }

    let explicit: [(&str, &[&str]); 30] = [
        ("シ", &["sh", "i"]),
        ("ジ", &["j", "i"]),
        ("ヂ", &["j", "i"]),
        ("ヅ", &["z", "u"]),
        ("チ", &["ch", "i"]),
        ("ツ", &["ts", "u"]),
        ("フ", &["f", "u"]),
        ("ン", &["N"]),
        ("ッ", &["cl"]),
        ("ワ", &["w", "a"]),
        ("ヰ", &["i"]),
        ("ヱ", &["e"]),
        ("ヲ", &["o"]),
        ("ヤ", &["y", "a"]),
        ("ユ", &["y", "u"]),
        ("ヨ", &["y", "o"]),
        ("ヴ", &["v", "u"]),
        ("イェ", &["y", "e"]),
        ("ティ", &["t", "i"]),
        ("ディ", &["d", "i"]),
        ("トゥ", &["t", "u"]),
        ("ドゥ", &["d", "u"]),
        ("スィ", &["s", "i"]),
        ("ズィ", &["z", "i"]),
        ("ウィ", &["w", "i"]),
        ("ウェ", &["w", "e"]),
        ("ウォ", &["w", "o"]),
        ("ウァ", &["w", "a"]),
        ("クヮ", &["k", "a"]),
        ("グヮ", &["g", "a"]),
    ];
    for (kana, phones) in explicit {
        table.insert(kana.to_string(), phones.to_vec());
    }

    let palatal_bases = [
        'キ', 'ギ', 'シ', 'ジ', 'ヂ', 'チ', 'ニ', 'ヒ', 'ビ', 'ピ', 'ミ', 'リ', 'テ', 'デ', 'フ',
        'ヴ',
    ];
    let palatal_onsets = [
        "ky", "gy", "sh", "j", "j", "ch", "ny", "hy", "by", "py", "my", "ry", "ty", "dy", "hy",
        "by",
    ];
    for (base, onset) in palatal_bases.iter().zip(palatal_onsets) {
        for (suffix, vowel) in "ャュョェ".chars().zip(["a", "u", "o", "e"]) {
            table.insert(format!("{base}{suffix}"), vec![onset_dyn(onset), vowel]);
        }
    }
    // The onset strings above are the only dynamically borrowed ones; intern them so every
    // mora phone stays `&'static str`.
    let labial_bases = ['フ', 'ヴ', 'ツ', 'ク', 'グ'];
    let labial_onsets = ["f", "v", "ts", "k", "g"];
    for (base, onset) in labial_bases.iter().zip(labial_onsets) {
        for (suffix, vowel) in "ァィェォ".chars().zip(["a", "i", "e", "o"]) {
            table.insert(format!("{base}{suffix}"), vec![onset_dyn(onset), vowel]);
        }
    }

    for (small, big) in "ァィゥェォャュョヮヵヶ"
        .chars()
        .zip("アイウエオヤユヨワカケ".chars())
    {
        if let Some(phones) = table.get(&big.to_string()).cloned() {
            table.insert(small.to_string(), phones);
        }
    }
    for (ch, vowel) in "ヷヸヹヺ".chars().zip(["a", "i", "e", "o"]) {
        table.insert(ch.to_string(), vec!["v", vowel]);
    }
    table
}

/// Interns one of the fixed onset literals so inventories stay `&'static str`.
fn onset_dyn(s: &str) -> &'static str {
    const ONSETS: [&str; 30] = [
        "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "r", "ky", "gy", "sh", "j", "ch",
        "ny", "hy", "by", "py", "my", "ry", "ty", "dy", "f", "v", "ts", "gw", "kw",
    ];
    ONSETS
        .iter()
        .copied()
        .find(|cand| *cand == s)
        .unwrap_or("k")
}
const LONG_VOWEL_ERR: &str = "長音符「ー」は母音または「ん」の直後に置いてください。";

/// Orthographic fixes for the greeting and particle cases upstream special-cases.
fn fix_particles(word: &str) -> String {
    const WORDS: [&str; 9] = [
        "わたし",
        "ぼく",
        "これ",
        "あれ",
        "それ",
        "きょう",
        "みんな",
        "みにどら",
        "にほんご",
    ];
    let chars: Vec<char> = word.chars().collect();
    let mut out = String::with_capacity(word.len());
    for (idx, &c) in chars.iter().enumerate() {
        if c == 'は' && idx > 0 {
            let prev = chars[idx - 1];
            let katakana_tail = ('ァ'..='ヺ').contains(&prev) || prev == 'ー';
            let mut word_tail = false;
            for w in WORDS {
                let wlen = w.chars().count();
                if idx >= wlen && chars[idx - wlen..idx].iter().copied().eq(w.chars()) {
                    word_tail = true;
                    break;
                }
            }
            if katakana_tail || word_tail {
                out.push('わ');
                continue;
            }
        }
        out.push(c);
    }
    out
}

/// Hiragana -> Katakana shift (`+0x60`), as upstream does before mora segmentation.
fn hiragana_to_katakana(word: &str) -> String {
    word.chars()
        .map(|c| {
            if ('ぁ'..='ゖ').contains(&c) {
                char::from_u32(c as u32 + 96).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

fn mora_eq(mora: &[&str], pattern: &[&str]) -> bool {
    mora == pattern
}

/// Port of `_kana_moras`: word -> mora sequence (arity 1 or 2).
fn kana_moras(word: &str) -> Result<Vec<Mora>, String> {
    let word = word
        .replace("こんにちは", "こんにちわ")
        .replace("こんばんは", "こんばんわ");
    let word = fix_particles(&word);
    let word = hiragana_to_katakana(&word);
    let chars: Vec<char> = word.chars().collect();
    let map = kana_map();

    let mut moras: Vec<Mora> = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    while i < chars.len() {
        let mut token_len = if chars.len() - i >= 2 { 2 } else { 1 };
        let mut token: String = chars[i..i + token_len].iter().collect();
        if token_len != 2 || !map.contains_key(&token) {
            token_len = 1;
            token = chars[i].to_string();
        }
        i += token_len;

        let phones: Mora = if token == "ー" {
            let last = moras.last().ok_or_else(|| LONG_VOWEL_ERR.to_string())?;
            if last.last().copied() == Some("cl") {
                return Err(LONG_VOWEL_ERR.to_string());
            }
            vec![last[last.len() - 1]]
        } else if let Some(entry) = map.get(&token) {
            let extend = match moras.last() {
                Some(last) => {
                    let tail = last[last.len() - 1];
                    (tail == "o" && token == "ウ") || (tail == "e" && token == "イ")
                }
                None => false,
            };
            if extend {
                let last = moras.last().ok_or_else(|| LONG_VOWEL_ERR.to_string())?;
                vec![last[last.len() - 1]]
            } else {
                entry.clone()
            }
        } else {
            return Err(format!(
                "「{token}」の読みをかなで指定してください。漢字には日本語の読み変換が必要です。"
            ));
        };
        moras.push(phones);
    }
    Ok(moras)
}

fn is_kana_delim(c: char) -> bool {
    matches!(
        c,
        '、' | ','
            | '。'
            | '.'
            | '!'
            | '?'
            | ';'
            | ':'
            | '…'
            | '・'
            | '\r'
            | '\n'
    )
}

/// Splits on the upstream accent/breath punctuation class, returning the non-delimiter
/// segments plus the delimiter run that followed each of them.
fn split_kana_parts(text: &str) -> (Vec<String>, Vec<String>) {
    let mut segments = vec![String::new()];
    let mut delims: Vec<String> = Vec::new();
    let mut in_delim = false;
    for c in text.chars() {
        if is_kana_delim(c) {
            if !in_delim {
                delims.push(String::new());
                in_delim = true;
            }
            if let Some(d) = delims.last_mut() {
                d.push(c);
            }
        } else {
            if in_delim {
                segments.push(String::new());
                in_delim = false;
            }
            if let Some(s) = segments.last_mut() {
                s.push(c);
            }
        }
    }
    (segments, delims)
}

fn strip_brackets(text: &str) -> String {
    text.chars()
        .map(|c| {
            if matches!(
                c,
                '「' | '」'
                    | '『'
                    | '』'
                    | '【'
                    | '】'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '〈'
                    | '〉'
                    | '《'
                    | '》'
                    | '"'
                    | '“'
                    | '”'
                    | '‘'
                    | '’'
                    | '\''
            ) {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// One accent group: several phrases (blank-separated words) plus its phrase-final question.
#[derive(Debug, Clone)]
struct AccentGroup {
    units: Vec<Vec<Mora>>,
    question: bool,
}

/// Port of `_kana_phrases`: blank space marks an accent boundary, punctuation a breath.
fn kana_phrases(text: &str) -> Result<Vec<AccentGroup>, String> {
    let (segments, delims) = split_kana_parts(&nfkc(text));
    let mut groups: Vec<AccentGroup> = Vec::new();
    for (i, segment) in segments.iter().enumerate() {
        let cleaned = strip_brackets(segment);
        let mut phrases: Vec<Vec<Mora>> = Vec::new();
        for word in cleaned.split_whitespace() {
            let moras = kana_moras(word)?;
            // Avoid very long unaccented sequences; prefer a position where the next syllable
            // begins with a consonant rather than a coda.
            let mut start = 0usize;
            while moras.len() - start > 10 {
                let mut best: Option<(usize, (bool, bool, bool, usize))> = None;
                for n in (start + 4)..=(start + 8) {
                    let key = (
                        moras[n].len() == 1,
                        mora_eq(&moras[n - 1], &["cl"]),
                        !(mora_eq(&moras[n - 1], &["o"])
                            || mora_eq(&moras[n - 1], &["w", "a"])
                            || mora_eq(&moras[n - 1], &["n", "o"])
                            || mora_eq(&moras[n - 1], &["g", "a"])),
                        n.abs_diff(start + 6),
                    );
                    let better = match best {
                        None => true,
                        Some((_, ref cur)) => key < *cur,
                    };
                    if better {
                        best = Some((n, key));
                    }
                }
                let end = best.map(|(n, _)| n).unwrap_or(start + 6);
                phrases.push(moras[start..end].to_vec());
                start = end;
            }
            phrases.push(moras[start..].to_vec());
        }
        if !phrases.is_empty() {
            let question = delims.get(i).is_some_and(|d| d.contains('?'));
            groups.push(AccentGroup { units: phrases, question });
        }
    }
    if groups.is_empty() {
        return Err("読み上げるかな文字がありません。".to_string());
    }
    Ok(groups)
}

/// Port of `_kana_accent`.
fn kana_accent(moras: &[Mora]) -> Result<usize, String> {
    let n = moras.len();
    if n == 0 {
        return Ok(0);
    }
    if n >= 4
        && mora_eq(&moras[0], &["m", "i"])
        && mora_eq(&moras[1], &["n", "i"])
        && mora_eq(&moras[2], &["d", "o"])
        && mora_eq(&moras[3], &["r", "a"])
    {
        return Ok(2);
    }
    if n >= 4
        && mora_eq(&moras[0], &["a"])
        && mora_eq(&moras[1], &["r", "i"])
        && mora_eq(&moras[2], &["g", "a"])
        && mora_eq(&moras[3], &["t", "o"])
    {
        return Ok(2);
    }
    if n >= 2 && mora_eq(&moras[0], &["k", "o"]) && mora_eq(&moras[1], &["N"]) {
        return Ok(n);
    }
    for extra in 0..2usize {
        if n <= extra {
            continue;
        }
        let k = n - extra;
        if k >= 2
            && mora_eq(&moras[k - 1], &["s", "u"])
            && (mora_eq(&moras[k - 2], &["d", "e"]) || mora_eq(&moras[k - 2], &["m", "a"]))
        {
            return Ok(k - 1);
        }
    }
    let mut accent = if n <= 4 { n } else { n - 2 };
    while accent > 1 && moras[accent - 1].len() == 1 {
        accent -= 1;
    }
    Ok(accent)
}

const WEAK_ONSETS: [&str; 13] = [
    "k", "ky", "s", "sh", "t", "ty", "ts", "ch", "h", "hy", "f", "p", "py",
];

/// Port of `_kana_phones`: devoiced/polite vowels are emitted upper-case.
fn kana_phones(moras: &[Mora], accent: usize, following: &str) -> Vec<Vec<String>> {
    let mut out = Vec::with_capacity(moras.len());
    let mut previous_weak = false;
    for (i, mora) in moras.iter().enumerate() {
        let nxt: &str = if i + 1 < moras.len() {
            moras[i + 1][0]
        } else {
            following
        };
        let prev = if i > 0 {
            Some(moras[i - 1].as_slice())
        } else {
            None
        };
        let polite = i > 0
            && match prev {
                Some(p) => mora_eq(p, &["d", "e"]) || mora_eq(p, &["m", "a"]),
                None => false,
            }
            && mora_eq(mora, &["s", "u"])
            && matches!(nxt, "pau" | "sil" | "k" | "t" | "n" | "y" | "g");
        let soft = mora.len() == 2
            && WEAK_ONSETS.contains(&mora[0])
            && matches!(mora[1], "i" | "u")
            && WEAK_ONSETS.contains(&nxt)
            && !previous_weak
            && i + 1 != accent
            && !(matches!(mora[0], "s" | "sh") && matches!(nxt, "s" | "sh"));
        previous_weak = soft || polite;
        let mut phones: Vec<String> = mora.iter().map(|p| (*p).to_string()).collect();
        if previous_weak {
            if let Some(last) = phones.last_mut() {
                *last = last.to_ascii_uppercase();
            }
        }
        out.push(phones);
    }
    out
}

#[derive(Debug, Clone)]
struct Phrase {
    group: usize,
    moras: Vec<Mora>,
    accent: usize,
    question: u8,
    offset: usize,
}

struct LabelsCtx<'a> {
    phrases: &'a [Phrase],
    groups: &'a [AccentGroup],
    lengths: &'a [usize],
    num_phrases: usize,
    num_groups: usize,
    global: &'a str,
}

impl LabelsCtx<'_> {
    fn side(&self, p: i64, b: Option<usize>, left: bool) -> String {
        if p < 0 || p as usize >= self.phrases.len() {
            return if left {
                "xx_xx!xx_xx-xx".to_string()
            } else {
                "xx_xx%xx_xx_xx".to_string()
            };
        }
        let phrase = &self.phrases[p as usize];
        let connected = match b {
            None => "xx".to_string(),
            Some(group) => {
                if phrase.group == group {
                    "1".to_string()
                } else {
                    "0".to_string()
                }
            }
        };
        let (mark, sep) = if left { ("!", "-") } else { ("%", "_") };
        format!(
            "{}_{}{}{}_0{}{}",
            phrase.moras.len(),
            phrase.accent,
            mark,
            phrase.question,
            sep,
            connected
        )
    }

    fn breath(&self, b: i64) -> String {
        if b < 0 || b as usize >= self.num_groups {
            return "xx_xx".to_string();
        }
        let g = b as usize;
        format!("{}_{}", self.groups[g].units.len(), self.lengths[g])
    }

    #[allow(clippy::too_many_arguments)]
    fn context(
        &self,
        prev: i64,
        nxt: i64,
        before: i64,
        after: i64,
        b: Option<usize>,
        fc: Option<&str>,
        ic: Option<&str>,
    ) -> String {
        let lp = if prev >= 0 { "02" } else { "xx" };
        let rp = if nxt >= 0 && (nxt as usize) < self.num_phrases {
            "02"
        } else {
            "xx"
        };
        let cp = if b.is_some() { "02" } else { "xx" };
        let (fc_s, ic_s) = if b.is_none() {
            (
                "xx_xx#xx_xx@xx_xx|xx_xx".to_string(),
                "xx-xx@xx+xx&xx-xx|xx+xx".to_string(),
            )
        } else {
            (fc.unwrap_or_default().to_string(), ic.unwrap_or_default().to_string())
        };
        format!(
            "/B:{lp}-xx_xx/C:{cp}_xx+xx/D:{rp}+xx_xx/E:{}/F:{fc_s}/G:{}/H:{}/I:{ic_s}/J:{}{}",
            self.side(prev, b, true),
            self.side(nxt, b, false),
            self.breath(before),
            self.breath(after),
            self.global
        )
    }
}

/// Generates HTS Japanese full-context labels from phonetic kana, without a lexicon.
///
/// Separate accent groups with spaces and breaths with Japanese punctuation. Pitch accent,
/// devoicing and orthographic long vowels are approximations, exactly as upstream.
pub fn kana_labels(text: &str) -> Result<Vec<String>, String> {
    let groups = kana_phrases(text)?;
    let num_groups = groups.len();
    let mut starts: Vec<(usize, usize)> = Vec::with_capacity(num_groups);
    let mut lengths: Vec<usize> = Vec::with_capacity(num_groups);
    let mut phrases: Vec<Phrase> = Vec::new();
    let mut total = 0usize;
    for (b, group) in groups.iter().enumerate() {
        starts.push((phrases.len(), total));
        let len_b: usize = group.units.iter().map(Vec::len).sum();
        lengths.push(len_b);
        total += len_b;
        let mut offset = 0usize;
        for (j, moras) in group.units.iter().enumerate() {
            let question = j + 1 == group.units.len() && group.question;
            phrases.push(Phrase {
                group: b,
                moras: moras.clone(),
                accent: kana_accent(moras)?,
                question: u8::from(question),
                offset,
            });
            offset += moras.len();
        }
    }
    let num_phrases = phrases.len();
    let num_moras = total;
    let global = format!("/K:{num_groups}+{num_phrases}-{num_moras}");
    let ctx = LabelsCtx {
        phrases: &phrases,
        groups: &groups,
        lengths: &lengths,
        num_phrases,
        num_groups,
        global: &global,
    };

    let mut events: Vec<(String, String)> = Vec::new();
    for (p, phrase) in phrases.iter().enumerate() {
        let (first, base) = starts[phrase.group];
        let j = p - first;
        let count = groups[phrase.group].units.len();
        if j == 0 {
            let phone = if phrase.group > 0 { "pau" } else { "sil" };
            events.push((
                phone.to_string(),
                format!(
                    "/A:xx+xx+xx{}",
                    ctx.context(
                        p as i64 - 1,
                        p as i64,
                        phrase.group as i64 - 1,
                        phrase.group as i64,
                        None,
                        None,
                        None
                    )
                ),
            ));
        }
        let size = phrase.moras.len();
        let fc = format!(
            "{}_{}#{}_0@{}_{}|{}_{}",
            size,
            phrase.accent,
            phrase.question,
            j + 1,
            count - j,
            phrase.offset + 1,
            lengths[phrase.group] - phrase.offset
        );
        let ic = format!(
            "{}-{}@{}+{}&{}-{}|{}+{}",
            count,
            lengths[phrase.group],
            phrase.group + 1,
            num_groups - phrase.group,
            first + 1,
            num_phrases - first,
            base + 1,
            num_moras - base
        );
        let suffix_ctx = ctx.context(
            p as i64 - 1,
            p as i64 + 1,
            phrase.group as i64 - 1,
            phrase.group as i64 + 1,
            Some(phrase.group),
            Some(&fc),
            Some(&ic),
        );
        let following: &str = if j + 1 < count {
            phrases[p + 1].moras[0][0]
        } else {
            "pau"
        };
        for (k, phones) in kana_phones(&phrase.moras, phrase.accent, following)
            .iter()
            .enumerate()
        {
            let suffix = format!(
                "/A:{}+{}+{}{}",
                (k as i64) + 1 - (phrase.accent as i64),
                k + 1,
                size - k,
                suffix_ctx
            );
            for phone in phones {
                events.push((phone.clone(), suffix.clone()));
            }
        }
    }
    events.push((
        "sil".to_string(),
        format!(
            "/A:xx+xx+xx{}",
            ctx.context(
                num_phrases as i64 - 1,
                num_phrases as i64,
                num_groups as i64 - 1,
                num_groups as i64,
                None,
                None,
                None
            )
        ),
    ));

    let mut seq: Vec<&str> = vec!["xx", "xx"];
    seq.extend(events.iter().map(|(phone, _)| phone.as_str()));
    seq.push("xx");
    seq.push("xx");

    let mut labels = Vec::with_capacity(events.len());
    for (i, (phone, suffix)) in events.iter().enumerate() {
        labels.push(format!(
            "{}^{}-{}+{}={}{}",
            seq[i],
            seq[i + 1],
            phone,
            seq[i + 3],
            seq[i + 4],
            suffix
        ));
    }
    Ok(labels)
}

/// Splits text into synthesis chunks on sentence boundaries, wrapping long clauses.
pub fn split_ja_chunks(text: &str) -> Result<Vec<String>, String> {
    if text.trim().is_empty() || text.contains('\0') {
        return Err("空でない日本語の文字列を指定してください。".to_string());
    }
    let normalized = nfkc(text);
    let chars: Vec<char> = normalized.chars().collect();

    let mut sentences: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '\r' || c == '\n' {
            sentences.push(std::mem::take(&mut current));
            while i < chars.len() && (chars[i] == '\r' || chars[i] == '\n') {
                i += 1;
            }
            continue;
        }
        current.push(c);
        i += 1;
        if matches!(c, '。' | '!' | '?') {
            sentences.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        sentences.push(current);
    }

    let mut out: Vec<String> = Vec::new();
    for sentence in sentences {
        let mut rest: Vec<char> = sentence.chars().collect();
        while rest.len() > 112 {
            let mut split: i64 = -1;
            for c in ['、', ',', ' '] {
                if let Some(pos) = rfind_char(&rest, c, 32, 112) {
                    if (pos as i64) > split {
                        split = pos as i64;
                    }
                }
            }
            let mut cut = if split >= 0 { split as usize + 1 } else { 112 };
            if cut == 112 {
                while cut > 100 && is_small_kana(rest[cut]) {
                    cut -= 1;
                }
            }
            let piece: String = rest[..cut].iter().collect();
            let trimmed = piece.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            rest = rest[cut..].to_vec();
        }
        let tail: String = rest.into_iter().collect();
        let trimmed = tail.trim();
        if !trimmed.is_empty() && !is_punct_only(trimmed) {
            out.push(trimmed.to_string());
        }
    }
    if out.is_empty() {
        return Err("読み上げる日本語がありません。".to_string());
    }
    Ok(out)
}

fn rfind_char(chars: &[char], needle: char, start: usize, end: usize) -> Option<usize> {
    if start >= end || start >= chars.len() {
        return None;
    }
    let stop = end.min(chars.len());
    (start..stop).rev().find(|&j| chars[j] == needle)
}

fn is_small_kana(c: char) -> bool {
    matches!(
        c,
        'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ' | 'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ'
            | 'ャ' | 'ュ' | 'ョ' | 'ー' | 'っ' | 'ッ'
    )
}

fn is_punct_only(text: &str) -> bool {
    text.chars().all(|c| {
        matches!(
            c,
            '、' | '。' | '!' | '?' | ',' | '.' | '…' | '・' | ' ' | '\t' | '\r' | '\n'
        )
    })
}

/// NFKC subset: full-width ASCII (U+FF01..=U+FF5E), ideographic space, and half-width katakana.
fn nfkc(text: &str) -> String {
    const HALFWIDTH: [char; 63] = [
        '。', '「', '」', '、', '・', 'ヲ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ャ', 'ュ', 'ョ', 'ッ',
        'ー', 'ア', 'イ', 'ウ', 'エ', 'オ', 'カ', 'キ', 'ク', 'ケ', 'コ', 'サ', 'シ', 'ス', 'セ',
        'ソ', 'タ', 'チ', 'ツ', 'テ', 'ト', 'ナ', 'ニ', 'ヌ', 'ネ', 'ノ', 'ハ', 'ヒ', 'フ', 'ヘ',
        'ホ', 'マ', 'ミ', 'ム', 'メ', 'モ', 'ヤ', 'ユ', 'ヨ', 'ラ', 'リ', 'ル', 'レ', 'ロ', 'ワ',
        'ン', '゛', '゜',
    ];
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let mapped = match c {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            '\u{3000}' => ' ',
            '\u{FF61}'..='\u{FF9F}' => {
                let idx = (c as u32 - 0xFF61) as usize;
                HALFWIDTH.get(idx).copied().unwrap_or(c)
            }
            _ => c,
        };
        // Compose half-width dakuten/handakuten onto the preceding kana when possible.
        if matches!(mapped, '゛' | '゜') {
            let base = out.chars().next_back();
            if let Some(voiced) = base.and_then(|b| compose_dakuten(b, mapped == '゜')) {
                out.pop();
                out.push(voiced);
                continue;
            }
        }
        out.push(mapped);
    }
    out
}

fn compose_dakuten(base: char, handakuten: bool) -> Option<char> {
    const DAKUTEN: [(char, char); 21] = [
        ('か', 'が'),
        ('き', 'ぎ'),
        ('く', 'ぐ'),
        ('け', 'げ'),
        ('こ', 'ご'),
        ('さ', 'ざ'),
        ('し', 'じ'),
        ('す', 'ず'),
        ('せ', 'ぜ'),
        ('そ', 'ぞ'),
        ('た', 'だ'),
        ('ち', 'ぢ'),
        ('つ', 'づ'),
        ('て', 'で'),
        ('と', 'ど'),
        ('は', 'ば'),
        ('ひ', 'び'),
        ('ふ', 'ぶ'),
        ('へ', 'べ'),
        ('ほ', 'ぼ'),
        ('う', 'ゔ'),
    ];
    const HANDAKUTEN: [(char, char); 5] = [
        ('は', 'ぱ'),
        ('ひ', 'ぴ'),
        ('ふ', 'ぷ'),
        ('へ', 'ぺ'),
        ('ほ', 'ぽ'),
    ];
    // Work in katakana space, mirroring the hiragana table by the +0x60 shift.
    let kata = if ('ぁ'..='ゖ').contains(&base) {
        char::from_u32(base as u32 + 96).unwrap_or(base)
    } else {
        base
    };
    let table: &[(char, char)] = if handakuten { &HANDAKUTEN } else { &DAKUTEN };
    let hira_base = if ('ァ'..='ヺ').contains(&kata) {
        char::from_u32(kata as u32 - 96).unwrap_or(kata)
    } else {
        kata
    };
    let voiced = table
        .iter()
        .find(|(b, _)| *b == hira_base)
        .map(|(_, v)| *v)?;
    if ('ァ'..='ヺ').contains(&base) {
        char::from_u32(voiced as u32 + 96)
    } else {
        Some(voiced)
    }
}

// ---------------------------------------------------------------------------------------------
// Wildcard context predicates
// ---------------------------------------------------------------------------------------------

/// One `wsp_ja.patterns` entry: optional leading `*`, optional trailing `*`, `?` = any char.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WildcardPattern {
    prefix_free: bool,
    suffix_free: bool,
    body: Vec<char>,
}

impl WildcardPattern {
    pub fn new(pattern: &str) -> Self {
        Self {
            prefix_free: pattern.starts_with('*'),
            suffix_free: pattern.ends_with('*'),
            body: pattern.trim_matches('*').chars().collect(),
        }
    }

    /// Number of characters in the pattern body, excluding the outer wildcards.
    pub fn body_len(&self) -> usize {
        self.body.len()
    }

    pub fn matches(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        self.matches_chars(&chars)
    }

    fn matches_chars(&self, text: &[char]) -> bool {
        let m = self.body.len();
        let last_start = if self.prefix_free { text.len() } else { 0 };
        for start in 0..=last_start {
            if start + m > text.len() {
                continue;
            }
            let hit = self
                .body
                .iter()
                .enumerate()
                .all(|(k, &b)| b == '?' || b == text[start + k]);
            if hit && (self.suffix_free || start + m == text.len()) {
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------------------------
// PDF banks and the speech engine
// ---------------------------------------------------------------------------------------------

/// A `(rows, cols)` `F32` parameter bank stored row-major.
#[derive(Debug, Clone)]
struct PdfBank {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl PdfBank {
    fn row(&self, index: usize) -> Result<&[f32], String> {
        if index >= self.rows {
            return Err(format!(
                "PDF row {index} out of range (bank has {} rows)",
                self.rows
            ));
        }
        Ok(&self.data[index * self.cols..(index + 1) * self.cols])
    }
}

/// The six PDF banks produced for one phrase by `_ja_eval`.
#[derive(Debug, Clone)]
pub struct SpeechPdfs {
    pub phones: Vec<String>,
    /// `(n, 10)` duration statistics.
    pub dur: Vec<f32>,
    /// `(n, 5, 210)` mel-cepstrum statistics.
    pub mcp: Vec<f32>,
    /// `(n, 5, 7)` log-F0 statistics.
    pub lf0: Vec<f32>,
    /// `(n, 5, 62)` excitation filter statistics.
    pub lpf: Vec<f32>,
    /// `(n, 70)` mel-cepstrum global variance.
    pub gv_mcp: Vec<f32>,
    /// `(n, 2)` log-F0 global variance.
    pub gv_lf0: Vec<f32>,
}

impl SpeechPdfs {
    /// Phrase-level global variance of the mel-cepstrum (upstream uses `gv[0]`).
    pub fn phrase_gv_mcp(&self) -> &[f32] {
        &self.gv_mcp[..GV_MCP_DIM.min(self.gv_mcp.len())]
    }

    /// Phrase-level global variance of the log-F0 (upstream uses `gv[0]`).
    pub fn phrase_gv_lf0(&self) -> &[f32] {
        &self.gv_lf0[..GV_LF0_DIM.min(self.gv_lf0.len())]
    }
}

/// `MinidoraForJapaneseSpeech` speech head: phone projection + sparse threshold network.
#[derive(Debug, Clone)]
pub struct MinidoraSpeechEngine {
    pub config: WspJaConfig,
    answers: Vec<Vec<bool>>,
    position: Vec<usize>,
    atoms: Vec<WildcardPattern>,
    context_rows: Vec<Vec<u32>>,
    atom_rows: Vec<Vec<u32>>,
    gate_ptr: Vec<usize>,
    gate_col: Vec<usize>,
    gate_sign: Vec<f32>,
    gate_target: Vec<f32>,
    gate_rows: usize,
    pdf_dur: PdfBank,
    pdf_mcp: PdfBank,
    pdf_lf0: PdfBank,
    pdf_lpf: PdfBank,
    pdf_gv_mcp: PdfBank,
    pdf_gv_lf0: PdfBank,
}

fn load_bank(
    st: &SafeTensors,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<PdfBank, String> {
    let data = st.require_f32(name, &[rows, cols])?.to_vec();
    Ok(PdfBank { rows, cols, data })
}

impl MinidoraSpeechEngine {
    /// Rebuilds the speech head from a loaded `PNRLM4` backbone plus the WSP-JA tensors.
    pub fn from_safetensors(
        model: &Pnrlm4Model,
        st: &SafeTensors,
        config: WspJaConfig,
    ) -> Result<Self, String> {
        config.validate()?;
        let ns = if st.has_prefix("tts.") { "tts." } else { "" };
        let name = |base: &str| format!("{ns}{base}");
        let shape_of = |base: &str| -> Result<Vec<usize>, String> {
            st.tensors
                .get(&name(base))
                .map(|t| t.shape.clone())
                .ok_or_else(|| format!("missing tensor '{}'", name(base)))
        };

        let num_phones = config.phones.len();
        let pos_shape = shape_of("phone_position")?;
        if pos_shape.len() != 1 {
            return Err("tts.phone_position must be one-dimensional".into());
        }
        let num_questions = pos_shape[0];
        let position_raw = st.require_i32(&name("phone_position"), &[num_questions])?;
        let mut position = Vec::with_capacity(num_questions);
        for (k, &slot) in position_raw.iter().enumerate() {
            if !(0..5).contains(&slot) {
                return Err(format!(
                    "tts.phone_position[{k}] = {slot} is outside the 5-slot context window"
                ));
            }
            position.push(slot as usize);
        }

        // One independent RGB code per phoneme, right-padded with spaces to 3 bytes.
        let mut pixels: Vec<[u8; 3]> = Vec::with_capacity(num_phones);
        for (i, phone) in config.phones.iter().enumerate() {
            let bytes = phone.as_bytes();
            if !phone.is_ascii() || bytes.len() > 3 {
                return Err(format!(
                    "phone {i} {phone:?} must be 1..=3 ASCII bytes to fit an RGB code"
                ));
            }
            let mut px = [b' '; 3];
            px[..bytes.len()].copy_from_slice(bytes);
            pixels.push(px);
        }

        // Speech-only rank-53 update: `delta_b (253 x 53) @ delta_a (53 x 256)`.
        let delta_a = st
            .require_f32(&name("delta_a"), &[num_phones, E])?
            .to_vec();
        let delta_b = st
            .require_f32(&name("delta_b"), &[num_questions, num_phones])?
            .to_vec();
        let mut adjusted = vec![0.0f32; num_questions * E];
        for q in 0..num_questions {
            let weights = &delta_b[q * num_phones..(q + 1) * num_phones];
            for d in 0..E {
                let mut acc = 0.0f32;
                for (p, &w) in weights.iter().enumerate() {
                    acc += w * delta_a[p * E + d];
                }
                adjusted[q * E + d] = acc;
            }
        }
        if model.wr.len() < num_questions * E || model.br.len() < num_questions {
            return Err(format!(
                "backbone readout has {} rows but the speech head needs {num_questions}",
                model.wr.len() / E
            ));
        }
        for (i, value) in adjusted.iter_mut().enumerate() {
            *value += model.wr[i];
        }

        // `_phone_scores`: one unscaled step per phone from a fresh recurrent state.
        let mut answers: Vec<Vec<bool>> = Vec::with_capacity(num_phones);
        let mut max_deviation = 0.0f32;
        for (i, px) in pixels.iter().enumerate() {
            let mut state = AgentState::new();
            let hidden = model.step_pixel_unscaled(*px, &mut state, 0.0, 1, 0);
            let x = model.apply_final_norm(&hidden);
            let mut row = Vec::with_capacity(num_questions);
            for q in 0..num_questions {
                let w = &adjusted[q * E..(q + 1) * E];
                let mut acc = 0.0f32;
                for (xd, wd) in x.iter().zip(w.iter()) {
                    acc += xd * wd;
                }
                let score = acc + model.br[q];
                if !score.is_finite() {
                    return Err(format!(
                        "speech calibration mismatch: non-finite score for phone {i}"
                    ));
                }
                max_deviation = max_deviation.max((score.abs() - 1.0).abs());
                row.push(score > 0.0);
            }
            answers.push(row);
        }
        if max_deviation > 0.45 {
            return Err(
                "Speech calibration mismatch. Use the unmodified FP32 checkpoint or recompile \
                 the speech weights."
                    .to_string(),
            );
        }

        let atoms: Vec<WildcardPattern> = config
            .patterns
            .iter()
            .map(|p| WildcardPattern::new(p))
            .collect();

        let pair_shape = shape_of("context_pairs")?;
        if pair_shape.len() != 2 || pair_shape[1] != 2 {
            return Err("tts.context_pairs must have shape (pairs, 2)".into());
        }
        let pairs = st.require_i32(&name("context_pairs"), &pair_shape)?;
        let mut context_rows: Vec<Vec<u32>> = vec![Vec::new(); config.num_context];
        for pair in pairs.chunks_exact(2) {
            let (row, col) = (pair[0], pair[1]);
            if row < 0 || row as usize >= config.num_context {
                return Err(format!(
                    "tts.context_pairs row {row} outside 0..{}",
                    config.num_context
                ));
            }
            if col < 0 || col as usize >= atoms.len() {
                return Err(format!(
                    "tts.context_pairs column {col} outside 0..{}",
                    atoms.len()
                ));
            }
            context_rows[row as usize].push(col as u32);
        }
        for rows in context_rows.iter_mut() {
            rows.sort_unstable();
            rows.dedup();
        }
        let mut atom_rows: Vec<Vec<u32>> = vec![Vec::new(); atoms.len()];
        for (row, rows) in context_rows.iter().enumerate() {
            for &atom in rows {
                atom_rows[atom as usize].push(row as u32);
            }
        }

        let target_shape = shape_of("gate_target")?;
        if target_shape.len() != 1 {
            return Err("tts.gate_target must be one-dimensional".into());
        }
        let gate_rows = target_shape[0];
        let target_raw = st.require_i16(&name("gate_target"), &[gate_rows])?;
        let ptr_raw = st.require_i32(&name("gate_ptr"), &[gate_rows + 1])?;
        let col_shape = shape_of("gate_col")?;
        if col_shape.len() != 1 {
            return Err("tts.gate_col must be one-dimensional".into());
        }
        let nnz = col_shape[0];
        let col_raw = st.require_i32(&name("gate_col"), &[nnz])?;
        let sign_raw = st.require_i8(&name("gate_sign"), &[nnz])?;
        let total_questions = num_questions + config.num_context;
        let mut gate_ptr = Vec::with_capacity(ptr_raw.len());
        let mut previous = 0usize;
        for (k, &ptr) in ptr_raw.iter().enumerate() {
            if ptr < 0 {
                return Err(format!("tts.gate_ptr[{k}] is negative"));
            }
            let ptr = ptr as usize;
            if k > 0 && ptr < previous {
                return Err("tts.gate_ptr must be non-decreasing".into());
            }
            previous = ptr;
            gate_ptr.push(ptr);
        }
        if gate_ptr.first().copied() != Some(0) || gate_ptr.last().copied() != Some(nnz) {
            return Err(format!(
                "tts.gate_ptr must span 0..{nnz}, got {:?}..{:?}",
                gate_ptr.first(),
                gate_ptr.last()
            ));
        }
        let mut gate_col = Vec::with_capacity(nnz);
        for (k, &col) in col_raw.iter().enumerate() {
            if col < 0 || col as usize >= total_questions {
                return Err(format!(
                    "tts.gate_col[{k}] = {col} outside 0..{total_questions}"
                ));
            }
            gate_col.push(col as usize);
        }
        let gate_sign: Vec<f32> = sign_raw.iter().map(|&s| s as f32).collect();
        let gate_target: Vec<f32> = target_raw.iter().map(|&t| t as f32).collect();

        let offsets = &config.offsets;
        if offsets[GATE_GROUPS] != gate_rows {
            return Err(format!(
                "wsp_ja.offsets ends at {} but tts.gate_target has {gate_rows} rows",
                offsets[GATE_GROUPS]
            ));
        }
        let dur_rows = offsets[1] - offsets[0];
        let mcp_rows = offsets[6] - offsets[1];
        let lf0_rows = offsets[11] - offsets[6];
        let lpf_rows = offsets[16] - offsets[11];
        let gvm_rows = offsets[17] - offsets[16];
        let gvf_rows = offsets[18] - offsets[17];

        Ok(Self {
            answers,
            position,
            atoms,
            context_rows,
            atom_rows,
            gate_ptr,
            gate_col,
            gate_sign,
            gate_target,
            gate_rows,
            pdf_dur: load_bank(st, &name("pdf_dur"), dur_rows, DUR_DIM)?,
            pdf_mcp: load_bank(st, &name("pdf_mcp"), mcp_rows, MCP_DIM)?,
            pdf_lf0: load_bank(st, &name("pdf_lf0"), lf0_rows, LF0_DIM)?,
            pdf_lpf: load_bank(st, &name("pdf_lpf"), lpf_rows, LPF_DIM)?,
            pdf_gv_mcp: load_bank(st, &name("pdf_gv_mcp"), gvm_rows, GV_MCP_DIM)?,
            pdf_gv_lf0: load_bank(st, &name("pdf_gv_lf0"), gvf_rows, GV_LF0_DIM)?,
            config,
        })
    }

    /// Number of labels the sparse threshold network expects (`253`).
    pub fn label_count(&self) -> usize {
        self.position.len()
    }

    /// Number of compiled context questions (`441`).
    pub fn context_count(&self) -> usize {
        self.context_rows.len()
    }

    /// Runs `_ja_eval`: context matching, gate evaluation and per-state PDF row selection.
    ///
    /// Any label count is accepted: upstream's `answers[ids[:, position], arange(len(position))]`
    /// broadcasts over the label axis, so the gate network is agnostic to phrase length.
    pub fn eval(&self, labels: &[String]) -> Result<SpeechPdfs, String> {
        let n = labels.len();
        if n == 0 {
            return Err("読みを取得できません。かなで指定してください。".to_string());
        }
        let lookup: HashMap<&str, usize> = self
            .config
            .phones
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_str(), i))
            .collect();

        let mut ids: Vec<[usize; 5]> = Vec::with_capacity(n);
        let mut phones: Vec<String> = Vec::with_capacity(n);
        let mut tails: Vec<String> = Vec::with_capacity(n);
        for (i, label) in labels.iter().enumerate() {
            let (prefix, tail) = label
                .split_once("/A:")
                .ok_or_else(|| format!("label {i} lacks an /A: suffix"))?;
            let mut row = [0usize; 5];
            let mut count = 0usize;
            for token in prefix.split(&['^', '-', '+', '='][..]) {
                if count >= 5 {
                    return Err(format!("label {i} has more than 5 context fields"));
                }
                row[count] = lookup.get(token).copied().ok_or_else(|| {
                    format!("未対応の音素 {token}。かなで読みを指定してください。")
                })?;
                count += 1;
            }
            if count < 5 {
                return Err(format!("label {i} has fewer than 5 context fields"));
            }
            phones.push(
                prefix
                    .split(&['^', '-', '+', '='][..])
                    .nth(2)
                    .unwrap_or_default()
                    .to_string(),
            );
            ids.push(row);
            tails.push(format!("/A:{tail}"));
        }

        // Phone predicates flow through Minidora's programmed RGB head; context predicates see
        // only the non-phonetic label suffix.
        let num_q = self.position.len();
        let num_ctx = self.context_rows.len();
        let total_q = num_q + num_ctx;
        let mut questions = vec![0.0f32; n * total_q];
        for (i, row) in ids.iter().enumerate() {
            let base = i * total_q;
            for j in 0..num_q {
                let slot = self.position[j];
                let phone_id = row[slot];
                if self.answers[phone_id].get(j).copied().unwrap_or(false) {
                    questions[base + j] = 1.0;
                }
            }
        }
        for (i, tail) in tails.iter().enumerate() {
            let base = i * total_q + num_q;
            for (atom_index, atom) in self.atoms.iter().enumerate() {
                if atom.matches(tail) {
                    for &row in &self.atom_rows[atom_index] {
                        questions[base + row as usize] = 1.0;
                    }
                }
            }
        }

        let mut leaves = vec![0u8; n * self.gate_rows];
        for i in 0..n {
            let qrow = &questions[i * total_q..(i + 1) * total_q];
            let lrow = &mut leaves[i * self.gate_rows..(i + 1) * self.gate_rows];
            for (g, slot) in lrow.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for idx in self.gate_ptr[g]..self.gate_ptr[g + 1] {
                    acc += self.gate_sign[idx] * qrow[self.gate_col[idx]];
                }
                if acc == self.gate_target[g] {
                    *slot = 1;
                }
            }
        }

        for i in 0..n {
            let row = &leaves[i * self.gate_rows..(i + 1) * self.gate_rows];
            for g in 0..GATE_GROUPS {
                let sum: u32 = row[self.config.offsets[g]..self.config.offsets[g + 1]]
                    .iter()
                    .map(|&v| u32::from(v))
                    .sum();
                if sum != 1 {
                    return Err(
                        "Invalid threshold network. Expected one leaf per state.".to_string()
                    );
                }
            }
        }

        let mut pdfs = SpeechPdfs {
            phones: phones.clone(),
            dur: Vec::with_capacity(n * DUR_DIM),
            mcp: Vec::with_capacity(n * 5 * MCP_DIM),
            lf0: Vec::with_capacity(n * 5 * LF0_DIM),
            lpf: Vec::with_capacity(n * 5 * LPF_DIM),
            gv_mcp: Vec::with_capacity(n * GV_MCP_DIM),
            gv_lf0: Vec::with_capacity(n * GV_LF0_DIM),
        };
        for i in 0..n {
            self.push_bank(&self.pdf_dur, 0, 1, i, &leaves, &mut pdfs.dur)?;
            self.push_bank(&self.pdf_mcp, 1, 5, i, &leaves, &mut pdfs.mcp)?;
            self.push_bank(&self.pdf_lf0, 6, 5, i, &leaves, &mut pdfs.lf0)?;
            self.push_bank(&self.pdf_lpf, 11, 5, i, &leaves, &mut pdfs.lpf)?;
            self.push_bank(&self.pdf_gv_mcp, 16, 1, i, &leaves, &mut pdfs.gv_mcp)?;
            self.push_bank(&self.pdf_gv_lf0, 17, 1, i, &leaves, &mut pdfs.gv_lf0)?;
        }
        Ok(pdfs)
    }

    fn push_bank(
        &self,
        bank: &PdfBank,
        start_group: usize,
        count: usize,
        label: usize,
        leaves: &[u8],
        out: &mut Vec<f32>,
    ) -> Result<(), String> {
        let base = self.config.offsets[start_group];
        for j in 0..count {
            let group = start_group + j;
            let lo = label * self.gate_rows + self.config.offsets[group];
            let hi = label * self.gate_rows + self.config.offsets[group + 1];
            let mut selected = None;
            for (k, &v) in leaves[lo..hi].iter().enumerate() {
                if v != 0 {
                    selected = Some(self.config.offsets[group] + k);
                    break;
                }
            }
            let leaf = selected.ok_or_else(|| {
                "Invalid threshold network. Expected one leaf per state.".to_string()
            })?;
            if leaf < base {
                return Err("Invalid threshold network. Leaf precedes its bank.".to_string());
            }
            out.extend_from_slice(bank.row(leaf - base)?);
        }
        Ok(())
    }

    /// Labels one phrase and resolves its five-state acoustic PDFs.
    pub fn labels_and_pdfs(&self, text: &str) -> Result<SpeechPdfs, String> {
        let labels = kana_labels(text)?;
        if labels.len() > 112 {
            return Err("speech_parameters expects 1 to 112 characters".to_string());
        }
        self.eval(&labels)
    }

    /// One phrase -> 5 ms mel-cepstra, F0 (Hz) and excitation filter taps.
    pub fn speech_parameters(
        &self,
        text: &str,
        speed: f32,
        pitch: f32,
    ) -> Result<Trajectory, String> {
        let pdfs = self.labels_and_pdfs(text)?;
        trajectory(
            &pdfs.dur,
            &pdfs.mcp,
            &pdfs.lf0,
            &pdfs.lpf,
            &pdfs.phones,
            speed,
            pitch,
            pdfs.phrase_gv_mcp(),
            pdfs.phrase_gv_lf0(),
        )
    }

    /// Synthesizes `text` into a mono `f32` waveform plus its sample rate.
    pub fn generate_speech(
        &self,
        text: &str,
        speed: f32,
        pitch: f32,
        seed: u64,
    ) -> Result<(Vec<f32>, u32), String> {
        let chunks = split_ja_chunks(text)?;
        let mut audio: Vec<f32> = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            let labels = kana_labels(chunk)?;
            let pdfs = self.eval(&labels)?;
            let path = trajectory(
                &pdfs.dur,
                &pdfs.mcp,
                &pdfs.lf0,
                &pdfs.lpf,
                &pdfs.phones,
                speed,
                pitch,
                pdfs.phrase_gv_mcp(),
                pdfs.phrase_gv_lf0(),
            )?;
            let chunk_audio = vocode(&path.mcp, &path.f0, &path.lpf, seed.wrapping_add(i as u64))?;
            audio.extend_from_slice(&chunk_audio);
        }
        if audio.is_empty() {
            return Err("読み上げる日本語がありません。".to_string());
        }
        Ok((audio, self.config.sample_rate))
    }

    /// Synthesizes `text` and writes a 16-bit PCM WAV with the attribution chunk.
    pub fn speak_to_wav(
        &self,
        text: &str,
        out_path: &Path,
        speed: f32,
        pitch: f32,
        seed: u64,
    ) -> Result<(usize, u32), String> {
        let (audio, sample_rate) = self.generate_speech(text, speed, pitch, seed)?;
        write_wav(out_path, &audio, sample_rate, &self.config.credit)?;
        Ok((audio.len(), sample_rate))
    }
}

// ---------------------------------------------------------------------------------------------
// Duration allocation, pentadiagonal MLPG and global variance
// ---------------------------------------------------------------------------------------------

fn state_frames(dur: &[f32], phones: &[String], speed: f64) -> Result<Vec<usize>, String> {
    let n = phones.len();
    if dur.len() != n * DUR_DIM {
        return Err("Incompatible duration PDF shape".to_string());
    }
    let mut means = vec![[0.0f64; 5]; n];
    let mut target = vec![0.0f64; n];
    for (p, slot) in means.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for (j, m) in slot.iter_mut().enumerate() {
            *m = (dur[p * DUR_DIM + j] as f64).clamp(1.0, 200.0);
            sum += *m;
        }
        target[p] = (sum / speed).max(5.0);
    }
    let pause_cap = 66.0 / speed.min(1.0);
    for (p, phone) in phones.iter().enumerate() {
        if phone == "pau" || phone == "sil" {
            target[p] = target[p].min(pause_cap);
        }
    }
    if phones[0] == "sil" {
        target[0] = target[0].min(13.0);
    }
    if phones[n - 1] == "sil" {
        target[n - 1] = target[n - 1].min(20.0);
    }

    let mut lengths = vec![0.0f64; n * 5];
    for (p, slot) in means.iter().enumerate() {
        let mut proportions = [0.0f64; 5];
        let mut sum = 0.0f64;
        for (j, m) in slot.iter().enumerate() {
            proportions[j] = *m - 1.0;
            sum += proportions[j];
        }
        if sum == 0.0 {
            proportions = [1.0; 5];
            sum = 5.0;
        }
        for (j, prop) in proportions.iter().enumerate() {
            lengths[p * 5 + j] = 1.0 + (target[p] - 5.0) * (prop / sum);
        }
    }

    let mut counts = Vec::with_capacity(n * 5);
    let mut cumulative = 0.0f64;
    let mut previous = 0i64;
    for &length in &lengths {
        cumulative += length;
        let rounded = cumulative.round_ties_even() as i64;
        counts.push((rounded - previous).max(1) as usize);
        previous = rounded;
    }
    Ok(counts)
}

/// Solves the symmetric positive-definite pentadiagonal system `A x = b` by lower-banded
/// Cholesky (`A = L L^T`, bandwidth 2) in `O(n)` time and memory.
fn banded_cholesky_solve(
    diag: &[f64],
    off1: &[f64],
    off2: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, String> {
    let n = diag.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if off1.len() != n || off2.len() != n || rhs.len() != n {
        return Err("banded Cholesky expects equally sized vectors".to_string());
    }
    let mut l0 = vec![0.0f64; n];
    let mut l1 = vec![0.0f64; n];
    let mut l2 = vec![0.0f64; n];
    for k in 0..n {
        let mut pivot = diag[k];
        if k >= 1 {
            pivot -= l1[k - 1] * l1[k - 1];
        }
        if k >= 2 {
            pivot -= l2[k - 2] * l2[k - 2];
        }
        if !pivot.is_finite() || pivot <= 0.0 {
            return Err("MLPG precision matrix is not positive definite".to_string());
        }
        l0[k] = pivot.sqrt();
        if k + 1 < n {
            let mut value = off1[k];
            if k >= 1 {
                value -= l2[k - 1] * l1[k - 1];
            }
            l1[k] = value / l0[k];
        }
        if k + 2 < n {
            l2[k] = off2[k] / l0[k];
        }
    }

    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = rhs[i];
        if i >= 1 {
            acc -= l1[i - 1] * y[i - 1];
        }
        if i >= 2 {
            acc -= l2[i - 2] * y[i - 2];
        }
        y[i] = acc / l0[i];
    }

    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut acc = y[i];
        if i + 1 < n {
            acc -= l1[i] * x[i + 1];
        }
        if i + 2 < n {
            acc -= l2[i] * x[i + 2];
        }
        x[i] = acc / l0[i];
    }
    Ok(x)
}

/// Port of `_md_mlpg`: banded maximum-likelihood parameter generation.
///
/// `pdfs` is a `(frames, 6 * dim)` row-major bank holding the mean, first and second dynamic
/// means, then the three precisions. Returns `(frames, dim)` generated trajectories.
fn mlpg(
    pdfs: &[f32],
    frames: usize,
    dim: usize,
    active: Option<&[bool]>,
) -> Result<Vec<f64>, String> {
    let width = 6 * dim;
    if frames == 0 {
        return Ok(Vec::new());
    }
    if pdfs.len() != frames * width {
        return Err(format!(
            "MLPG expects {} values, got {}",
            frames * width,
            pdfs.len()
        ));
    }
    let mut out = vec![0.0f64; frames * dim];
    let mut diag = vec![0.0f64; frames];
    let mut off1 = vec![0.0f64; frames];
    let mut off2 = vec![0.0f64; frames];
    let mut rhs = vec![0.0f64; frames];
    let mut dstat = vec![0.0f64; frames];
    let mut ddstat = vec![0.0f64; frames];
    let mut dweight = vec![0.0f64; frames];
    let mut ddweight = vec![0.0f64; frames];

    for d in 0..dim {
        for t in 0..frames {
            let base = t * width + d;
            let mean = f64::from(pdfs[base]);
            dstat[t] = f64::from(pdfs[base + dim]);
            ddstat[t] = f64::from(pdfs[base + 2 * dim]);
            let var = f64::from(pdfs[base + 3 * dim]).max(1e-10);
            dweight[t] = 1.0 / f64::from(pdfs[base + 4 * dim]).max(1e-10);
            ddweight[t] = 1.0 / f64::from(pdfs[base + 5 * dim]).max(1e-10);
            let inv = 1.0 / var;
            diag[t] = inv;
            rhs[t] = mean * inv;
            off1[t] = 0.0;
            off2[t] = 0.0;
        }
        for t in 1..frames.saturating_sub(1) {
            let (mut wd, mut wdd) = (dweight[t], ddweight[t]);
            if let Some(mask) = active {
                if !(mask[t - 1] && mask[t] && mask[t + 1]) {
                    wd = 0.0;
                    wdd = 0.0;
                }
            }
            let side = 0.25 * wd + wdd;
            diag[t - 1] += side;
            diag[t] += 4.0 * wdd;
            diag[t + 1] += side;
            off1[t - 1] -= 2.0 * wdd;
            off1[t] -= 2.0 * wdd;
            off2[t - 1] = wdd - 0.25 * wd;
            let slope = 0.5 * dstat[t] * wd;
            let curvature = ddstat[t] * wdd;
            rhs[t - 1] += curvature - slope;
            rhs[t] -= 2.0 * curvature;
            rhs[t + 1] += curvature + slope;
        }
        let solution = banded_cholesky_solve(&diag, &off1, &off2, &rhs)?;
        for (t, value) in solution.iter().enumerate() {
            out[t * dim + d] = *value;
        }
    }
    Ok(out)
}

/// Port of `_md_gv`: mild global-variance postfilter, excluding silences and pauses.
fn apply_gv(
    values: &mut [f64],
    frames: usize,
    dim: usize,
    mask: &[bool],
    gv: &[f32],
    strength: f64,
) {
    let count = mask.iter().filter(|&&m| m).count();
    if gv.len() < dim || count < 20 || frames == 0 {
        return;
    }
    let mut mean = vec![0.0f64; dim];
    for t in 0..frames {
        if mask[t] {
            for (d, m) in mean.iter_mut().enumerate() {
                *m += values[t * dim + d];
            }
        }
    }
    for m in mean.iter_mut() {
        *m /= count as f64;
    }
    let mut var = vec![0.0f64; dim];
    for t in 0..frames {
        if mask[t] {
            for (d, v) in var.iter_mut().enumerate() {
                let delta = values[t * dim + d] - mean[d];
                *v += delta * delta;
            }
        }
    }
    for v in var.iter_mut() {
        *v /= count as f64;
    }
    let mut scale = vec![1.0f64; dim];
    for (d, s) in scale.iter_mut().enumerate() {
        let target = f64::from(gv[d]).max(0.0);
        let ratio = (target / var[d].max(1e-8)).sqrt();
        *s = 1.0 + strength * (ratio.clamp(0.8, 1.4) - 1.0);
    }
    if dim > 1 {
        scale[0] = 1.0; // Keep the log-gain envelope stable.
    }
    for t in 0..frames {
        if mask[t] {
            for d in 0..dim {
                let region = values[t * dim + d];
                values[t * dim + d] = region + (scale[d] - 1.0) * (region - mean[d]);
            }
        }
    }
}

/// Generated acoustic trajectories: 5 ms mel-cepstra, F0 in Hz, excitation filter taps.
#[derive(Debug, Clone)]
pub struct Trajectory {
    pub frames: usize,
    /// `(frames, 35)` mel-cepstra, row-major.
    pub mcp: Vec<f64>,
    /// `(frames,)` F0 in Hz, zero where unvoiced.
    pub f0: Vec<f64>,
    /// `(frames, 31)` excitation filter taps, row-major.
    pub lpf: Vec<f64>,
}

/// Port of `trajectory`: PDFs plus phone durations -> mel-cepstra, F0 and LPF taps.
#[allow(clippy::too_many_arguments)]
pub fn trajectory(
    dur: &[f32],
    mcp: &[f32],
    lf0: &[f32],
    lpf: &[f32],
    phones: &[String],
    speed: f32,
    pitch: f32,
    gv_mcp: &[f32],
    gv_lf0: &[f32],
) -> Result<Trajectory, String> {
    let speed = f64::from(speed);
    let pitch = f64::from(pitch);
    if !(0.25..=4.0).contains(&speed) || !(-24.0..=24.0).contains(&pitch) {
        return Err(
            "speed must be in [0.25, 4] and pitch in [-24, 24] semitones".to_string(),
        );
    }
    let n = phones.len();
    if n == 0 {
        return Err("Expected a nonempty phone sequence".to_string());
    }
    if dur.len() != n * DUR_DIM
        || mcp.len() != n * 5 * MCP_DIM
        || lf0.len() != n * 5 * LF0_DIM
        || lpf.len() != n * 5 * LPF_DIM
    {
        return Err("Incompatible duration or acoustic PDF shapes".to_string());
    }

    let counts = state_frames(dur, phones, speed)?;
    let frames: usize = counts.iter().sum();
    if frames == 0 {
        return Err("duration allocation produced no frames".to_string());
    }
    let mut ix = Vec::with_capacity(frames);
    for (row, &count) in counts.iter().enumerate() {
        for _ in 0..count {
            ix.push(row);
        }
    }
    let speech: Vec<bool> = ix
        .iter()
        .map(|&row| phones[row / 5] != "sil" && phones[row / 5] != "pau")
        .collect();

    let mut mcp_rows = vec![0.0f32; frames * MCP_DIM];
    let mut lf0_rows = vec![0.0f32; frames * LF0_DIM];
    let mut lpf_rows = vec![0.0f64; frames * LPF_TAPS];
    for (t, &row) in ix.iter().enumerate() {
        mcp_rows[t * MCP_DIM..(t + 1) * MCP_DIM]
            .copy_from_slice(&mcp[row * MCP_DIM..(row + 1) * MCP_DIM]);
        lf0_rows[t * LF0_DIM..(t + 1) * LF0_DIM]
            .copy_from_slice(&lf0[row * LF0_DIM..(row + 1) * LF0_DIM]);
        for d in 0..LPF_TAPS {
            lpf_rows[t * LPF_TAPS + d] = f64::from(lpf[row * LPF_DIM + d]);
        }
    }

    let mut mc = mlpg(&mcp_rows, frames, MCP_ORDER, None)?;
    apply_gv(&mut mc, frames, MCP_ORDER, &speech, gv_mcp, 0.65);

    let voiced: Vec<bool> = (0..frames)
        .map(|t| speech[t] && f64::from(lf0_rows[t * LF0_DIM + 6]) > 0.5)
        .collect();
    let mut lf0_mean = vec![0.0f32; frames * 6];
    for t in 0..frames {
        lf0_mean[t * 6..t * 6 + 6].copy_from_slice(&lf0_rows[t * LF0_DIM..t * LF0_DIM + 6]);
    }
    let mut log_f0 = mlpg(&lf0_mean, frames, 1, Some(&voiced))?;
    apply_gv(&mut log_f0, frames, 1, &voiced, gv_lf0, 0.5);

    let shift = pitch * std::f64::consts::LN_2 / 12.0;
    let mut f0 = vec![0.0f64; frames];
    for (t, slot) in f0.iter_mut().enumerate() {
        if voiced[t] {
            *slot = (log_f0[t] + shift).clamp(40.0f64.ln(), 1200.0f64.ln()).exp();
        }
    }

    Ok(Trajectory {
        frames,
        mcp: mc,
        f0,
        lpf: lpf_rows,
    })
}

// ---------------------------------------------------------------------------------------------
// Radix-2 FFT
// ---------------------------------------------------------------------------------------------

/// Minimal complex number used by the vocoder's radix-2 FFT.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub fn magnitude(self) -> f64 {
        self.re.hypot(self.im)
    }

    pub fn exp(self) -> Self {
        let mag = self.re.exp();
        Self::new(mag * self.im.cos(), mag * self.im.sin())
    }

    /// Integer power by repeated squaring (used for the `z^15` group delay).
    pub fn powi(self, mut exponent: u32) -> Self {
        let mut base = self;
        let mut acc = Self::new(1.0, 0.0);
        while exponent > 0 {
            if exponent & 1 == 1 {
                acc = acc * base;
            }
            base = base * base;
            exponent >>= 1;
        }
        acc
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
}

impl std::ops::Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, other: f64) -> Self {
        Self::new(self.re * other, self.im * other)
    }
}

impl std::ops::Div for Complex {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        let den = other.re * other.re + other.im * other.im;
        Self::new(
            (self.re * other.re + self.im * other.im) / den,
            (self.im * other.re - self.re * other.im) / den,
        )
    }
}

/// In-place iterative radix-2 Cooley-Tukey FFT of a fixed power-of-two length.
struct Fft {
    len: usize,
    rev: Vec<usize>,
    twiddle: Vec<Complex>,
}

impl Fft {
    fn new(len: usize) -> Self {
        debug_assert!(len.is_power_of_two());
        let bits = len.trailing_zeros();
        let mut rev = vec![0usize; len];
        for (i, slot) in rev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }
        let mut twiddle = Vec::with_capacity(len / 2);
        for k in 0..len / 2 {
            let angle = -2.0 * PI * (k as f64) / (len as f64);
            twiddle.push(Complex::new(angle.cos(), angle.sin()));
        }
        Self { len, rev, twiddle }
    }

    fn forward(&self, buf: &mut [Complex]) {
        for i in 0..self.len {
            let j = self.rev[i];
            if i < j {
                buf.swap(i, j);
            }
        }
        let mut span = 2usize;
        while span <= self.len {
            let half = span / 2;
            let step = self.len / span;
            let mut start = 0usize;
            while start < self.len {
                for k in 0..half {
                    let w = self.twiddle[k * step];
                    let a = buf[start + k];
                    let b = buf[start + k + half] * w;
                    buf[start + k] = a + b;
                    buf[start + k + half] = a - b;
                }
                start += span;
            }
            span <<= 1;
        }
    }

    fn inverse(&self, buf: &mut [Complex]) {
        for v in buf.iter_mut() {
            v.im = -v.im;
        }
        self.forward(buf);
        let inv = 1.0 / self.len as f64;
        for v in buf.iter_mut() {
            v.re *= inv;
            v.im = -v.im * inv;
        }
    }

    /// Real-input transform, returning the `len / 2 + 1` non-negative frequencies.
    ///
    /// Test-only convenience: `vocode` writes straight into its shared spectrum buffers.
    #[cfg(test)]
    fn rfft(&self, samples: &[f64]) -> Vec<Complex> {
        let mut buf = vec![Complex::ZERO; self.len];
        for (slot, &sample) in buf.iter_mut().zip(samples.iter()) {
            *slot = Complex::new(sample, 0.0);
        }
        self.forward(&mut buf);
        buf.truncate(self.len / 2 + 1);
        buf
    }

    /// Inverse of [`Self::rfft`], returning `len` real samples.
    fn irfft(&self, spectrum: &[Complex]) -> Vec<f64> {
        let bins = self.len / 2 + 1;
        let mut buf = vec![Complex::ZERO; self.len];
        let n = bins.min(spectrum.len());
        buf[..n].copy_from_slice(&spectrum[..n]);
        for k in 1..bins - 1 {
            buf[self.len - k] = Complex::new(spectrum[k].re, -spectrum[k].im);
        }
        self.inverse(&mut buf);
        buf.into_iter().map(|c| c.re).collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Warped minimum-phase mel-cepstrum vocoder
// ---------------------------------------------------------------------------------------------

/// Powers of the warped all-pass delay plus the `z^15` group delay, per rfft bin.
fn filter_basis(len: usize, orders: usize, alpha: f64) -> (Vec<Vec<Complex>>, Vec<Complex>) {
    let bins = len / 2 + 1;
    let mut basis = vec![vec![Complex::ZERO; bins]; orders];
    let mut delay = vec![Complex::ZERO; bins];
    let den_shift = Complex::new(1.0, 0.0);
    let alpha_c = Complex::new(alpha, 0.0);
    for (k, delay_slot) in delay.iter_mut().enumerate() {
        let angle = -2.0 * PI * (k as f64) / (len as f64);
        let z = Complex::new(angle.cos(), angle.sin());
        let warped = (z - alpha_c) / (den_shift - z * alpha);
        let mut power = Complex::new(1.0, 0.0);
        for order in basis.iter_mut() {
            order[k] = power;
            power = power * warped;
        }
        *delay_slot = z.powi(WARP_GROUP_DELAY as u32);
    }
    (basis, delay)
}

/// Port of `_ja_excitation`: integrate F0 across frames and split each pulse between samples.
fn excitation(hz: &[f64], rng: &mut XorShift64) -> (Vec<f64>, Vec<f64>) {
    let n = hz.len() * SPEECH_HOP;
    let mut pulses = vec![0.0f64; n];
    let centers: Vec<usize> = (0..hz.len()).filter(|&i| hz[i] > 0.0).collect();
    if !centers.is_empty() && n > 1 {
        let xp: Vec<f64> = centers
            .iter()
            .map(|&c| (c * SPEECH_HOP + SPEECH_HOP / 2) as f64)
            .collect();
        let fp: Vec<f64> = centers.iter().map(|&c| hz[c]).collect();
        let mut freq = vec![0.0f64; n];
        for (i, slot) in freq.iter_mut().enumerate() {
            *slot = interp(i as f64, &xp, &fp).clamp(40.0, 900.0);
        }
        let mut phase = 0.0f64;
        let mut phases = vec![0.0f64; n];
        for (i, slot) in phases.iter_mut().enumerate() {
            phase += freq[i] / SYNTH_RATE;
            *slot = phase + 0.5;
        }
        for i in 0..n - 1 {
            if phases[i + 1].floor() > phases[i].floor() {
                let frac = phases[i] - phases[i].floor();
                let part = (1.0 - frac) * SYNTH_RATE / freq[i + 1];
                let amplitude = (SYNTH_RATE / freq[i + 1]).sqrt();
                pulses[i] = (1.0 - part) * amplitude;
                pulses[i + 1] = part * amplitude;
            }
        }
    }

    // Deterministic Box-Muller Gaussian white noise.
    let mut noise = vec![0.0f64; n];
    let mut i = 0usize;
    while i < n {
        let u1 = ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
        let u2 = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        noise[i] = radius * theta.cos();
        if i + 1 < n {
            noise[i + 1] = radius * theta.sin();
        }
        i += 2;
    }
    (pulses, noise)
}

/// Linear interpolation with clamped endpoints (numpy `interp` semantics).
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if xp.is_empty() {
        return 0.0;
    }
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[xp.len() - 1] {
        return fp[fp.len() - 1];
    }
    let upper = xp.partition_point(|&v| v <= x);
    let lower = upper.saturating_sub(1);
    let span = xp[upper] - xp[lower];
    if span <= 0.0 {
        return fp[lower];
    }
    let t = (x - xp[lower]) / span;
    fp[lower] + t * (fp[upper] - fp[lower])
}

/// Zero-padded symmetric Hamming-windowed sinc low-pass FIR, normalised to unity DC gain.
fn lowpass_taps(taps: usize, cutoff: f64) -> Vec<f64> {
    let mut h = Vec::with_capacity(taps);
    let mid = (taps - 1) as f64 / 2.0;
    let mut sum = 0.0f64;
    for i in 0..taps {
        let k = i as f64 - mid;
        let arg = 2.0 * cutoff * k;
        let sinc = if arg.abs() < 1e-12 {
            1.0
        } else {
            (PI * arg).sin() / (PI * arg)
        };
        let window = 0.54 - 0.46 * (2.0 * PI * (i as f64) / ((taps - 1) as f64)).cos();
        let value = 2.0 * cutoff * sinc * window;
        h.push(value);
        sum += value;
    }
    if sum.abs() > 1e-12 {
        for v in h.iter_mut() {
            *v /= sum;
        }
    }
    h
}

/// 48 kHz -> 24 kHz decimation with a delay-compensated anti-aliasing FIR.
fn decimate2(input: &[f64]) -> Vec<f64> {
    let cutoff = DECIM_FC * (DEFAULT_SAMPLE_RATE as f64 / 2.0) / SYNTH_RATE;
    let taps = lowpass_taps(DECIM_TAPS, cutoff);
    let half = DECIM_TAPS / 2;
    let out_len = input.len() / 2;
    let mut out = vec![0.0f64; out_len];
    for (m, slot) in out.iter_mut().enumerate() {
        let center = 2 * m;
        let mut acc = 0.0f64;
        for (i, &tap) in taps.iter().enumerate() {
            let src = center as isize + i as isize - half as isize;
            if src >= 0 && (src as usize) < input.len() {
                acc += tap * input[src as usize];
            }
        }
        *slot = acc;
    }
    out
}

/// Second-order Butterworth high-pass biquad (Audio EQ Cookbook, `Q = 1/sqrt(2)`).
fn highpass(samples: &[f64], sample_rate: f64, corner: f64) -> Vec<f64> {
    let w0 = 2.0 * PI * corner / sample_rate;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() * std::f64::consts::FRAC_1_SQRT_2;
    let a0 = 1.0 + alpha;
    let b0 = (1.0 + cos_w0) / 2.0 / a0;
    let b1 = -(1.0 + cos_w0) / a0;
    let b2 = (1.0 + cos_w0) / 2.0 / a0;
    let a1 = -2.0 * cos_w0 / a0;
    let a2 = (1.0 - alpha) / a0;
    let mut out = Vec::with_capacity(samples.len());
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &x in samples {
        let y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = y;
        out.push(y);
    }
    out
}

/// Converts 5 ms frames of mel-cepstra, F0 (Hz) and excitation filters into a 24 kHz waveform.
pub fn vocode(mcp: &[f64], f0: &[f64], lpf: &[f64], seed: u64) -> Result<Vec<f32>, String> {
    let frames = f0.len();
    if mcp.len() != frames * MCP_ORDER || lpf.len() != frames * LPF_TAPS {
        return Err("Expected arrays of shapes (T,35), (T,), (T,31)".to_string());
    }
    if mcp.iter().chain(f0.iter()).chain(lpf.iter()).any(|v| !v.is_finite())
        || f0.iter().any(|&v| v < 0.0)
    {
        return Err("Acoustic parameters must be finite with nonnegative F0".to_string());
    }
    if frames == 0 {
        return Ok(Vec::new());
    }

    let hop = SPEECH_HOP;
    let fft = Fft::new(SPEECH_NFFT);
    let bins = SPEECH_NFFT / 2 + 1;
    let (basis, delay) = filter_basis(SPEECH_NFFT, MCP_ORDER, WARP_ALPHA);
    let mut rng = XorShift64::new(seed ^ 0x2545_F491_4F6C_DD1D);
    let (pulses, noise) = excitation(f0, &mut rng);

    let window: Vec<f64> = (0..hop * 2)
        .map(|i| {
            let s = (i as f64 * PI / (2.0 * hop as f64)).sin();
            s * s
        })
        .collect();
    let pad = hop / 2;
    let mut noise_pad = vec![0.0f64; noise.len() + 2 * pad];
    noise_pad[pad..pad + noise.len()].copy_from_slice(&noise);
    let residual: Vec<f64> = pulses.iter().zip(noise.iter()).map(|(p, n)| p - n).collect();
    let mut residual_pad = vec![0.0f64; residual.len() + 2 * pad];
    residual_pad[pad..pad + residual.len()].copy_from_slice(&residual);

    let mut sound = vec![0.0f64; frames * hop + SPEECH_NFFT];
    let mut response = vec![Complex::ZERO; bins];
    let mut source = vec![Complex::ZERO; bins];
    let mut spectrum = vec![Complex::ZERO; SPEECH_NFFT];
    let mut low_buf = vec![Complex::ZERO; SPEECH_NFFT];

    for frame in 0..frames {
        for slot in response.iter_mut() {
            *slot = Complex::ZERO;
        }
        for (order, weights) in basis.iter().enumerate() {
            let gain = mcp[frame * MCP_ORDER + order];
            if gain == 0.0 {
                continue;
            }
            for (slot, &w) in response.iter_mut().zip(weights.iter()) {
                *slot = *slot + w * gain;
            }
        }
        for slot in response.iter_mut() {
            slot.re = slot.re.clamp(-25.0, 20.0);
            *slot = slot.exp();
        }

        let base = frame * hop;
        for (i, slot) in spectrum.iter_mut().enumerate() {
            *slot = if i < hop * 2 {
                Complex::new(noise_pad[base + i] * window[i], 0.0)
            } else {
                Complex::ZERO
            };
        }
        fft.forward(&mut spectrum);
        for (slot, (noise_bin, delay_bin)) in source.iter_mut().zip(spectrum.iter().zip(delay.iter()))
        {
            *slot = *noise_bin * *delay_bin;
        }

        if f0[frame] > 0.0 {
            for (i, slot) in low_buf.iter_mut().enumerate() {
                *slot = if i < LPF_TAPS {
                    Complex::new(lpf[frame * LPF_TAPS + i], 0.0)
                } else {
                    Complex::ZERO
                };
            }
            fft.forward(&mut low_buf);
            for (i, slot) in spectrum.iter_mut().enumerate() {
                *slot = if i < hop * 2 {
                    Complex::new(residual_pad[base + i] * window[i], 0.0)
                } else {
                    Complex::ZERO
                };
            }
            fft.forward(&mut spectrum);
            for (i, slot) in source.iter_mut().enumerate() {
                *slot = *slot + spectrum[i] * low_buf[i];
            }
        }

        for (slot, resp) in source.iter_mut().zip(response.iter()) {
            *slot = *slot * *resp;
        }
        let block = fft.irfft(&source);
        for (i, value) in block.iter().enumerate() {
            sound[base + i] += *value;
        }
    }

    let offset = hop / 2 + WARP_GROUP_DELAY;
    if offset + frames * hop > sound.len() {
        return Err("vocoder overlap-add buffer underrun".to_string());
    }
    let segment = sound[offset..offset + frames * hop].to_vec();
    let decimated = decimate2(&segment);
    let mut filtered = highpass(&decimated, DEFAULT_SAMPLE_RATE as f64, HIGHPASS_HZ);

    let fade_len = 120.min(filtered.len() / 2);
    if fade_len > 0 {
        for i in 0..fade_len {
            let gain = if fade_len == 1 {
                0.0
            } else {
                let s = (i as f64) * (PI / 2.0) / ((fade_len - 1) as f64);
                s.sin()
            };
            filtered[i] *= gain;
            let last = filtered.len() - 1 - i;
            filtered[last] *= gain;
        }
    }

    let peak = filtered
        .iter()
        .fold(0.0f64, |acc, &v| acc.max(v.abs()))
        .max(1e-8);
    let scale = 0.92 / peak;
    Ok(filtered.iter().map(|&v| (v * scale) as f32).collect())
}

// ---------------------------------------------------------------------------------------------
// WAV writer
// ---------------------------------------------------------------------------------------------

/// Writes 16-bit PCM mono `RIFF/WAVE` plus a `LIST/INFO/ICMT` attribution chunk.
pub fn write_wav(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    credit: &str,
) -> Result<(), String> {
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let value = (f64::from(sample).clamp(-1.0, 1.0) * 32767.0).round() as i32;
        let value = value.clamp(-32768, 32767) as i16;
        pcm.extend_from_slice(&value.to_le_bytes());
    }

    let mut out = Vec::with_capacity(44 + pcm.len() + 64);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&0u32.to_le_bytes()); // patched once the total size is known
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    out.extend_from_slice(&pcm);

    let mut text = credit.as_bytes().to_vec();
    text.push(0);
    let mut info = Vec::with_capacity(text.len() + 9);
    info.extend_from_slice(b"INFO");
    info.extend_from_slice(b"ICMT");
    info.extend_from_slice(&(text.len() as u32).to_le_bytes());
    info.extend_from_slice(&text);
    if text.len() % 2 == 1 {
        info.push(0);
    }
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&(info.len() as u32).to_le_bytes());
    out.extend_from_slice(&info);

    let riff_size = (out.len() - 8) as u32;
    out[4..8].copy_from_slice(&riff_size.to_le_bytes());
    fs::write(path, &out).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn phones_of(labels: &[String]) -> Vec<String> {
        labels
            .iter()
            .map(|l| {
                l.split_once("/A:")
                    .map(|(p, _)| p)
                    .unwrap_or(l)
                    .split(&['^', '-', '+', '='][..])
                    .nth(2)
                    .unwrap_or_default()
                    .to_string()
            })
            .collect()
    }

    const MINI_CONFIG: &str = r#"{
      "hidden_size": 256,
      "wsp_ja": {
        "phones": ["A", "N", "o", "sil"],
        "patterns": ["*+1-*", "*-1", "*/A:0+*", "*+1?/J:*", "exact"],
        "offsets": [0, 1, 5, 10, 15, 20, 30, 40, 60, 80, 100, 120, 121, 122, 123, 124, 125, 128, 132],
        "num_context": 441,
        "credit": "HTS Voice \"Mei\" \\ by MMDAgent",
        "sample_rate": 24000
      }
    }"#;

    #[test]
    fn test_config_json_nested_and_escapes() {
        let cfg = WspJaConfig::from_json_str(MINI_CONFIG).unwrap();
        assert_eq!(cfg.phones.len(), 4);
        assert_eq!(cfg.patterns.len(), 5);
        assert_eq!(cfg.offsets.len(), 19);
        assert_eq!(cfg.num_context, 441);
        assert_eq!(cfg.sample_rate, 24_000);
        assert_eq!(cfg.credit, "HTS Voice \"Mei\" \\ by MMDAgent");
        assert!(WspJaConfig::from_json_str("{\"wsp_ja\":{}}").is_err());
        assert!(WspJaConfig::from_json_str("not json").is_err());

        let dir = std::env::temp_dir().join("babelea_audio_cfg_test");
        let _ = fs::create_dir_all(&dir);
        let weights = dir.join("model.safetensors");
        let cfg_path = dir.join("config.json");
        fs::write(&cfg_path, MINI_CONFIG).unwrap();
        assert_eq!(
            WspJaConfig::resolve_config_path(&weights, None).unwrap(),
            cfg_path
        );
        let explicit = dir.join("other.json");
        assert_eq!(
            WspJaConfig::resolve_config_path(&weights, Some(&explicit)).unwrap(),
            explicit
        );
        assert!(WspJaConfig::resolve_config_path(
            &dir.join("nested").join("weights.safetensors"),
            None
        )
        .is_err());
        assert_eq!(WspJaConfig::load_from_json(&cfg_path).unwrap(), cfg);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_kana_labels_konnichiwa() {
        let labels = kana_labels("こんにちは").unwrap();
        assert_eq!(labels.len(), 11);
        assert_eq!(
            phones_of(&labels),
            vec!["sil", "k", "o", "N", "n", "i", "ch", "i", "w", "a", "sil"]
        );
        for label in &labels {
            assert!(label.ends_with("/K:1+1-5"), "{label}");
            assert!(label.contains("/A:"));
        }
        // The first event is the leading silence: `xx^xx` are its two pseudo-left contexts and
        // `k=o` are the two phones that follow it.
        assert!(
            labels[0].starts_with("xx^xx-sil+k=o/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:02+xx_xx"),
            "{}",
            labels[0]
        );
        assert!(labels[0].contains("/E:xx_xx!xx_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:5_5%0_0_xx"));
        assert!(labels[0].contains("/H:xx_xx/I:xx-xx@xx+xx&xx-xx|xx+xx/J:1_5"));
        // `こんにちは` becomes `こんにちわ` before the kana inventory is applied.
        assert!(!phones_of(&labels).iter().any(|p| p == "h"));
    }

    #[test]
    fn test_kana_labels_devoicing_and_particles() {
        let labels = kana_labels("わたしはがくせいです。").unwrap();
        let phones = phones_of(&labels);
        assert_eq!(phones.len(), 21);
        assert_eq!(phones[0], "sil");
        assert_eq!(phones[phones.len() - 1], "sil");
        // わたしは -> わたしわ (particle fix), then katakana.
        assert_eq!(&phones[1..3], &["w", "a"]);
        assert!(!phones.iter().any(|p| p == "h"));
        // Polite です devoicing upper-cases the final vowel, as does `く` before `せ`.
        assert_eq!(phones.iter().filter(|p| p.as_str() == "U").count(), 2);
        assert_eq!(phones[phones.len() - 2], "U");
    }

    #[test]
    fn test_kana_labels_long_vowel_and_errors() {
        let labels = kana_labels("ミニドラ オーディオ").unwrap();
        let phones = phones_of(&labels);
        // オー keeps two mora slots both mapping to `o` (long vowels duplicate the nucleus),
        // so `o` appears four times overall: ド, オ, ー and the final オ.
        assert_eq!(phones.iter().filter(|p| p.as_str() == "o").count(), 4);
        assert!(phones.contains(&"d".to_string()));
        assert!(kana_labels("ー").is_err());
        assert!(kana_labels("漢字").is_err());
        assert!(kana_labels("").is_err());
    }

    #[test]
    fn test_split_ja_chunks_sentence_boundaries() {
        let chunks = split_ja_chunks("おはよう。こんばんは!それでは?").unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], "おはよう。");
        assert_eq!(chunks[1], "こんばんは!");
        let long = "あ".repeat(140);
        let wrapped = split_ja_chunks(&long).unwrap();
        assert!(wrapped.len() >= 2);
        assert!(wrapped.iter().all(|c| c.chars().count() <= 112));
        assert!(split_ja_chunks("   ").is_err());
        assert!(split_ja_chunks("、。").is_err());
    }

    #[test]
    fn test_wildcard_patterns() {
        assert!(WildcardPattern::new("*&1-*").matches("xx&1-2"));
        assert!(!WildcardPattern::new("*&1-*").matches("xx&2-1"));
        // Only a leading star: the body must anchor at the end.
        assert!(WildcardPattern::new("*-1").matches("abc-1"));
        assert!(!WildcardPattern::new("*-1").matches("abc-12"));
        // Only a trailing star: the body must anchor at the start.
        assert!(WildcardPattern::new("xx*").matches("xxabc"));
        assert!(!WildcardPattern::new("xx*").matches("a xx"));
        // Both sides free: substring search.
        assert!(WildcardPattern::new("*/A:0+*").matches("/B:02-xx_xx/A:0+1+2"));
        // Single-character wildcard.
        assert!(WildcardPattern::new("*+1?/J:*").matches("+13/J:1_2"));
        assert!(!WildcardPattern::new("*+1?/J:*").matches("+1/J:1_2"));
        assert!(WildcardPattern::new("*/A:-??+*").matches("/A:-10+2"));
        // Fully anchored patterns behave like an exact match.
        assert!(WildcardPattern::new("exact").matches("exact"));
        assert!(!WildcardPattern::new("exact").matches("exactly"));
        assert!(!WildcardPattern::new("exact").matches("an exact"));
        // `*` alone matches anything, the empty pattern only the empty string.
        assert!(WildcardPattern::new("*").matches("anything"));
        assert!(WildcardPattern::new("").matches(""));
        assert!(!WildcardPattern::new("").matches("x"));
        assert_eq!(WildcardPattern::new("*abc*").body_len(), 3);
    }

    #[test]
    fn test_banded_cholesky_solve_exact_residual() {
        let n = 24usize;
        let mut diag = vec![0.0f64; n];
        let mut off1 = vec![0.0f64; n];
        let mut off2 = vec![0.0f64; n];
        for i in 0..n {
            diag[i] = 12.0 + (i as f64) * 0.5;
            off1[i] = -1.5;
            off2[i] = 0.5;
        }
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
        let x = banded_cholesky_solve(&diag, &off1, &off2, &rhs).unwrap();
        let mut residual = vec![0.0f64; n];
        for i in 0..n {
            let mut acc = diag[i] * x[i];
            if i >= 1 {
                acc += off1[i - 1] * x[i - 1];
            }
            if i + 1 < n {
                acc += off1[i] * x[i + 1];
            }
            if i >= 2 {
                acc += off2[i - 2] * x[i - 2];
            }
            if i + 2 < n {
                acc += off2[i] * x[i + 2];
            }
            residual[i] = acc - rhs[i];
        }
        let worst = residual.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        assert!(worst < 1e-10, "worst residual {worst:e}");
    }

    #[test]
    fn test_mlpg_matches_dense_system() {
        let frames = 12usize;
        let dim = 2usize;
        let width = 6 * dim;
        let mut pdfs = vec![0.0f32; frames * width];
        for t in 0..frames {
            for d in 0..dim {
                let base = t * width + d;
                pdfs[base] = (t as f32) * 0.5 + (d as f32);
                pdfs[base + dim] = 0.25 * (t as f32) - 0.1;
                pdfs[base + 2 * dim] = 0.05 * ((t % 3) as f32);
                pdfs[base + 3 * dim] = 1.5 + 0.1 * (t as f32);
                pdfs[base + 4 * dim] = 2.0 + 0.05 * (d as f32);
                pdfs[base + 5 * dim] = 3.0 + 0.02 * (t as f32);
            }
        }
        let solved = mlpg(&pdfs, frames, dim, None).unwrap();

        // Independent dense assembly of the same normal equations from the *definition*:
        //   A = Dm + Wd^T Dw Wd + Wdd^T Dww Wdd,   b = Dm m + Wd^T Dw dm + Wdd^T Dww ddm
        // with the delta window [-.5, 0, .5] and the curvature window [1, -2, 1] centred on the
        // interior frames only.
        for d in 0..dim {
            let mut a = vec![vec![0.0f64; frames]; frames];
            let mut b = vec![0.0f64; frames];
            for t in 0..frames {
                let base = t * width + d;
                let inv = 1.0 / f64::from(pdfs[base + 3 * dim]);
                a[t][t] += inv;
                b[t] += inv * f64::from(pdfs[base]);
            }
            for t in 1..frames - 1 {
                let wd = 1.0
                    / f64::from(pdfs[t * width + d + 4 * dim]);
                let wdd = 1.0
                    / f64::from(pdfs[t * width + d + 5 * dim]);
                let dmean = f64::from(pdfs[t * width + d + dim]);
                let ddmean = f64::from(pdfs[t * width + d + 2 * dim]);
                // Delta window over (t-1, t+1).
                a[t - 1][t - 1] += 0.25 * wd;
                a[t + 1][t + 1] += 0.25 * wd;
                a[t + 1][t - 1] -= 0.25 * wd;
                a[t - 1][t + 1] -= 0.25 * wd;
                b[t - 1] += -0.5 * wd * dmean;
                b[t + 1] += 0.5 * wd * dmean;
                // Curvature window over (t-1, t, t+1).
                a[t - 1][t - 1] += wdd;
                a[t][t] += 4.0 * wdd;
                a[t + 1][t + 1] += wdd;
                a[t - 1][t] -= 2.0 * wdd;
                a[t][t - 1] -= 2.0 * wdd;
                a[t][t + 1] -= 2.0 * wdd;
                a[t + 1][t] -= 2.0 * wdd;
                a[t - 1][t + 1] += wdd;
                a[t + 1][t - 1] += wdd;
                b[t - 1] += wdd * ddmean;
                b[t] += -2.0 * wdd * ddmean;
                b[t + 1] += wdd * ddmean;
            }
            let mut worst = 0.0f64;
            for i in 0..frames {
                let mut acc = 0.0f64;
                for j in 0..frames {
                    acc += a[i][j] * solved[j * dim + d];
                }
                worst = worst.max((acc - b[i]).abs());
            }
            assert!(worst < 1e-10, "dim {d} worst residual {worst:e}");
        }

        // With the dynamic precisions switched off the solution is exactly the frame means.
        let mut flat = pdfs.clone();
        for t in 0..frames {
            for d in 0..dim {
                flat[t * width + d + 4 * dim] = 1e30;
                flat[t * width + d + 5 * dim] = 1e30;
            }
        }
        let means = mlpg(&flat, frames, dim, None).unwrap();
        for t in 0..frames {
            for d in 0..dim {
                let expect = f64::from(pdfs[t * width + d]);
                assert!((means[t * dim + d] - expect).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn test_state_frames_and_trajectory_ranges() {
        let n = 3usize;
        let phones = vec!["sil".to_string(), "a".to_string(), "sil".to_string()];
        let mut dur = vec![0.0f32; n * DUR_DIM];
        for p in 0..n {
            for j in 0..5 {
                dur[p * DUR_DIM + j] = 10.0;
            }
        }
        let counts = state_frames(&dur, &phones, 1.0).expect("duration allocation");
        assert_eq!(counts.len(), n * 5);
        assert!(counts.iter().all(|&c| c >= 1));
        // The leading silence is capped at 13 frames upstream.
        assert!(counts[..5].iter().sum::<usize>() <= 13);

        let mut mcp = vec![0.0f32; n * 5 * MCP_DIM];
        let mut lf0 = vec![0.0f32; n * 5 * LF0_DIM];
        let mut lpf = vec![0.0f32; n * 5 * LPF_DIM];
        for row in 0..n * 5 {
            for d in 0..MCP_DIM {
                mcp[row * MCP_DIM + d] = if d % 6 == 3 { 1.0 } else { 0.01 };
            }
            for j in 6..LF0_DIM {
                lf0[row * LF0_DIM + j] = 1.0;
            }
            for d in 0..LPF_DIM {
                lpf[row * LPF_DIM + d] = 0.0;
            }
        }
        let path = trajectory(
            &dur, &mcp, &lf0, &lpf, &phones, 1.0, 0.0, &[0.0; GV_MCP_DIM], &[0.0; GV_LF0_DIM],
        )
        .unwrap();
        assert!(path.frames > 0);
        assert_eq!(path.mcp.len(), path.frames * MCP_ORDER);
        assert_eq!(path.lpf.len(), path.frames * LPF_TAPS);
        assert!(path.mcp.iter().all(|v| v.is_finite()));
        assert!(path.f0.iter().all(|&v| v == 0.0 || (40.0..=1200.0).contains(&v)));
        assert!(trajectory(&dur, &mcp, &lf0, &lpf, &phones, 0.1, 0.0, &[], &[]).is_err());
        assert!(trajectory(&dur, &mcp, &lf0, &lpf, &phones, 1.0, 25.0, &[], &[]).is_err());
        assert!(trajectory(&dur, &mcp, &lf0, &lpf, &[], 1.0, 0.0, &[], &[]).is_err());
        assert!(trajectory(&dur[..4], &mcp, &lf0, &lpf, &phones, 1.0, 0.0, &[], &[]).is_err());
    }

    #[test]
    fn test_fft_roundtrip_and_real_transform() {
        let len = 1024usize;
        let fft = Fft::new(len);
        let signal: Vec<f64> = (0..len)
            .map(|i| {
                let x = i as f64;
                (x * 0.043).sin() * 1.7 + (x * 0.311).cos() * 0.4
            })
            .collect();
        let mut buf: Vec<Complex> = signal.iter().map(|&v| Complex::new(v, 0.0)).collect();
        fft.forward(&mut buf);
        fft.inverse(&mut buf);
        for (a, b) in signal.iter().zip(buf.iter()) {
            assert!((a - b.re).abs() < 1e-10, "roundtrip {a} vs {}", b.re);
            assert!(b.im.abs() < 1e-10);
        }

        let spectrum = fft.rfft(&signal);
        assert_eq!(spectrum.len(), len / 2 + 1);
        let recovered = fft.irfft(&spectrum);
        assert_eq!(recovered.len(), len);
        for (a, b) in signal.iter().zip(recovered.iter()) {
            assert!((a - b).abs() < 1e-10, "rfft roundtrip {a} vs {b}");
        }

        // A pure DC signal concentrates all energy in bin 0.
        let dc = vec![2.0f64; len];
        let dc_spec = fft.rfft(&dc);
        assert!((dc_spec[0].re - 2.0 * len as f64).abs() < 1e-8);
        assert!(dc_spec[1].magnitude() < 1e-8);
    }

    #[test]
    fn test_vocode_shapes_and_normalization() {
        let frames = 40usize;
        let mut mcp = vec![0.0f64; frames * MCP_ORDER];
        let mut f0 = vec![0.0f64; frames];
        let lpf = vec![0.0f64; frames * LPF_TAPS];
        for frame in 0..frames {
            f0[frame] = if frame % 7 == 0 { 0.0 } else { 140.0 };
            mcp[frame * MCP_ORDER] = 0.5;
        }
        let audio = vocode(&mcp, &f0, &lpf, 7).unwrap();
        assert_eq!(audio.len(), frames * SPEECH_HOP / 2);
        assert!(audio.iter().all(|v| v.is_finite()));
        let peak = audio.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        assert!(peak > 0.0 && peak <= 0.921);
        assert!(vocode(&mcp[..3], &f0, &lpf, 0).is_err());
        assert!(vocode(&[], &[], &[], 0).unwrap().is_empty());
        let mut bad = f0.clone();
        bad[3] = f64::NAN;
        assert!(vocode(&mcp, &bad, &lpf, 0).is_err());
        // Decimation must halve the rate and the highpass must leave finite output.
        assert_eq!(decimate2(&[1.0; 10]).len(), 5);
        let hp = highpass(&[1.0, -1.0, 1.0, -1.0], 24_000.0, 50.0);
        assert_eq!(hp.len(), 4);
        assert!(hp.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_write_wav_header_and_attribution() {
        let dir = std::env::temp_dir().join("babelea_audio_wav_test");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("out.wav");
        let samples: Vec<f32> = (0..480).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
        let credit = "HTS Voice \"Mei\" by MMDAgent Project Team, CC BY 3.0";
        write_wav(&path, &samples, DEFAULT_SAMPLE_RATE, credit).unwrap();
        let bytes = fs::read(&path).unwrap();

        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize, bytes.len() - 8);
        let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
        let rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let bits = u16::from_le_bytes([bytes[34], bytes[35]]);
        assert_eq!(channels, 1);
        assert_eq!(rate, DEFAULT_SAMPLE_RATE);
        assert_eq!(bits, 16);
        let data_len = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]) as usize;
        assert_eq!(data_len, samples.len() * 2);

        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("LIST"));
        assert!(text.contains("INFOICMT"));
        assert!(text.contains(credit));
        assert_eq!(bytes.len() % 2, 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
