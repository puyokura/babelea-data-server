use std::collections::HashSet;

use crate::exoskeleton::extract_content_units;
use crate::net_proto::RepackEvent;

pub const MAX_IDENT_KEYS: usize = 16;
pub const MAX_IDENT_KEY_BYTES: usize = 64;
pub const MAX_SPEC_TEXTS: usize = 8;
pub const MAX_SPEC_TEXT_BYTES: usize = 96;
pub const DEFAULT_ANCHOR_COV_THRESHOLD: f32 = 0.50;
pub const DEFAULT_REP_PENALTY_THRESHOLD: f32 = 0.60;
pub const DEFAULT_STAGE_COS_THRESHOLD: f32 = 0.45;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepackPayload {
    pub event: RepackEvent,
    pub ident_keys: Vec<String>,
    pub spec_texts: Vec<String>,
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_structured_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'.' | b':' | b'/' | b'-')
}

fn starts_with_ci(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len()
        && haystack[..needle.len()]
            .iter()
            .zip(needle.iter())
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
}

fn is_valid_ident_key(s: &str) -> bool {
    let len = s.len();
    if !(2..=MAX_IDENT_KEY_BYTES).contains(&len) {
        return false;
    }
    if s.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return false;
    }
    s.chars().any(|c| c.is_alphanumeric() || c == '_')
}

fn push_unique(keys: &mut Vec<String>, key: &str) -> bool {
    if keys.len() >= MAX_IDENT_KEYS {
        return false;
    }
    if !is_valid_ident_key(key) {
        return true;
    }
    if keys.iter().any(|existing| existing == key) {
        return true;
    }
    keys.push(key.to_string());
    true
}

/// Closed list of language keywords (Rust / C-family / Python /
/// JavaScript common core), verbatim from upstream `Babelea/src/repack.rs`.
/// Identifiers in this list are syntax, not knowledge keys, and are never extracted:
/// the list is closed-class by design and does not grow with vocabulary.
const KEYWORDS: [&str; 63] = [
    "fn", "let", "mut", "pub", "struct", "impl", "enum", "match", "if", "else", "for", "while",
    "loop", "return", "break", "continue", "const", "static", "use", "mod", "ref", "move", "async",
    "await", "dyn", "trait", "type", "where", "crate", "self", "Self", "true", "false", "None",
    "Some", "Ok", "Err", "function", "var", "class", "extends", "new", "this", "import", "from",
    "export", "default", "void", "int", "float", "bool", "str", "def", "pass", "True", "False",
    "print", "println", "in", "of", "is", "as", "do",
];

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Split one identifier into parts: snake_case segments, then camelCase / PascalCase boundaries
/// within each segment (`velocityY` -> `velocity`, `Y`; `AabbTree` -> `Aabb`, `Tree`). Acronym runs
/// stay together except for a trailing capital that opens a new word (`AABBTree` -> `AABB`, `Tree`).
fn split_identifier(ident: &str) -> Vec<String> {
    let mut parts = Vec::new();
    for segment in ident.split('_') {
        if segment.is_empty() {
            continue;
        }
        let chars: Vec<char> = segment.chars().collect();
        let mut start = 0usize;
        for i in 1..chars.len() {
            let prev = chars[i - 1];
            let cur = chars[i];
            let next_is_lower = chars
                .get(i + 1)
                .map(|c| c.is_ascii_lowercase())
                .unwrap_or(false);
            let boundary = (prev.is_ascii_lowercase() && cur.is_ascii_uppercase())
                || (prev.is_ascii_digit() != cur.is_ascii_digit())
                || (prev.is_ascii_uppercase() && cur.is_ascii_uppercase() && next_is_lower);
            if boundary {
                parts.push(chars[start..i].iter().collect());
                start = i;
            }
        }
        parts.push(chars[start..].iter().collect());
    }
    parts
}

fn push_key(out: &mut Vec<String>, seen: &mut HashSet<String>, key: &str) {
    if seen.insert(key.to_string()) {
        out.push(key.to_string());
    }
}

fn is_timestamp_like(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return true;
    }
    // YYYY-MM-DD or YYYY/MM/DD prefix.
    if b.len() >= 10
        && b[0..4].iter().all(|c| c.is_ascii_digit())
        && (b[4] == b'-' || b[4] == b'/')
        && b[5..7].iter().all(|c| c.is_ascii_digit())
        && b[4] == b[7]
        && b[8..10].iter().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    // HH:MM:SS prefix.
    if b.len() >= 8
        && b[0..2].iter().all(|c| c.is_ascii_digit())
        && b[2] == b':'
        && b[3..5].iter().all(|c| c.is_ascii_digit())
        && b[5] == b':'
        && b[6..8].iter().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    let allowed = b.iter().all(|&c| {
        c.is_ascii_digit()
            || matches!(
                c,
                b'-' | b':' | b'.' | b'T' | b't' | b'Z' | b'z' | b'+' | b'/'
            )
    });
    if allowed {
        let digits = b.iter().filter(|c| c.is_ascii_digit()).count();
        if digits >= 4 && digits < b.len() {
            return true;
        }
        if digits == b.len() && b.len() >= 6 {
            return true;
        }
    }
    false
}

fn is_version_like(s: &str) -> bool {
    let t = if let Some(rest) = s.strip_prefix('v') {
        rest
    } else if let Some(rest) = s.strip_prefix('V') {
        rest
    } else {
        s
    };
    if !t.contains('.') {
        return false;
    }
    let mut has_digit = false;
    for b in t.bytes() {
        if b.is_ascii_digit() {
            has_digit = true;
        } else if b != b'.' {
            return false;
        }
    }
    has_digit
}

fn collect_e_codes(raw: &str, keys: &mut Vec<String>) {
    let b = raw.as_bytes();
    let mut i = 0usize;
    while i + 5 <= b.len() && keys.len() < MAX_IDENT_KEYS {
        if b[i] == b'E'
            && b[i + 1..i + 5].iter().all(|c| c.is_ascii_digit())
            && (i == 0 || !is_word_byte(b[i - 1]))
            && (i + 5 == b.len() || !is_word_byte(b[i + 5]))
        {
            let key = &raw[i..i + 5];
            push_unique(keys, key);
            i += 5;
        } else {
            i += 1;
        }
    }
}

fn collect_sqlstate_codes(raw: &str, keys: &mut Vec<String>) {
    let b = raw.as_bytes();
    let mut i = 0usize;
    while i + 8 <= b.len() && keys.len() < MAX_IDENT_KEYS {
        if (i == 0 || !is_word_byte(b[i - 1])) && starts_with_ci(&b[i..], b"SQLSTATE") {
            let mut j = i + 8;
            while j < b.len()
                && (b[j].is_ascii_whitespace()
                    || matches!(
                        b[j],
                        b':' | b'=' | b'[' | b']' | b'(' | b')' | b'"' | b'\'' | b'`' | b'#'
                    ))
            {
                j += 1;
            }
            if j + 5 <= b.len() {
                let code = &b[j..j + 5];
                let all_alnum = code.iter().all(|c| c.is_ascii_alphanumeric());
                let has_digit = code.iter().any(|c| c.is_ascii_digit());
                let next_ok = j + 5 == b.len() || !is_word_byte(b[j + 5]);
                if all_alnum && has_digit && next_ok {
                    let normalized: String = code
                        .iter()
                        .map(|&c| c.to_ascii_uppercase() as char)
                        .collect();
                    push_unique(keys, &normalized);
                    i = j + 5;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn collect_cve_codes(raw: &str, keys: &mut Vec<String>) {
    let b = raw.as_bytes();
    let mut i = 0usize;
    while i + 9 <= b.len() && keys.len() < MAX_IDENT_KEYS {
        if (i == 0 || !is_word_byte(b[i - 1]))
            && starts_with_ci(&b[i..], b"CVE-")
            && b[i + 4..i + 8].iter().all(|c| c.is_ascii_digit())
            && b[i + 8] == b'-'
        {
            let mut k = i + 9;
            while k < b.len() && b[k].is_ascii_digit() {
                k += 1;
            }
            if k > i + 9 && (k == b.len() || !is_word_byte(b[k])) {
                let mut key = String::new();
                key.push_str("CVE-");
                key.push_str(&raw[i + 4..i + 8]);
                key.push('-');
                key.push_str(&raw[i + 9..k]);
                push_unique(keys, &key);
                i = k;
                continue;
            }
        }
        i += 1;
    }
}

fn collect_http_codes(raw: &str, keys: &mut Vec<String>) {
    let b = raw.as_bytes();
    let mut i = 0usize;
    while i + 4 <= b.len() && keys.len() < MAX_IDENT_KEYS {
        if (i == 0 || !is_word_byte(b[i - 1]))
            && starts_with_ci(&b[i..], b"HTTP")
            && i + 4 < b.len()
            && (b[i + 4] == b'_' || b[i + 4] == b' ')
        {
            let d = i + 5;
            if d + 3 <= b.len()
                && (b[d] == b'4' || b[d] == b'5')
                && b[d + 1].is_ascii_digit()
                && b[d + 2].is_ascii_digit()
                && (d + 3 == b.len() || !is_word_byte(b[d + 3]))
            {
                let mut key = String::new();
                key.push_str("HTTP_");
                key.push_str(&raw[d..d + 3]);
                push_unique(keys, &key);
                i = d + 3;
                continue;
            }
        }
        i += 1;
    }
}

fn collect_backtick_idents(raw: &str, out: &mut Vec<String>) {
    let mut open: Option<usize> = None;
    for (idx, ch) in raw.char_indices() {
        if ch == '`' {
            if let Some(start) = open.take() {
                let content = raw[start..idx].trim();
                if is_valid_ident_key(content) && !is_timestamp_like(content) {
                    out.push(content.to_string());
                }
            } else {
                open = Some(idx + 1);
            }
        }
    }
}

fn trim_token_end(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > 0 {
        let prev = bytes[end - 1];
        if matches!(prev, b'-' | b'.' | b':' | b'/' | b',') {
            end -= 1;
        } else {
            break;
        }
    }
    &s[..end]
}

fn strip_line_suffix(s: &str) -> &str {
    let mut cur = s;
    loop {
        let bytes = cur.as_bytes();
        let mut cut: Option<usize> = None;
        let mut idx = bytes.len();
        while idx > 0 {
            idx -= 1;
            if bytes[idx] == b':' {
                let part_of_double = (idx > 0 && bytes[idx - 1] == b':')
                    || (idx + 1 < bytes.len() && bytes[idx + 1] == b':');
                if part_of_double {
                    continue;
                }
                let suffix = &cur[idx + 1..];
                if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                    cut = Some(idx);
                }
                break;
            }
        }
        if let Some(c) = cut {
            cur = &cur[..c];
        } else {
            break;
        }
    }
    cur
}

fn is_known_file_extension(ext: &str) -> bool {
    matches!(
        ext,
        "rs" | "py"
            | "js"
            | "ts"
            | "tsx"
            | "jsx"
            | "go"
            | "java"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "cc"
            | "cs"
            | "rb"
            | "php"
            | "sql"
            | "sh"
            | "ps1"
            | "bat"
            | "toml"
            | "json"
            | "yaml"
            | "yml"
            | "xml"
            | "md"
            | "txt"
            | "lock"
            | "html"
            | "css"
            | "vue"
            | "swift"
            | "kt"
            | "scala"
            | "lua"
            | "pl"
            | "r"
            | "m"
    )
}

fn is_file_like_dotted(name: &str) -> bool {
    if name.matches('.').count() != 1 {
        return false;
    }
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => {
            is_known_file_extension(&ext.to_ascii_lowercase())
        }
        _ => false,
    }
}

fn extract_terminal(tok: &str) -> (Option<String>, &'static str) {
    let (sep, parts): (&'static str, Vec<&str>) = if tok.contains("::") {
        ("::", tok.split("::").collect())
    } else if tok.contains('/') {
        ("/", tok.split('/').collect())
    } else {
        (".", tok.split('.').collect())
    };
    let last = parts.iter().rev().find(|p| !p.is_empty()).copied();
    let mut terminal = last.map(|s| s.to_string());
    if sep == "." && is_file_like_dotted(tok) {
        terminal = Some(tok.to_string());
    }
    (terminal, sep)
}

fn qualified_within_limit(tok: &str, sep: &str) -> Option<String> {
    if tok.len() <= MAX_IDENT_KEY_BYTES {
        return Some(tok.to_string());
    }
    let parts: Vec<&str> = tok.split(sep).filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    let mut acc = String::new();
    for part in parts.iter().rev() {
        let needed = if acc.is_empty() {
            part.len()
        } else {
            part.len() + sep.len()
        };
        if acc.len() + needed > MAX_IDENT_KEY_BYTES {
            break;
        }
        if acc.is_empty() {
            acc.push_str(part);
        } else {
            let mut next = String::with_capacity(acc.len() + needed);
            next.push_str(part);
            next.push_str(sep);
            next.push_str(&acc);
            acc = next;
        }
    }
    if acc.len() >= 2 && acc.len() <= MAX_IDENT_KEY_BYTES {
        Some(acc)
    } else {
        None
    }
}

fn is_hard_noise_path(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    let system_prefixes = [
        "/usr/", "/lib/", "/lib64/", "/etc/", "/proc/", "/sys/", "/dev/", "/bin/", "/sbin/",
        "/var/", "/tmp/", "/opt/", "/mnt/", "/boot/", "/run/", "/root/", "/snap/",
    ];
    if lower.starts_with('/')
        && system_prefixes
            .iter()
            .any(|prefix| lower.starts_with(prefix))
    {
        return true;
    }
    for segment in lower.split('/').filter(|s| !s.is_empty()) {
        if matches!(
            segment,
            "node_modules" | "target" | "dist" | ".git" | ".cargo" | "__pycache__" | "deps"
        ) {
            return true;
        }
    }
    false
}

fn is_noisy_full_path(tok: &str) -> bool {
    if tok.starts_with('/')
        || tok.starts_with("~/")
        || tok.starts_with("./")
        || tok.starts_with("../")
    {
        return true;
    }
    let b = tok.as_bytes();
    if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'/' {
        return true;
    }
    let mut count = 0usize;
    for segment in tok.split('/') {
        if !segment.is_empty() {
            count += 1;
        }
    }
    count > 5
}

fn process_structured_token(raw_tok: &str, out: &mut Vec<String>) {
    let trimmed = trim_token_end(raw_tok);
    if trimmed.len() < 2 || is_timestamp_like(trimmed) {
        return;
    }
    let tok = strip_line_suffix(trimmed);
    if tok.len() < 2 || is_timestamp_like(tok) || is_version_like(tok) {
        return;
    }
    let has_qualified = tok.contains("::") || tok.contains('.') || tok.contains('/');
    if !has_qualified {
        return;
    }
    if !tok.bytes().any(|b| b.is_ascii_alphabetic()) {
        return;
    }
    if tok.contains("://") {
        return;
    }
    let has_slash = tok.contains('/');
    if has_slash && is_hard_noise_path(tok) {
        return;
    }
    let (terminal, sep) = extract_terminal(tok);
    if let Some(t) = terminal {
        if is_valid_ident_key(&t) && !is_timestamp_like(&t) && !is_version_like(&t) {
            out.push(t);
        }
    }
    let include_full = !has_slash || !is_noisy_full_path(tok);
    if include_full {
        if let Some(q) = qualified_within_limit(tok, sep) {
            if is_valid_ident_key(&q) && !is_timestamp_like(&q) && !is_version_like(&q) {
                out.push(q);
            }
        }
    }
}

fn collect_structured_idents(raw: &str, out: &mut Vec<String>) {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if is_structured_byte(bytes[i]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_structured_byte(bytes[i]) {
                i += 1;
            }
            let slice = &raw[start..i];
            process_structured_token(slice, out);
        } else {
            i += 1;
        }
    }
}

/// Mechanically extracted identifier keys from one state text, in first-appearance order.
///
/// Upstream `Babelea/src/repack.rs::extract_keys` rule: for each identifier run
/// (`[A-Za-z_][A-Za-z0-9_]*`) emit the whole identifier unless it is a keyword or shorter than
/// three characters without a digit (error codes such as `E0382` qualify via the digit rule), its
/// lowercase form when it differs, then every `split_identifier` part of length >= 3 (keywords
/// excluded) in original and lowercase form.
fn collect_plain_identifiers(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let chars: Vec<char> = raw.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if !is_ident_start(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && is_ident_char(chars[i]) {
            i += 1;
        }
        let ident: String = chars[start..i].iter().collect();
        if ident.len() > MAX_IDENT_KEY_BYTES || KEYWORDS.contains(&ident.as_str()) {
            continue;
        }
        let has_digit = ident.chars().any(|c| c.is_ascii_digit());
        if ident.len() >= 3 || has_digit {
            push_key(&mut out, &mut seen, &ident);
            let lower = ident.to_lowercase();
            if lower != ident {
                push_key(&mut out, &mut seen, &lower);
            }
        }
        for part in split_identifier(&ident) {
            if part.len() < 3 || KEYWORDS.contains(&part.as_str()) {
                continue;
            }
            push_key(&mut out, &mut seen, &part);
            let lower = part.to_lowercase();
            if lower != part {
                push_key(&mut out, &mut seen, &lower);
            }
        }
    }
    out
}

pub fn extract_ident_keys(raw_error_or_context: &str) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    if raw_error_or_context.is_empty() {
        return keys;
    }

    // Tier 1: highest specificity error/status codes.
    collect_e_codes(raw_error_or_context, &mut keys);
    if keys.len() < MAX_IDENT_KEYS {
        collect_sqlstate_codes(raw_error_or_context, &mut keys);
    }
    if keys.len() < MAX_IDENT_KEYS {
        collect_cve_codes(raw_error_or_context, &mut keys);
    }
    if keys.len() < MAX_IDENT_KEYS {
        collect_http_codes(raw_error_or_context, &mut keys);
    }
    if keys.len() >= MAX_IDENT_KEYS {
        return keys;
    }

    // Tier 2: backtick identifiers, then structured path/qualified symbols.
    let mut tier2: Vec<String> = Vec::new();
    collect_backtick_idents(raw_error_or_context, &mut tier2);
    collect_structured_idents(raw_error_or_context, &mut tier2);
    for key in tier2 {
        push_unique(&mut keys, &key);
        if keys.len() >= MAX_IDENT_KEYS {
            return keys;
        }
    }

    // Tier 3: ASCII snake_case / SCREAMING_SNAKE / CamelCase identifiers.
    for key in collect_plain_identifiers(raw_error_or_context) {
        push_unique(&mut keys, &key);
        if keys.len() >= MAX_IDENT_KEYS {
            break;
        }
    }
    keys
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].trim_end().to_string()
}

fn split_atomic_clauses(text: &str) -> Vec<String> {
    let mut clauses = Vec::new();
    let mut start = 0usize;
    let mut iter = text.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        let split_len = match ch {
            '\n' | '。' | '、' | '|' => ch.len_utf8(),
            '.' | ';' => {
                if let Some(&(_, next_ch)) = iter.peek() {
                    if next_ch.is_whitespace() {
                        ch.len_utf8()
                    } else {
                        0
                    }
                } else {
                    0
                }
            }
            _ => 0,
        };
        if split_len > 0 {
            let clause = text[start..idx].trim();
            if !clause.is_empty() {
                clauses.push(clause.to_string());
            }
            start = idx + split_len;
        }
    }
    if start <= text.len() {
        let clause = text[start..].trim();
        if !clause.is_empty() {
            clauses.push(clause.to_string());
        }
    }
    clauses
}

fn add_units_from_text(text: &str, units: &mut Vec<String>, seen: &mut HashSet<String>) {
    for unit in extract_content_units(text) {
        let norm = unit.trim().to_lowercase();
        if norm.is_empty() {
            continue;
        }
        if seen.insert(norm.clone()) {
            units.push(norm);
        }
    }
}

pub fn extract_missing_spec_texts(
    query: &str,
    active_intentions: &[String],
    assertion_or_error: &str,
    l1_covered_texts: &[String],
) -> Vec<String> {
    let mut req_units: Vec<String> = Vec::new();
    let mut req_seen: HashSet<String> = HashSet::new();
    add_units_from_text(query, &mut req_units, &mut req_seen);
    for intention in active_intentions {
        add_units_from_text(intention, &mut req_units, &mut req_seen);
    }
    add_units_from_text(assertion_or_error, &mut req_units, &mut req_seen);

    let mut have_units: HashSet<String> = HashSet::new();
    for covered in l1_covered_texts {
        for unit in extract_content_units(covered) {
            let norm = unit.trim().to_lowercase();
            if !norm.is_empty() {
                have_units.insert(norm);
            }
        }
    }

    let missing_units: Vec<String> = req_units
        .into_iter()
        .filter(|unit| !have_units.contains(unit))
        .collect();
    if missing_units.is_empty() {
        return Vec::new();
    }

    let mut sources: Vec<&str> = Vec::new();
    if !query.is_empty() {
        sources.push(query);
    }
    for intention in active_intentions {
        if !intention.is_empty() {
            sources.push(intention.as_str());
        }
    }
    if !assertion_or_error.is_empty() {
        sources.push(assertion_or_error);
    }

    let mut candidates: Vec<(usize, usize, String)> = Vec::new();
    let mut order = 0usize;
    for source in sources {
        for clause in split_atomic_clauses(source) {
            let truncated = truncate_utf8(&clause, MAX_SPEC_TEXT_BYTES);
            if truncated.len() < 2 {
                continue;
            }
            let lower = truncated.to_lowercase();
            let mut hits = 0usize;
            for unit in &missing_units {
                if !unit.is_empty() && lower.contains(unit.as_str()) {
                    hits += 1;
                }
            }
            if hits == 0 {
                continue;
            }
            if candidates.iter().any(|(_, _, existing)| existing == &truncated) {
                continue;
            }
            candidates.push((hits, order, truncated));
            order += 1;
        }
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.truncate(MAX_SPEC_TEXTS);
    candidates.into_iter().map(|(_, _, text)| text).collect()
}

#[derive(Clone, Debug)]
pub struct RepackConfig {
    pub anchor_cov_thresh: f32,
    pub rep_penalty_thresh: f32,
    pub stage_cos_thresh: f32,
    pub max_retries_per_query: usize,
}

impl Default for RepackConfig {
    fn default() -> Self {
        Self {
            anchor_cov_thresh: DEFAULT_ANCHOR_COV_THRESHOLD,
            rep_penalty_thresh: DEFAULT_REP_PENALTY_THRESHOLD,
            stage_cos_thresh: DEFAULT_STAGE_COS_THRESHOLD,
            max_retries_per_query: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RepackController {
    pub config: RepackConfig,
    prev_slow_regs: Option<Vec<f32>>,
}

impl RepackController {
    pub fn new(config: RepackConfig) -> Self {
        Self {
            config,
            prev_slow_regs: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn detect_on_error(
        &self,
        external_error: Option<&str>,
        anchor_coverage: f32,
        rep_penalty: f32,
        query: &str,
        active_intentions: &[String],
        l1_covered_texts: &[String],
        retries_used: usize,
    ) -> Option<RepackPayload> {
        if retries_used >= self.config.max_retries_per_query {
            return None;
        }
        let error_text = external_error.unwrap_or("");
        let has_external_error = !error_text.trim().is_empty();
        let low_anchor = anchor_coverage < self.config.anchor_cov_thresh;
        let high_rep_penalty = rep_penalty > self.config.rep_penalty_thresh;
        if !has_external_error && !low_anchor && !high_rep_penalty {
            return None;
        }
        let context = if has_external_error { error_text } else { query };
        let ident_keys = extract_ident_keys(context);
        let spec_texts =
            extract_missing_spec_texts(query, active_intentions, error_text, l1_covered_texts);
        Some(RepackPayload {
            event: RepackEvent::OnError,
            ident_keys,
            spec_texts,
        })
    }

    pub fn detect_stage_boundary(
        &mut self,
        explicit_stage_changed: bool,
        current_slow_regs: &[f32],
        query: &str,
        active_intentions: &[String],
        l1_covered_texts: &[String],
    ) -> Option<RepackPayload> {
        let cosine_shift = match self.prev_slow_regs.as_deref() {
            Some(prev) => {
                let cos = Self::slow_register_cosine(prev, current_slow_regs);
                cos < self.config.stage_cos_thresh
            }
            None => false,
        };
        self.prev_slow_regs = Some(current_slow_regs.to_vec());
        if !explicit_stage_changed && !cosine_shift {
            return None;
        }
        let ident_keys = extract_ident_keys(query);
        let spec_texts = extract_missing_spec_texts(query, active_intentions, "", l1_covered_texts);
        Some(RepackPayload {
            event: RepackEvent::StageBoundary,
            ident_keys,
            spec_texts,
        })
    }

    pub fn slow_register_cosine(a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        let mut dot = 0.0f64;
        let mut norm_a = 0.0f64;
        let mut norm_b = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            norm_a += xf * xf;
            norm_b += yf * yf;
        }
        if !dot.is_finite() || !norm_a.is_finite() || !norm_b.is_finite() {
            return 0.0;
        }
        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom <= 0.0 || !denom.is_finite() {
            return 0.0;
        }
        let cos = (dot / denom) as f32;
        cos.clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net_proto::RepackEvent;

    #[test]
    fn ident_keys_prioritize_error_codes_and_strip_log_noise() {
        let log = r#"2024-05-12T08:13:45.123Z WARN rustc: error[E0412]: cannot find type `WidgetConfig` in `crate::config::loader`
   --> /home/user/workspace/app/src/main.rs:42:13
2024-05-12T08:13:45.456Z ERROR sqlx: SQLSTATE 42P01 missing relation public.orders
    at /usr/lib/rustlib/src/rust/library/std/src/rt.rs:12:5
HTTP_503 upstream unavailable while loading CVE-2024-12345 config_loader::Settings
"#;
        let keys = extract_ident_keys(log);
        assert!(keys.len() <= MAX_IDENT_KEYS);
        assert_eq!(keys.first().map(String::as_str), Some("E0412"));
        assert!(keys.iter().any(|k| k == "WidgetConfig"));
        assert!(keys
            .iter()
            .all(|k| k.len() >= 2 && k.len() <= MAX_IDENT_KEY_BYTES));
        for key in &keys {
            assert!(!key.contains("2024-05-12T08"));
            assert!(!key.contains('\n'));
            assert!(!key.contains(' '));
            assert!(!key.contains("/usr/lib"));
        }
        assert!(keys.len() < log.len());
        assert!(!keys.iter().any(|k| k == log));
    }

    #[test]
    fn missing_spec_texts_excludes_l1_covered_and_limits_size() {
        let query = "quantum_flux documented. delta_protocol validation.";
        let l1 = vec!["quantum_flux documented".to_string()];
        let texts = extract_missing_spec_texts(query, &[], "", &l1);
        assert!(texts.iter().any(|t| t.contains("delta_protocol")));
        assert!(!texts.iter().any(|t| t.contains("quantum_flux")));
        assert!(texts.len() <= MAX_SPEC_TEXTS);
        for text in &texts {
            assert!(text.len() >= 2 && text.len() <= MAX_SPEC_TEXT_BYTES);
            assert!(std::str::from_utf8(text.as_bytes()).is_ok());
        }

        let long_query = format!("delta_protocol {}", "検証".repeat(80));
        let truncated = extract_missing_spec_texts(&long_query, &[], "", &[]);
        assert!(!truncated.is_empty());
        for text in truncated {
            assert!(text.len() >= 2 && text.len() <= MAX_SPEC_TEXT_BYTES);
            assert!(std::str::from_utf8(text.as_bytes()).is_ok());
        }

        let mut many_parts = Vec::new();
        for idx in 0..12 {
            many_parts.push(format!("missing_term_{:02} spec", idx));
        }
        let many_query = many_parts.join(". ");
        let many = extract_missing_spec_texts(&many_query, &[], "", &[]);
        assert!(many.len() <= MAX_SPEC_TEXTS);
    }

    #[test]
    fn detect_on_error_respects_retry_cap() {
        let controller = RepackController::new(RepackConfig::default());
        let blocked = controller.detect_on_error(
            Some("error[E0412]: cannot find type `WidgetConfig`"),
            0.10,
            0.10,
            "fix the build error `WidgetConfig`",
            &[],
            &[],
            1,
        );
        assert!(blocked.is_none());

        let allowed = controller.detect_on_error(
            Some("error[E0412]: cannot find type `WidgetConfig`"),
            0.10,
            0.10,
            "fix the build error `WidgetConfig`",
            &[],
            &[],
            0,
        );
        let payload = allowed.expect("first OnError attempt should trigger");
        assert_eq!(payload.event, RepackEvent::OnError);
        assert_eq!(
            payload.ident_keys.first().map(String::as_str),
            Some("E0412")
        );

        let below_thresholds = controller.detect_on_error(
            None,
            0.90,
            0.10,
            "healthy response",
            &[],
            &[],
            0,
        );
        assert!(below_thresholds.is_none());
    }

    #[test]
    fn detect_stage_boundary_uses_slow_register_cosine() {
        let config = RepackConfig::default();
        let mut controller = RepackController::new(config.clone());
        let prev = vec![1.0, 0.0, 0.0, 0.0];
        let shifted = vec![0.0, 1.0, 0.0, 0.0];
        let stable = vec![0.0, 1.0, 0.001, 0.0];

        assert!(
            RepackController::slow_register_cosine(&prev, &shifted)
                < DEFAULT_STAGE_COS_THRESHOLD
        );
        assert!(RepackController::slow_register_cosine(&shifted, &stable) > 0.9);
        assert!(controller
            .detect_stage_boundary(false, &prev, "first stage query", &[], &[])
            .is_none());

        let boundary = controller.detect_stage_boundary(false, &shifted, "second stage query", &[], &[]);
        let payload = boundary.expect("cosine shift below threshold should trigger");
        assert_eq!(payload.event, RepackEvent::StageBoundary);

        let no_shift = controller.detect_stage_boundary(false, &stable, "second stage query", &[], &[]);
        assert!(no_shift.is_none());

        let mut explicit_controller = RepackController::new(config);
        let explicit = explicit_controller.detect_stage_boundary(
            true,
            &prev,
            "explicit stage transition",
            &[],
            &[],
        );
        let explicit_payload = explicit.expect("explicit stage change should trigger");
        assert_eq!(explicit_payload.event, RepackEvent::StageBoundary);
    }
}
