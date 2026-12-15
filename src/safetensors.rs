//! Zero-dependency `.safetensors` parser & IEEE-754 FP16/BF16 codec supporting `F32`, `F16`
//! (with x86_64 `F16C` SIMD conversion and compact `u16` retention), `BF16` tensors, and the
//! integer buffers (`I8`/`I16`/`I32`/`I64`/`U8`/`U16`/`U32`/`U64`) used by sparse gate networks.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageDtype {
    F32,
    F16,
    BF16,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

impl StorageDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::U8 => "U8",
            Self::U16 => "U16",
            Self::U32 => "U32",
            Self::U64 => "U64",
        }
    }

    pub fn byte_width(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I64 | Self::U64 => 8,
            Self::I8 | Self::U8 => 1,
        }
    }

    /// `true` for the IEEE-754 dtypes decoded eagerly into `TensorData::data: Vec<f32>`.
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// `true` for the little-endian integer buffers retained verbatim in `TensorData::raw_bytes`.
    pub fn is_integer(self) -> bool {
        !self.is_float()
    }

    pub fn from_str_lossless(s: &str) -> Option<Self> {
        Some(match s {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I8" => Self::I8,
            "I16" => Self::I16,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "U8" => Self::U8,
            "U16" => Self::U16,
            "U32" => Self::U32,
            "U64" => Self::U64,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TensorData {
    pub dtype: StorageDtype,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    /// Retained raw IEEE-754 binary16 words when the on-disk tensor was `F16`, enabling
    /// half-bandwidth in-memory `F16C + AVX2` matrix-vector execution without re-quantizing.
    pub raw_f16: Option<Vec<u16>>,
    /// Verbatim little-endian payload for integer dtype tensors (`data` then stays empty).
    pub raw_bytes: Option<Vec<u8>>,
}

impl TensorData {
    /// Element count of the tensor, taken from its declared shape so that integer buffers
    /// (which never materialize a `data: Vec<f32>`) still contribute to `total_params()`.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug)]
pub struct SafeTensors {
    pub tensors: HashMap<String, TensorData>,
    pub file_bytes: usize,
}

impl SafeTensors {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("safetensors file too short (< 8 bytes)".into());
        }
        let header_len = u64::from_le_bytes(
            bytes[0..8]
                .try_into()
                .map_err(|_| "invalid header length")?,
        ) as usize;
        let body_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "header length overflow".to_string())?;
        if bytes.len() < body_offset {
            return Err("safetensors truncated inside header".into());
        }
        let header_str = std::str::from_utf8(&bytes[8..body_offset])
            .map_err(|e| format!("invalid UTF-8 header: {e}"))?;
        let entries = parse_safetensors_header(header_str)?;
        let body = &bytes[body_offset..];

        let mut tensors = HashMap::with_capacity(entries.len());
        for (name, meta) in entries {
            if meta.end > body.len() || meta.start > meta.end {
                return Err(format!("invalid data_offsets for tensor {name}"));
            }
            let raw = &body[meta.start..meta.end];
            let expected_elems: usize = meta.shape.iter().product();
            let mut raw_bytes: Option<Vec<u8>> = None;
            let (dtype, data, raw_f16) = match meta.dtype.as_str() {
                "F32" => {
                    if raw.len() != expected_elems * 4 {
                        return Err(format!(
                            "tensor {name} byte size mismatch: got {}, expected {}",
                            raw.len(),
                            expected_elems * 4
                        ));
                    }
                    let f32s = raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    (StorageDtype::F32, f32s, None)
                }
                "F16" => {
                    if raw.len() != expected_elems * 2 {
                        return Err(format!(
                            "tensor {name} F16 byte size mismatch: got {}, expected {}",
                            raw.len(),
                            expected_elems * 2
                        ));
                    }
                    let u16s: Vec<u16> = raw
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    let f32s = f16_slice_to_f32(&u16s);
                    (StorageDtype::F16, f32s, Some(u16s))
                }
                "BF16" => {
                    if raw.len() != expected_elems * 2 {
                        return Err(format!(
                            "tensor {name} BF16 byte size mismatch: got {}, expected {}",
                            raw.len(),
                            expected_elems * 2
                        ));
                    }
                    let f32s = raw
                        .chunks_exact(2)
                        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect();
                    (StorageDtype::BF16, f32s, None)
                }
                other => {
                    let int_dtype = StorageDtype::from_str_lossless(other)
                        .filter(|d| d.is_integer())
                        .ok_or_else(|| format!("unsupported dtype {other} for tensor {name}"))?;
                    let width = int_dtype.byte_width();
                    if raw.len() != expected_elems * width {
                        return Err(format!(
                            "tensor {name} {} byte size mismatch: got {}, expected {}",
                            other,
                            raw.len(),
                            expected_elems * width
                        ));
                    }
                    raw_bytes = Some(raw.to_vec());
                    (int_dtype, Vec::new(), None)
                }
            };
            tensors.insert(
                name,
                TensorData {
                    dtype,
                    shape: meta.shape,
                    data,
                    raw_f16,
                    raw_bytes,
                },
            );
        }
        Ok(Self {
            tensors,
            file_bytes: bytes.len(),
        })
    }

    pub fn require(&self, name: &str, expected_shape: &[usize]) -> Result<&[f32], String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if t.shape != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                t.shape, expected_shape
            ));
        }
        Ok(&t.data)
    }

    /// `true` when at least one tensor name starts with `prefix` (e.g. `"tts."` / `"model."`).
    pub fn has_prefix(&self, prefix: &str) -> bool {
        self.tensors.keys().any(|k| k.starts_with(prefix))
    }

    /// Returns the decoded `F32` view of a float tensor, validating dtype and declared shape.
    pub fn require_f32(&self, name: &str, expected_shape: &[usize]) -> Result<&[f32], String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if !t.dtype.is_float() {
            return Err(format!(
                "tensor '{name}' dtype mismatch: got {}, expected a float dtype",
                t.dtype.as_str()
            ));
        }
        self.require(name, expected_shape)
    }

    /// Fetches an integer tensor's verbatim little-endian payload and validates shape + dtype.
    fn require_int_raw(
        &self,
        name: &str,
        expected_shape: &[usize],
        want: StorageDtype,
    ) -> Result<&[u8], String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if t.shape != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                t.shape, expected_shape
            ));
        }
        if t.dtype != want {
            return Err(format!(
                "tensor '{name}' dtype mismatch: got {}, expected {}",
                t.dtype.as_str(),
                want.as_str()
            ));
        }
        let raw = t
            .raw_bytes
            .as_deref()
            .ok_or_else(|| format!("tensor '{name}' has no integer payload"))?;
        let expected_bytes: usize = expected_shape.iter().product::<usize>() * want.byte_width();
        if raw.len() != expected_bytes {
            return Err(format!(
                "tensor '{name}' payload size mismatch: got {}, expected {expected_bytes}",
                raw.len()
            ));
        }
        Ok(raw)
    }

    /// Decodes an `I8` buffer (`gate_sign` in WSP-JA sparse threshold networks).
    pub fn require_i8(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<i8>, String> {
        let raw = self.require_int_raw(name, expected_shape, StorageDtype::I8)?;
        Ok(raw.iter().map(|&b| b as i8).collect())
    }

    /// Decodes an `I16` buffer (`gate_target`).
    pub fn require_i16(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<i16>, String> {
        let raw = self.require_int_raw(name, expected_shape, StorageDtype::I16)?;
        Ok(raw
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    /// Decodes an `I32` buffer (`gate_ptr`, `gate_col`, `phone_position`, `context_pairs`).
    pub fn require_i32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<i32>, String> {
        let raw = self.require_int_raw(name, expected_shape, StorageDtype::I32)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Returns the original `F16` (`u16`) slice if `name` was stored on disk as `F16`.
    pub fn get_raw_f16(&self, name: &str, expected_shape: &[usize]) -> Result<Option<&[u16]>, String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if t.shape != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                t.shape, expected_shape
            ));
        }
        Ok(t.raw_f16.as_deref())
    }

    pub fn total_params(&self) -> usize {
        self.tensors.values().map(|t| t.numel()).sum()
    }

    /// Counts `(F32, F16, BF16)` float tensors; integer buffers are counted separately by
    /// [`Self::integer_tensor_count`] so the `v0.8.0` tuple contract stays stable.
    pub fn dtype_counts(&self) -> (usize, usize, usize) {
        let mut n_f32 = 0usize;
        let mut n_f16 = 0usize;
        let mut n_bf16 = 0usize;
        for t in self.tensors.values() {
            match t.dtype {
                StorageDtype::F32 => n_f32 += 1,
                StorageDtype::F16 => n_f16 += 1,
                StorageDtype::BF16 => n_bf16 += 1,
                _ => {}
            }
        }
        (n_f32, n_f16, n_bf16)
    }

    /// Number of integer (`I8`/`I16`/`I32`/`I64`/`U8`/`U16`/`U32`/`U64`) tensors.
    pub fn integer_tensor_count(&self) -> usize {
        self.tensors
            .values()
            .filter(|t| t.dtype.is_integer())
            .count()
    }

    pub fn dtype_summary(&self) -> String {
        let (n32, n16, nbf) = self.dtype_counts();
        let mut parts = Vec::new();
        if n16 > 0 {
            parts.push(format!("F16={n16}"));
        }
        if nbf > 0 {
            parts.push(format!("BF16={nbf}"));
        }
        if n32 > 0 {
            parts.push(format!("F32={n32}"));
        }
        for dt in [
            StorageDtype::I8,
            StorageDtype::I16,
            StorageDtype::I32,
            StorageDtype::I64,
            StorageDtype::U8,
            StorageDtype::U16,
            StorageDtype::U32,
            StorageDtype::U64,
        ] {
            let n = self.tensors.values().filter(|t| t.dtype == dt).count();
            if n > 0 {
                parts.push(format!("{}={n}", dt.as_str()));
            }
        }
        parts.join(", ")
    }
}

#[derive(Debug)]
struct RawMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127u32 - 14;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

/// IEEE-754 round-to-nearest-even `f32 -> f16` (`u16`) conversion.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }

    let unbias = exp - 127 + 15;
    if unbias >= 0x1f {
        return sign | 0x7c00;
    }
    if unbias <= 0 {
        if unbias < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - unbias) as u32;
        let half_mant = (full_mant >> shift) as u16;
        let round_bit = (full_mant >> (shift - 1)) & 1;
        let sticky = full_mant & ((1u32 << (shift - 1)) - 1);
        let add = if round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0) {
            1u16
        } else {
            0u16
        };
        return sign | (half_mant + add);
    }

    let half_exp = (unbias as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let round_bit = (mant >> 12) & 1;
    let sticky = mant & 0x0fff;
    let add = if round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0) {
        1u16
    } else {
        0u16
    };
    sign.wrapping_add(half_exp + half_mant + add)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c", enable = "avx")]
unsafe fn f16_slice_to_f32_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let simd_end = (n / 8) * 8;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < simd_end {
        let vh = _mm_loadu_si128(sp.add(i) as *const __m128i);
        let vf = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dp.add(i), vf);
        i += 8;
    }
    while i < n {
        *dp.add(i) = f16_to_f32(*sp.add(i));
        i += 1;
    }
}

pub fn f16_slice_to_f32(src: &[u16]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("avx") {
        unsafe { f16_slice_to_f32_f16c(src, &mut out) };
        return out;
    }
    for (d, &s) in out.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(s);
    }
    out
}

pub fn f32_slice_to_f16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_f16(v)).collect()
}

fn parse_safetensors_header(s: &str) -> Result<Vec<(String, RawMeta)>, String> {
    let bytes = s.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if i >= bytes.len() || bytes[i] != b'{' {
        return Err("expected '{' at start of safetensors header".into());
    }
    i += 1;
    let mut out = Vec::new();
    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() {
            return Err("unexpected EOF in safetensors header".into());
        }
        if bytes[i] == b'}' {
            break;
        }
        let (key, next_i) = parse_str(bytes, i)?;
        i = skip_ws(bytes, next_i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err(format!("expected ':' after key {key}"));
        }
        i = skip_ws(bytes, i + 1);
        if key == "__metadata__" {
            i = skip_json_value(bytes, i)?;
        } else {
            let (meta, next_m) = parse_tensor_meta(bytes, i)?;
            out.push((key, meta));
            i = next_m;
        }
        i = skip_ws(bytes, i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        }
    }
    Ok(out)
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_str(b: &[u8], mut i: usize) -> Result<(String, usize), String> {
    if i >= b.len() || b[i] != b'"' {
        return Err("expected '\"'".into());
    }
    i += 1;
    let mut s = String::new();
    while i < b.len() {
        match b[i] {
            b'"' => return Ok((s, i + 1)),
            b'\\' => {
                i += 1;
                if i >= b.len() {
                    return Err("unterminated escape".into());
                }
                match b[i] {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    other => s.push(other as char),
                }
                i += 1;
            }
            _ => {
                let start = i;
                i += 1;
                while i < b.len() && b[i] != b'"' && b[i] != b'\\' {
                    i += 1;
                }
                let chunk = std::str::from_utf8(&b[start..i]).map_err(|e| e.to_string())?;
                s.push_str(chunk);
            }
        }
    }
    Err("unterminated string".into())
}

fn parse_usize(b: &[u8], mut i: usize) -> Result<(usize, usize), String> {
    i = skip_ws(b, i);
    let start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if start == i {
        return Err("expected integer".into());
    }
    let val = std::str::from_utf8(&b[start..i])
        .map_err(|e| e.to_string())?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    Ok((val, i))
}

fn parse_usize_array(b: &[u8], mut i: usize) -> Result<(Vec<usize>, usize), String> {
    i = skip_ws(b, i);
    if i >= b.len() || b[i] != b'[' {
        return Err("expected '['".into());
    }
    i += 1;
    let mut arr = Vec::new();
    loop {
        i = skip_ws(b, i);
        if i >= b.len() {
            return Err("unterminated array".into());
        }
        if b[i] == b']' {
            return Ok((arr, i + 1));
        }
        let (v, next_i) = parse_usize(b, i)?;
        arr.push(v);
        i = skip_ws(b, next_i);
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
}

fn skip_json_value(b: &[u8], mut i: usize) -> Result<usize, String> {
    i = skip_ws(b, i);
    if i >= b.len() {
        return Err("unexpected EOF skipping value".into());
    }
    match b[i] {
        b'"' => Ok(parse_str(b, i)?.1),
        b'{' | b'[' => {
            let open = b[i];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                if b[i] == b'"' {
                    i = parse_str(b, i)?.1;
                    continue;
                }
                if b[i] == open {
                    depth += 1;
                } else if b[i] == close {
                    depth -= 1;
                }
                i += 1;
            }
            Ok(i)
        }
        _ => {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            Ok(i)
        }
    }
}

fn parse_tensor_meta(b: &[u8], mut i: usize) -> Result<(RawMeta, usize), String> {
    if i >= b.len() || b[i] != b'{' {
        return Err("expected '{' in tensor meta".into());
    }
    i += 1;
    let mut dtype = None;
    let mut shape = None;
    let mut offsets = None;
    loop {
        i = skip_ws(b, i);
        if i >= b.len() {
            return Err("unexpected EOF in tensor meta".into());
        }
        if b[i] == b'}' {
            i += 1;
            break;
        }
        let (field, next_i) = parse_str(b, i)?;
        i = skip_ws(b, next_i);
        if i >= b.len() || b[i] != b':' {
            return Err("expected ':' in tensor meta".into());
        }
        i = skip_ws(b, i + 1);
        match field.as_str() {
            "dtype" => {
                let (s, ni) = parse_str(b, i)?;
                dtype = Some(s);
                i = ni;
            }
            "shape" => {
                let (arr, ni) = parse_usize_array(b, i)?;
                shape = Some(arr);
                i = ni;
            }
            "data_offsets" => {
                let (arr, ni) = parse_usize_array(b, i)?;
                if arr.len() != 2 {
                    return Err("data_offsets must have 2 elements".into());
                }
                offsets = Some((arr[0], arr[1]));
                i = ni;
            }
            _ => {
                i = skip_json_value(b, i)?;
            }
        }
        i = skip_ws(b, i);
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
    let (start, end) = offsets.ok_or_else(|| "missing data_offsets".to_string())?;
    Ok((
        RawMeta {
            dtype: dtype.ok_or_else(|| "missing dtype".to_string())?,
            shape: shape.ok_or_else(|| "missing shape".to_string())?,
            start,
            end,
        },
        i,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_and_bf16_safetensors_and_codec_roundtrip() {
        let vals = [0.0f32, -0.0, 1.0, -1.5, 0.00012, 65504.0, -42.25, 1e-6];
        let u16s = f32_slice_to_f16(&vals);
        let rec = f16_slice_to_f32(&u16s);
        for (&orig, &got) in vals.iter().zip(rec.iter()) {
            let tol = orig.abs() * 2e-3 + 1e-6;
            assert!((orig - got).abs() <= tol, "orig={orig} got={got}");
        }

        let header = r#"{"h":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        for v in [1.5f32, -2.0, 0.25, 8.0] {
            buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        for v in [3.0f32, -4.5f32] {
            let bf = (v.to_bits() >> 16) as u16;
            buf.extend_from_slice(&bf.to_le_bytes());
        }
        let st = SafeTensors::from_bytes(&buf).unwrap();
        assert_eq!(st.require("h", &[2, 2]).unwrap(), &[1.5, -2.0, 0.25, 8.0]);
        assert!(st.get_raw_f16("h", &[2, 2]).unwrap().is_some());
        assert_eq!(st.require("b", &[2]).unwrap(), &[3.0, -4.5]);
        assert_eq!(st.dtype_counts(), (0, 1, 1));
    }

    /// Builds a minimal safetensors container: header + one payload per entry.
    fn build_container(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut offset = 0usize;
        let mut meta = Vec::new();
        for (name, dtype, shape, payload) in entries {
            let shape_json = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            meta.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_json}],\"data_offsets\":[{offset},{}]}}",
                offset + payload.len()
            ));
            offset += payload.len();
        }
        let header = format!("{{{}}}", meta.join(","));
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        for (_, _, _, payload) in entries {
            buf.extend_from_slice(payload);
        }
        buf
    }

    #[test]
    fn test_integer_dtype_safetensors_roundtrip() {
        let i32s: Vec<u8> = [0i32, 7, -9, 2_000_000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let i8s: Vec<u8> = vec![0u8, 1, 0x7f, 0x80, 0xff];
        let i16s: Vec<u8> = [(-1i16), 300, (-32768), 32767]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f32s: Vec<u8> = [1.5f32, -0.25].iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = build_container(&[
            ("gate_col", "I32", &[2, 2], &i32s),
            ("gate_sign", "I8", &[5], &i8s),
            ("gate_target", "I16", &[2, 2], &i16s),
            ("pdf_gv", "F32", &[2], &f32s),
        ]);
        let st = SafeTensors::from_bytes(&buf).unwrap();

        assert_eq!(
            st.require_i32("gate_col", &[2, 2]).unwrap(),
            vec![0, 7, -9, 2_000_000]
        );
        assert_eq!(
            st.require_i8("gate_sign", &[5]).unwrap(),
            vec![0, 1, 127, -128, -1]
        );
        assert_eq!(
            st.require_i16("gate_target", &[2, 2]).unwrap(),
            vec![-1, 300, -32768, 32767]
        );
        assert_eq!(st.require_f32("pdf_gv", &[2]).unwrap(), &[1.5, -0.25]);

        // Integer payloads never materialize `data`, yet `numel()` follows the declared shape so
        // aggregate parameter accounting stays exact.
        assert!(st.tensors["gate_col"].data.is_empty());
        assert!(st.tensors["gate_col"].raw_bytes.is_some());
        assert_eq!(st.tensors["gate_col"].numel(), 4);
        assert_eq!(st.tensors["gate_sign"].numel(), 5);
        assert_eq!(st.total_params(), 4 + 5 + 4 + 2);
        assert_eq!(st.dtype_counts(), (1, 0, 0));
        assert_eq!(st.integer_tensor_count(), 3);
        assert_eq!(StorageDtype::I8.as_str(), "I8");
        assert_eq!(StorageDtype::I8.byte_width(), 1);
        assert_eq!(StorageDtype::I16.byte_width(), 2);
        assert_eq!(StorageDtype::I32.byte_width(), 4);
        assert_eq!(StorageDtype::U64.byte_width(), 8);
        assert!(StorageDtype::U64.is_integer() && !StorageDtype::F16.is_integer());
        assert!(st.has_prefix("gate_"));
        assert!(!st.has_prefix("tts."));
        assert!(st.dtype_summary().contains("I8=1"));

        // Strict dtype/shape validation keeps caller bugs loud.
        assert!(st.require_i16("gate_target", &[4]).is_err());
        assert!(st.require_i8("gate_target", &[2, 2]).is_err());
        assert!(st.require_i32("gate_target", &[2, 2]).is_err());
        assert!(st.require_f32("gate_col", &[2, 2]).is_err());
        assert!(st.require_i32("missing", &[2, 2]).is_err());
    }
}
