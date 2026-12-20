mod json;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use self::json::parse_json_object;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I32,
    I64,
    U8,
}

impl DType {
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            "U8" => Ok(Self::U8),
            other => Err(format!("unsupported safetensors dtype: {}", other)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

pub struct SafeTensorsFile {
    pub tensors: BTreeMap<String, TensorInfo>,
    data_start: usize,
    raw: Vec<u8>,
}

impl SafeTensorsFile {
    pub fn from_bytes(raw: Vec<u8>) -> Result<Self, String> {
        if raw.len() < 8 {
            return Err("safetensors file shorter than 8-byte header length".to_string());
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > raw.len() {
            return Err("safetensors header length exceeds file size".to_string());
        }
        let header_str = std::str::from_utf8(&raw[8..8 + header_len])
            .map_err(|e| format!("invalid UTF-8 in safetensors header: {}", e))?;
        let parsed = parse_json_object(header_str)?;
        let mut tensors = BTreeMap::new();
        for (name, val) in parsed {
            if name == "__metadata__" {
                continue;
            }
            let obj = val.as_object().ok_or_else(|| format!("tensor {} not object", name))?;
            let dtype = DType::from_str(
                obj.get("dtype").and_then(|v| v.as_str()).ok_or("missing dtype")?,
            )?;
            let shape_arr = obj.get("shape").and_then(|v| v.as_array()).ok_or("missing shape")?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for item in shape_arr {
                shape.push(item.as_usize().ok_or("invalid shape dim")?);
            }
            let off_arr = obj
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or("missing data_offsets")?;
            if off_arr.len() != 2 {
                return Err(format!("tensor {} data_offsets must have len 2", name));
            }
            let start = off_arr[0].as_usize().ok_or("invalid start offset")?;
            let end = off_arr[1].as_usize().ok_or("invalid end offset")?;
            if end < start || 8 + header_len + end > raw.len() {
                return Err(format!("tensor {} data_offsets out of bounds", name));
            }
            tensors.insert(name.clone(), TensorInfo { name, dtype, shape, data_offsets: (start, end) });
        }

        Ok(Self { tensors, data_start: 8 + header_len, raw })
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        Self::from_bytes(raw)
    }

    pub fn tensor_as_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("tensor not found: {}", name))?;
        let slice = &self.raw[self.data_start + info.data_offsets.0..self.data_start + info.data_offsets.1];
        match info.dtype {
            DType::F32 => {
                if slice.len() % 4 != 0 {
                    return Err("F32 byte length not divisible by 4".to_string());
                }
                Ok(slice.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
            }
            DType::BF16 => {
                if slice.len() % 2 != 0 {
                    return Err("BF16 byte length not divisible by 2".to_string());
                }
                Ok(slice
                    .chunks_exact(2)
                    .map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16))
                    .collect())
            }
            DType::F16 => {
                if slice.len() % 2 != 0 {
                    return Err("F16 byte length not divisible by 2".to_string());
                }
                Ok(slice
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                    .collect())
            }
            ref other => Err(format!("cannot decode {:?} tensor {} as f32", other, name)),
        }
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h & 0x7C00) >> 10;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}
