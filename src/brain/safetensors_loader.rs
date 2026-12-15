//! Loads Hyperfield-exported `config.json` + `model-int8.safetensors` (or `model.safetensors`)
//! into a `YumonDecBrain<B>`, dequantizing grouped symmetric int8/int4 weights on load.

use anyhow::{Context, Result, bail};
use burn::prelude::*;
use burn::tensor::TensorData;
use burn_store::{ModuleSnapshot, TensorSnapshot};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::bpe::{BpeTokenizer, TokenizerKind};
use super::dca::DcaConfig;
use super::decoder_model::{AttnGate, MlpKind, YumonDecBrain, YumonDecBrainConfig};
use super::engram::{EngramConfig, SomKey};
use super::looped::LoopConfig;
use super::ngrammer::NgramConfig;
use super::samples::TrainingStage;

#[derive(Debug, Deserialize)]
struct QuantMeta {
    bits: u8,
    #[serde(rename = "groupSize")]
    group_size: usize,
}

#[derive(Debug, Deserialize)]
struct TensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Converts an IEEE-754 binary16 (f16) bit pattern to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normal f32
            let mut m = mant;
            let mut e: i32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf / NaN
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

fn read_f32_slice(bytes: &[u8], dtype: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            if bytes.len() % 4 != 0 {
                bail!("F32 tensor byte length {} not divisible by 4", bytes.len());
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "F16" => {
            if bytes.len() % 2 != 0 {
                bail!("F16 tensor byte length {} not divisible by 2", bytes.len());
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        other => bail!("unsupported safetensors dtype {other}"),
    }
}

fn dequantize_tensor(
    raw: &[u8],
    dtype: &str,
    shape: &[usize],
    scales_bytes: &[u8],
    scales_dtype: &str,
    bits: u8,
    group_size: usize,
) -> Result<Vec<f32>> {
    let numel: usize = shape.iter().product();
    let scales = read_f32_slice(scales_bytes, scales_dtype)?;
    let mut out = Vec::with_capacity(numel);
    match (bits, dtype) {
        (8, "I8") => {
            if raw.len() != numel {
                bail!("I8 tensor length {} != numel {}", raw.len(), numel);
            }
            for (i, &b) in raw.iter().enumerate() {
                let q = (b as i8) as f32;
                let s = scales[i / group_size];
                out.push(q * s);
            }
        }
        (4, "U8") => {
            if raw.len() * 2 != numel {
                bail!("U8 int4 tensor length {} * 2 != numel {}", raw.len(), numel);
            }
            for i in 0..numel {
                let byte = raw[i / 2];
                let nib = if i % 2 == 0 { byte & 0x0f } else { (byte >> 4) & 0x0f };
                // Sign-extend 4-bit two's complement
                let q = if nib >= 8 { (nib as i8 - 16) as f32 } else { nib as f32 };
                let s = scales[i / group_size];
                out.push(q * s);
            }
        }
        _ => bail!("unsupported quantized tensor bits={bits} dtype={dtype}"),
    }
    Ok(out)
}

fn parse_config_json(val: &Value) -> Result<YumonDecBrainConfig> {
    let m = val.get("model").unwrap_or(val);
    let vocab_size = m["vocab_size"].as_u64().context("missing vocab_size")? as usize;
    let embed_dim = m["embed_dim"].as_u64().context("missing embed_dim")? as usize;
    let n_layers = m["n_layers"].as_u64().context("missing n_layers")? as usize;
    let attn_heads = m["attn_heads"].as_u64().context("missing attn_heads")? as usize;
    let ff_dim = m["ff_dim"].as_u64().context("missing ff_dim")? as usize;
    let max_seq_len = m["max_seq_len"].as_u64().context("missing max_seq_len")? as usize;
    let token_embed_dim = m.get("token_embed_dim").and_then(|v| v.as_u64()).map(|v| v as usize);
    let tie_embeddings = m.get("tie_embeddings").and_then(|v| v.as_bool()).unwrap_or(false);

    let gated_attention = match m.get("gated_attention").and_then(|v| v.as_str()) {
        Some(s) => AttnGate::parse(s)?,
        None => AttnGate::None,
    };
    let mlp_kind = match m.get("mlp_kind").and_then(|v| v.as_str()) {
        Some(s) => MlpKind::parse(s)?,
        None => MlpKind::Swiglu,
    };
    let attention = match m.get("attention").and_then(|v| v.as_str()) {
        Some(s) => super::decoder_model::AttnKind::parse(s)?,
        None => super::decoder_model::AttnKind::Flash,
    };

    let ngram: Option<NgramConfig> = match m.get("ngram") {
        Some(v) if !v.is_null() => Some(serde_json::from_value(v.clone()).context("bad ngram config")?),
        _ => None,
    };

    let engram: Option<EngramConfig> = match m.get("engram") {
        Some(v) if !v.is_null() => {
            let layers: Vec<usize> = serde_json::from_value(v["layers"].clone()).context("bad engram.layers")?;
            let max_ngram = v["max_ngram"].as_u64().context("bad engram.max_ngram")? as usize;
            let heads = v["heads"].as_u64().context("bad engram.heads")? as usize;
            let head_dim = v["head_dim"].as_u64().context("bad engram.head_dim")? as usize;
            let table_rows = v["table_rows"].as_u64().context("bad engram.table_rows")? as usize;
            let kernel = v["kernel"].as_u64().context("bad engram.kernel")? as usize;
            let seed = v.get("seed").and_then(|s| s.as_u64()).unwrap_or(0);
            let som: Vec<SomKey> = match v.get("som") {
                Some(arr) if arr.is_array() => arr
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|item| SomKey {
                        order: item["order"].as_u64().unwrap_or(3) as usize,
                        coarsen: item.get("coarsen").and_then(|c| c.as_u64()).unwrap_or(1) as usize,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            Some(EngramConfig {
                layers,
                max_ngram,
                heads,
                head_dim,
                table_rows,
                kernel,
                seed,
                som,
            })
        }
        _ => None,
    };

    let looped: Option<LoopConfig> = match m.get("loop") {
        Some(v) if !v.is_null() => Some(serde_json::from_value(v.clone()).context("bad loop config")?),
        _ => None,
    };

    let dca: Option<DcaConfig> = match m.get("dca") {
        Some(v) if !v.is_null() => Some(serde_json::from_value(v.clone()).context("bad dca config")?),
        _ => None,
    };

    Ok(YumonDecBrainConfig::new(vocab_size, TrainingStage::Language)
        .with_dropout_rate(0.0)
        .with_embed_dim(embed_dim)
        .with_hidden_units(embed_dim)
        .with_n_layers(n_layers)
        .with_attn_heads(attn_heads)
        .with_ff_dim(ff_dim)
        .with_max_seq_len(max_seq_len)
        .with_tie_embeddings(tie_embeddings)
        .with_token_embed_dim(token_embed_dim)
        .with_ngram(ngram)
        .with_gated_attention(gated_attention)
        .with_mlp_kind(mlp_kind)
        .with_attention(attention)
        .with_engram(engram)
        .with_looped(looped)
        .with_dca(dca))
}

fn transpose_2d(values: Vec<f32>, rows: usize, cols: usize) -> (Vec<f32>, Vec<usize>) {
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = values[r * cols + c];
        }
    }
    (out, vec![cols, rows])
}

/// Maps a Hyperfield tensor name back to Burn's module path and whether it needs 2D transpose.
fn to_burn_path(
    hf_name: &str,
    ngram_layers: &[usize],
    engram_layers: &[usize],
    relu2: bool,
) -> Result<Option<(String, bool)>> {
    let parts: Vec<&str> = hf_name.split('.').collect();
    if parts.is_empty() {
        return Ok(None);
    }
    match parts[0] {
        "blocks" if parts.len() >= 3 => {
            let layer_idx = parts[1];
            let sub = parts[2];
            if sub == "gate" {
                let burn_path = format!("attn_gates.{layer_idx}.{}", parts[3..].join("."));
                let is_linear_w = hf_name.ends_with(".weight") && !hf_name.contains("norm");
                return Ok(Some((burn_path, is_linear_w)));
            }
            if sub == "mlp" && relu2 {
                let burn_path = format!("relu2_mlps.{layer_idx}.{}", parts[3..].join("."));
                let is_linear_w = hf_name.ends_with(".weight");
                return Ok(Some((burn_path, is_linear_w)));
            }
            let is_linear_w = hf_name.ends_with(".weight")
                && (parts.contains(&"q_proj")
                    || parts.contains(&"k_proj")
                    || parts.contains(&"v_proj")
                    || parts.contains(&"o_proj")
                    || parts.contains(&"gate_proj")
                    || parts.contains(&"up_proj")
                    || parts.contains(&"down_proj"));
            Ok(Some((hf_name.to_string(), is_linear_w)))
        }
        "ngram" if parts.len() >= 3 => {
            let layer_num: usize = parts[1].parse().with_context(|| format!("bad ngram layer in {hf_name}"))?;
            let idx = ngram_layers
                .iter()
                .position(|&l| l == layer_num)
                .with_context(|| format!("ngram layer {layer_num} not in config"))?;
            let rest = parts[2..].join(".");
            let burn_path = format!("ngram.{idx}.{rest}");
            let is_linear_w = hf_name.ends_with(".weight") && (rest.contains("proj") || rest.contains("out"));
            Ok(Some((burn_path, is_linear_w)))
        }
        "engram" if parts.len() >= 3 => {
            let layer_num: usize = parts[1].parse().with_context(|| format!("bad engram layer in {hf_name}"))?;
            let idx = engram_layers
                .iter()
                .position(|&l| l == layer_num)
                .with_context(|| format!("engram layer {layer_num} not in config"))?;
            let rest = parts[2..].join(".");
            let (mapped, is_linear_w) = match rest.as_str() {
                "multi_head_embedding.offsets" => return Ok(None),
                "multi_head_embedding.embedding.weight" => ("table.weight", false),
                "key_projs.0.weight" => ("key_proj.weight", true),
                "value_proj.weight" => ("value_proj.weight", true),
                "norm1.0.weight" => ("key_norm.weight", false),
                "norm2.0.weight" => ("query_norm.weight", false),
                "short_conv.norms.0.weight" => ("conv_norm.weight", false),
                "short_conv.conv.weight" => ("conv", true),
                other => bail!("unknown Engram safetensors key {other}"),
            };
            Ok(Some((format!("engram.{idx}.{mapped}"), is_linear_w)))
        }
        "embed_in" | "head_down" => {
            let is_linear_w = hf_name.ends_with(".weight");
            Ok(Some((hf_name.to_string(), is_linear_w)))
        }
        "embedding" | "norm" | "dca" => Ok(Some((hf_name.to_string(), false))),
        other => bail!("unknown safetensors prefix {other} in {hf_name}"),
    }
}

/// Loads a Hyperfield-exported checkpoint directory (`config.json`, `tokenizer.json`,
/// and `model-int8.safetensors` or `model.safetensors`) into a `YumonDecBrain<B>`.
pub fn load_safetensors<B: Backend>(
    directory: &Path,
    device: &B::Device,
) -> Result<(YumonDecBrain<B>, TokenizerKind, YumonDecBrainConfig)> {
    let cfg_str = std::fs::read_to_string(directory.join("config.json"))
        .with_context(|| format!("reading {}/config.json", directory.display()))?;
    let cfg_val: Value = serde_json::from_str(&cfg_str)?;
    let config = parse_config_json(&cfg_val)?;

    let dir_str = directory.to_str().context("non-utf8 model directory path")?;
    let tokenizer = TokenizerKind::Bpe(BpeTokenizer::load(dir_str)?);

    let int8_path = directory.join("model-int8.safetensors");
    let weights_path = if int8_path.is_file() {
        int8_path
    } else {
        directory.join("model.safetensors")
    };
    let bytes = std::fs::read(&weights_path)
        .with_context(|| format!("reading {}", weights_path.display()))?;
    if bytes.len() < 8 {
        bail!("safetensors file too short: {}", weights_path.display());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if 8 + header_len > bytes.len() {
        bail!("safetensors header exceeds file size: {}", weights_path.display());
    }
    let header_val: Value = serde_json::from_slice(&bytes[8..8 + header_len])?;
    let header_obj = header_val.as_object().context("safetensors header is not an object")?;
    let data_buf = &bytes[8 + header_len..];

    let quant_map: HashMap<String, QuantMeta> = header_obj
        .get("__metadata__")
        .and_then(|m| m.get("hyperfield.quant"))
        .and_then(|v| v.as_str())
        .map(serde_json::from_str)
        .transpose()?
        .unwrap_or_default();

    let scale_names: HashSet<String> = quant_map.keys().map(|k| format!("{k}.scales")).collect();

    let mut tensor_headers: HashMap<String, TensorHeader> = HashMap::new();
    for (name, val) in header_obj {
        if name == "__metadata__" {
            continue;
        }
        let th: TensorHeader = serde_json::from_value(val.clone())
            .with_context(|| format!("bad header for tensor {name}"))?;
        tensor_headers.insert(name.clone(), th);
    }

    let ngram_layers = config.ngram.as_ref().map_or_else(Vec::new, |n| n.layers.clone());
    let engram_layers = config.engram.as_ref().map_or_else(Vec::new, |e| e.layers.clone());
    let relu2 = !config.mlp_kind.is_swiglu();

    let mut snapshots = Vec::new();
    for (name, th) in &tensor_headers {
        if scale_names.contains(name) {
            continue;
        }
        let Some((burn_path, transpose)) = to_burn_path(name, &ngram_layers, &engram_layers, relu2)? else {
            continue;
        };
        let raw = &data_buf[th.data_offsets[0]..th.data_offsets[1]];
        let mut values = if let Some(q) = quant_map.get(name) {
            let scales_name = format!("{name}.scales");
            let sth = tensor_headers
                .get(&scales_name)
                .with_context(|| format!("missing scales tensor {scales_name}"))?;
            let scales_raw = &data_buf[sth.data_offsets[0]..sth.data_offsets[1]];
            dequantize_tensor(raw, &th.dtype, &th.shape, scales_raw, &sth.dtype, q.bits, q.group_size)?
        } else {
            read_f32_slice(raw, &th.dtype)?
        };

        let mut shape = th.shape.clone();
        if transpose {
            if burn_path.ends_with(".conv") && shape.len() == 3 {
                // [width, 1, kernel] -> [kernel, width]
                let (width, kernel) = (shape[0], shape[2]);
                let (t_vals, t_shape) = transpose_2d(values, width, kernel);
                values = t_vals;
                shape = t_shape;
            } else if shape.len() == 2 {
                let (t_vals, t_shape) = transpose_2d(values, shape[0], shape[1]);
                values = t_vals;
                shape = t_shape;
            }
        }

        let path_parts: Vec<String> = burn_path.split('.').map(|s| s.to_string()).collect();
        let data = TensorData::new(values, shape);
        snapshots.push(TensorSnapshot::from_data(data, path_parts, Vec::new(), Default::default()));
    }

    let mut model = config.init::<B>(device);
    let result = model.apply(snapshots, None, None, false);
    if !result.errors.is_empty() {
        bail!("errors applying safetensors weights: {:?}", result.errors);
    }
    Ok((model, tokenizer, config))
}
