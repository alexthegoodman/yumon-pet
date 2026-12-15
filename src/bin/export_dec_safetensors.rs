//! Exports a decoder checkpoint (YumonDecBrain, model.bin) for Hyperfield.
//!
//!     cargo run --release --bin export_dec_safetensors -- <checkpoint dir> <out dir> [--eval-samples N]
//!         [--eval-cache <samples.bin>]
//!
//! Writes into <out dir>:
//!   model.safetensors  f32 weights under the names of hyperfield/examples/yumon/model.ts
//!                      (nn.Linear [out, in] layout: Burn's [in, out] Linear weights are transposed;
//!                      DCA mixes keep Burn's names, dca.N.b / dca.N.w)
//!   config.json        {"model": ...} for model.ts: the decoder config, plus each Engram
//!                      layer's hash multipliers and primes (StdRng draws, not in the record)
//!   tokenizer.json     copied
//!   grammar.json       copied when the run has one: the Gherkin step templates it was trained on
//!   reference.json     Burn logits of a few prompts and their cached greedy replies (WGPU);
//!                      for a raw-continuation eval_stage (gherkin, pseudo, code) also
//!                      `rawCases`: greedy continuations of the run's eval prompts (BOS + text)
//!   eval.json          the run's held-out samples (the same file-level split train_code
//!                      used) and the f32 loss on each, for hyperfield's compare page
//! Reads code-config.json next to model.bin for the cache and split; without it there is
//! no eval.json. `--eval-cache` scores every sample of another cache instead (no split), so
//! several checkpoints can be compared on one test set (e.g. training-cache/gherkin-game-test).
use anyhow::{Context, Result, bail};
use burn::prelude::*;
use burn_store::ModuleSnapshot;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};
use yumon_pet::brain::{
    code_corpus::{self, CodeConfig},
    decoder_model::YumonDecBrain,
    sample_cache,
    samples::{TrainingStage, human_prefix_for, language_separator_for},
    tokenizer::{BOS_TOKEN, EOS_TOKEN, PAD_TOKEN},
    train::{build_moe_batch, resolve_eval_prompts},
};

type B = burn_cubecl::CubeBackend<cubecl::wgpu::WgpuRuntime, f32, i32, u32>;

const PROMPTS: [&str; 4] = ["How do plants grow?", "Tell me about friendship.", "What is the universe?", "Why is the sky blue?"];
/// Teacher-forced reply for the first two prompts' logits.
const REPLIES: [&str; 2] = ["plants grow by taking in water and light.", "friends help each other."];
const GREEDY_TOKENS: usize = 40;

/// Burn path -> Hyperfield name, and whether the tensor is a Linear weight (transposed).
/// With `relu2`, `relu2_mlps.N` becomes the block's `mlp` and the width-1 SwiGLU placeholder is dropped.
fn rename(path: &str, linear: bool, ngram_layers: &[usize], engram_layers: &[usize], relu2: bool) -> Result<Option<String>> {
    let parts: Vec<&str> = path.split('.').collect();
    let rest = |from: usize| parts[from..].join(".");
    let index = |s: &str| s.parse::<usize>().with_context(|| format!("bad index in {path}"));
    Ok(Some(match parts[0] {
        "token_head" => return Ok(None), // the tied model's unused 1 x 1 placeholder
        "attn_gates" => format!("blocks.{}.gate.{}", parts[1], rest(2)),
        "relu2_mlps" => format!("blocks.{}.mlp.{}", parts[1], rest(2)),
        "blocks" if relu2 && parts.get(2) == Some(&"mlp") => return Ok(None),
        "ngram" => format!("ngram.{}.{}", ngram_layers[index(parts[1])?], rest(2)),
        "engram" => {
            let layer = engram_layers[index(parts[1])?];
            let name = match rest(2).as_str() {
                "table.weight" => "multi_head_embedding.embedding.weight",
                "key_proj.weight" => "key_projs.0.weight",
                "value_proj.weight" => "value_proj.weight",
                "key_norm.weight" => "norm1.0.weight",
                "query_norm.weight" => "norm2.0.weight",
                "conv_norm.weight" => "short_conv.norms.0.weight",
                "conv" => "short_conv.conv.weight",
                other => bail!("unknown Engram tensor {other}"),
            };
            format!("engram.{layer}.{name}")
        }
        // DCA mixes (dca.rs): dca.N.b [slots, width] and dca.N.w [width], q/k/v per loop step then the final one.
        "dca" => path.to_string(),
        "jl" => bail!("JL maps are not exported (no checkpoint for Hyperfield uses them yet)"),
        "embedding" | "embed_in" | "head_down" | "blocks" | "norm" => path.to_string(),
        other => bail!("unknown tensor {other} ({path}, linear {linear})"),
    }))
}

fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>, meta: &BTreeMap<String, String>) -> Result<()> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), json!(meta));
    let mut offset = 0usize;
    for (name, (shape, data)) in tensors {
        let bytes = data.len() * 4;
        header.insert(name.clone(), json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + bytes]}));
        offset += bytes;
    }
    let mut head = serde_json::to_vec(&Value::Object(header))?;
    while head.len() % 8 != 0 { head.push(b' '); }
    let mut out = Vec::with_capacity(8 + head.len() + offset);
    out.extend_from_slice(&(head.len() as u64).to_le_bytes());
    out.extend_from_slice(&head);
    for (_, data) in tensors.values() {
        for v in data { out.extend_from_slice(&v.to_le_bytes()); }
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn logits(model: &YumonDecBrain<B>, ids: &[i32], device: &<B as Backend>::Device) -> Vec<f32> {
    let tokens = Tensor::<B, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), device);
    model.forward(tokens).into_data().convert::<f32>().to_vec().unwrap()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: export_dec_safetensors <checkpoint dir> <out dir> [--eval-samples N] [--eval-cache <samples.bin>]";
    let (src, out) = (args.get(1).context(usage)?, args.get(2).context(usage)?);
    let eval_limit = args.iter().position(|a| a == "--eval-samples").map(|i| args[i + 1].parse::<usize>()).transpose()?;
    let eval_cache = args.iter().position(|a| a == "--eval-cache").map(|i| args.get(i + 1).context(usage).cloned()).transpose()?;
    let (src_dir, out_dir) = (Path::new(src), Path::new(out));
    std::fs::create_dir_all(out_dir)?;
    let device = Default::default();
    let (model, tokenizer, config) = YumonDecBrain::<B>::load(src, &device)?;
    println!("loaded {src}: {} params", config.param_count());

    // Weights.
    let ngram_layers = config.ngram.as_ref().map_or_else(Vec::new, |n| n.layers.clone());
    let engram_layers = config.engram.as_ref().map_or_else(Vec::new, |e| e.layers.clone());
    let mut tensors = BTreeMap::new();
    let mut count = 0usize;
    for snap in model.collect(None, None, false) {
        let path = snap.full_path();
        let linear = snap.module_type().as_deref() == Some("Struct:Linear") && path.ends_with(".weight");
        let Some(name) = rename(&path, linear, &ngram_layers, &engram_layers, !config.mlp_kind.is_swiglu())? else { continue };
        let data = snap.to_data().map_err(|e| anyhow::anyhow!("{path}: {e:?}"))?;
        let mut shape = data.shape.clone();
        let mut values: Vec<f32> = data.convert::<f32>().to_vec().unwrap();
        // Linear [in, out] -> [out, in]; the Engram conv [kernel, width] -> Conv1d [width, 1, kernel].
        let is_conv = name.ends_with("short_conv.conv.weight");
        if linear || is_conv {
            let (rows, cols) = (shape[0], shape[1]);
            values = (0..cols * rows).map(|i| values[(i % rows) * cols + i / rows]).collect();
            shape = if is_conv { vec![cols, 1, rows] } else { vec![cols, rows] };
        }
        count += values.len();
        if tensors.insert(name.clone(), (shape, values)).is_some() { bail!("duplicate name {name}"); }
    }
    // MultiHeadEmbedding keeps its row offsets as a buffer.
    let mut engram_json = Value::Null;
    if let Some(e) = &config.engram {
        let mut layers = serde_json::Map::new();
        for (i, layer) in model.engram_layers().iter().enumerate() {
            let (multipliers, primes) = layer.hash_constants();
            let offsets: Vec<f32> = primes.iter().scan(0f32, |acc, &p| { let o = *acc; *acc += p as f32; Some(o) }).collect();
            tensors.insert(format!("engram.{}.multi_head_embedding.offsets", e.layers[i]), (vec![offsets.len()], offsets));
            layers.insert(e.layers[i].to_string(), json!({"multipliers": multipliers, "primes": primes}));
        }
        engram_json = json!({
            "layers": e.layers, "max_ngram": e.max_ngram, "heads": e.heads, "head_dim": e.head_dim,
            "table_rows": e.table_rows, "kernel": e.kernel, "pad_id": PAD_TOKEN, "hash": layers,
        });
        // SOM heads (docs/SOM.md): rows after the hash heads' in the same table, key-major
        // then N-Grammer head; model.ts rebuilds the coarse map from the torus.
        if let Some(g) = config.ngram.as_ref().and_then(|n| n.grid()).filter(|_| !e.som.is_empty()) {
            let som: Vec<Value> = e.som.iter().zip(e.som_sizes(&g))
                .map(|(k, size)| json!({"order": k.order, "coarsen": k.coarsen, "size": size})).collect();
            engram_json["som"] = json!(som);
        }
    }
    let meta = BTreeMap::from([("source".to_string(), format!("{src}/model.bin")), ("format".to_string(), "yumon-dec burn export".to_string())]);
    write_safetensors(&out_dir.join("model.safetensors"), &tensors, &meta)?;
    println!("wrote model.safetensors: {} tensors, {count} values", tensors.len());

    // Config for model.ts (same keys as train_dec.py's config.json "model" section).
    let model_cfg = json!({
        "vocab_size": config.vocab_size, "embed_dim": config.embed_dim, "n_layers": config.n_layers,
        "attn_heads": config.attn_heads, "ff_dim": config.ff_dim, "max_seq_len": config.max_seq_len,
        "token_embed_dim": config.token_embed_dim, "tie_embeddings": config.tie_embeddings,
        "ngram": config.ngram.as_ref().map(|n| json!({"layers": n.layers, "num_clusters": n.num_clusters, "heads": n.heads, "torus": n.torus})),
        "gated_attention": config.gated_attention,
        "mlp_kind": config.mlp_kind,
        "attention": config.attention,
        "engram": engram_json,
        "loop": config.looped,
        "dca": config.dca,
        "weights": "model.safetensors",
    });
    if config.jl.as_ref().is_some_and(|j| j.active()) { bail!("JL maps are not exported"); }
    std::fs::write(out_dir.join("config.json"), serde_json::to_string_pretty(&json!({"model": model_cfg, "source": src}))?)?;
    std::fs::copy(src_dir.join("tokenizer.json"), out_dir.join("tokenizer.json"))?;
    // The step templates the run was trained on (train.rs pins them next to model.bin).
    if src_dir.join("grammar.json").is_file() {
        std::fs::copy(src_dir.join("grammar.json"), out_dir.join("grammar.json"))?;
        println!("copied grammar.json");
    } else {
        let _ = std::fs::remove_file(out_dir.join("grammar.json"));
    }

    // Reference logits and cached greedy replies.
    let human = human_prefix_for(&tokenizer);
    let sep = tokenizer.encode(language_separator_for(&tokenizer));
    let prompt_ids = |p: &str| -> Vec<i32> {
        std::iter::once(BOS_TOKEN).chain(tokenizer.encode(&format!("{human}{p}"))).chain(sep.iter().copied()).map(|t| t as i32).collect()
    };
    let greedy_of = |ids: &[i32]| -> Vec<i32> {
        let mut greedy = Vec::new();
        let mut cache = model.new_kv_cache(&device);
        let mut feed = ids.to_vec();
        while greedy.len() < GREEDY_TOKENS && cache.len() + feed.len() <= config.max_seq_len {
            let t = feed.len();
            let tokens = Tensor::<B, 2, Int>::from_ints(TensorData::new(feed.clone(), [1, t]), &device);
            let next = model.forward_cached(tokens, &mut cache).narrow(1, t - 1, 1).argmax(2)
                .into_data().convert::<i64>().to_vec::<i64>().unwrap()[0] as i32;
            if next == EOS_TOKEN as i32 || next == PAD_TOKEN as i32 { break; }
            greedy.push(next);
            feed = vec![next];
        }
        greedy
    };
    let mut cases = Vec::new();
    for (i, prompt) in PROMPTS.iter().enumerate() {
        let ids = prompt_ids(prompt);
        let greedy = greedy_of(&ids);
        let reply_text = tokenizer.decode(&greedy.iter().map(|&t| t as usize).collect::<Vec<_>>());
        println!("greedy {prompt:?} -> {reply_text:?}");
        let mut case = json!({"prompt": prompt, "promptIds": ids, "greedy": greedy, "greedyText": reply_text});
        if let Some(reply) = REPLIES.get(i) {
            let mut tokens = ids.clone();
            tokens.extend(tokenizer.encode(reply).into_iter().map(|t| t as i32));
            let flat = logits(&model, &tokens, &device);
            let vocab = flat.len() / tokens.len();
            case["tokens"] = json!(tokens);
            case["logits"] = json!(flat.chunks(vocab).map(|r| r.to_vec()).collect::<Vec<_>>());
        }
        cases.push(case);
    }
    let code_path = src_dir.join("code-config.json");
    let code: Option<CodeConfig> = if code_path.exists() {
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&code_path)?)?;
        Some(serde_json::from_value(saved["config"].clone())?)
    } else { None };
    // Raw-continuation runs (Gherkin, pseudo-code): the run's own eval prompts as BOS + text,
    // no human prefix or separator, the way train_code previews them.
    let raw_stage = code.as_ref().and_then(|c| c.eval_stage.as_deref()).map(str::to_lowercase)
        .filter(|s| matches!(s.as_str(), "pseudo" | "pseudo-code" | "pseudo_code" | "gherkin" | "gherkin-proc" | "gherkin_proc" | "gherkin-game" | "gherkin_game" | "code" | "raw_code" | "raw-code") || s.starts_with("gherkin-plan") || s.starts_with("gherkin_plan"));
    let mut reference = json!({"backend": "burn wgpu f32", "cases": cases});
    if let (Some(stage), Some(code)) = (&raw_stage, &code) {
        let mut raw_cases = Vec::new();
        for prompt in resolve_eval_prompts(code) {
            let ids: Vec<i32> = std::iter::once(BOS_TOKEN).chain(tokenizer.encode(&prompt)).map(|t| t as i32).collect();
            let greedy = greedy_of(&ids);
            let text = tokenizer.decode(&greedy.iter().map(|&t| t as usize).collect::<Vec<_>>());
            println!("raw greedy {prompt:?} -> {text:?}");
            raw_cases.push(json!({"prompt": prompt, "promptIds": ids, "greedy": greedy, "greedyText": text}));
        }
        reference["rawStage"] = json!(stage);
        reference["rawCases"] = json!(raw_cases);
    }
    std::fs::write(out_dir.join("reference.json"), serde_json::to_string(&reference)?)?;
    println!("wrote reference.json");

    // Held-out samples: the split train_code made (full-cache mode), or all of --eval-cache.
    let (validation, split) = if let Some(path) = &eval_cache {
        let cache_path = Path::new(path);
        let metadata = sample_cache::read_metadata(cache_path)?;
        let max_seq_len = code.as_ref().map_or(config.max_seq_len, |c| c.max_seq_len);
        let samples = sample_cache::load_cache_with_objective(cache_path, &tokenizer, TrainingStage::Language, max_seq_len, metadata.objective)?;
        (samples, format!("whole cache {path}"))
    } else {
        let Some(code) = code.as_ref() else {
            println!("no code-config.json: skipping eval.json");
            return Ok(());
        };
        let cache_path = Path::new(&code.cache);
        let metadata = sample_cache::read_metadata(cache_path)?;
        anyhow::ensure!(metadata.seed == code.seed, "cache seed differs from the run's config");
        anyhow::ensure!(code.drop_hardest_deciles == 0, "drop_hardest_deciles runs are not supported here");
        let samples = sample_cache::load_cache_with_objective(cache_path, &tokenizer, TrainingStage::Language, code.max_seq_len, metadata.objective)?;
        let held_out = code_corpus::validation_files(&samples, code)?;
        (samples.into_iter().filter(|s| held_out.contains(&s.pair.0)).collect::<Vec<_>>(), "train_code full-cache (code_corpus::validation_files)".to_string())
    };
    let max_seq_len = code.as_ref().map_or(config.max_seq_len, |c| c.max_seq_len);
    let take = eval_limit.unwrap_or(validation.len()).min(validation.len());
    let sep_usize: Vec<usize> = sep.clone();
    let (mut nll, mut tokens_total, mut top1) = (0f64, 0usize, 0usize);
    let mut out_samples = Vec::new();
    for i in 0..take {
        let (ids, targets, supervised) = build_moe_batch(&validation, &[i], &sep_usize, max_seq_len, false);
        if supervised == 0 { continue; }
        let used = ids.iter().zip(&targets).rposition(|(&a, &b)| a != PAD_TOKEN as i32 || b != PAD_TOKEN as i32).map_or(1, |p| p + 1);
        let (ids, targets) = (ids[..used].to_vec(), targets[..used].to_vec());
        let flat = logits(&model, &ids, &device);
        let vocab = flat.len() / used;
        for (pos, &t) in targets.iter().enumerate() {
            if t == PAD_TOKEN as i32 { continue; }
            let row = &flat[pos * vocab..(pos + 1) * vocab];
            let max = row.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
            let lse = max + row.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
            nll += lse - row[t as usize] as f64;
            tokens_total += 1;
            let argmax = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            top1 += (argmax == t as usize) as usize;
        }
        out_samples.push(json!({"tokens": ids, "targets": targets}));
    }
    let loss = nll / tokens_total as f64;
    let f32_result = json!({"nll": nll, "tokens": tokens_total, "loss": loss, "ppl": loss.exp(), "top1": top1 as f64 / tokens_total as f64});
    println!("eval f32 (burn): {} samples of {} held out, {tokens_total} tokens, loss {loss:.4}, top-1 {:.3}",
        out_samples.len(), validation.len(), top1 as f64 / tokens_total as f64);
    std::fs::write(out_dir.join("eval.json"), serde_json::to_string(&json!({
        "heldOut": validation.len(), "samples": out_samples, "results": {"burn": f32_result},
        "split": split,
    }))?)?;
    println!("wrote eval.json");
    Ok(())
}
