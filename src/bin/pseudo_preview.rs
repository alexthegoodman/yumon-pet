//! Preview a pseudo-code checkpoint (docs/PSEUDO_CODE.md): continue starting comments and
//! function heads as written (no chat separator), stop when the opened braces close, and
//! check each output's shape: braces closed, brackets balanced, lines in v2 forms.
//!
//!   cargo run --release --bin pseudo_preview -- --checkpoint <run dir>
//!   cargo run --release --bin pseudo_preview -- --checkpoint <run dir> \
//!       --prompt "note: sum the numbers.\nfunction sum taking numbers {"
//!
//! Prompts: built-in set, `--prompts FILE` (blocks separated by a blank line) or `--prompt`
//! (`\n` escapes). Modes: `greedy` and `t<temp>` (top-k sampling). Writes a markdown report
//! (`--out`, default `<checkpoint>/preview.md`) and prints it.
use anyhow::{Context, Result};
use burn::prelude::*;
use clap::Parser;
use rand::{SeedableRng, rngs::StdRng};
use std::{fmt::Write as _, path::PathBuf, time::Instant};
use yumon_pet::brain::{
    BOS_TOKEN, EOS_TOKEN, PAD_TOKEN,
    bpe::{BpeTokenizer, TokenizerKind},
    decoder_model::YumonDecBrain,
};

type B = burn_cubecl::CubeBackend<cubecl::wgpu::WgpuRuntime, f32, i32, u32>;

#[derive(Parser)]
struct Args {
    /// Decoder checkpoint directory (metadata.json, model.bin, tokenizer.json).
    #[arg(long)]
    checkpoint: PathBuf,
    /// Prompt file: prompts separated by a blank line.
    #[arg(long, conflicts_with = "prompt")]
    prompts: Option<PathBuf>,
    /// One prompt; `\n` is a newline.
    #[arg(long)]
    prompt: Option<String>,
    /// Comma-separated decoding modes: `greedy`, `t0.6` (temperature, top-k sampling).
    #[arg(long, default_value = "greedy,t0.6")]
    modes: String,
    /// Samples per sampled mode.
    #[arg(long, default_value_t = 2)]
    samples: usize,
    #[arg(long, default_value_t = 20)]
    top_k: usize,
    #[arg(long, default_value_t = 220)]
    max_tokens: usize,
    #[arg(long, default_value_t = 7)]
    seed: u64,
    /// Logit penalty for word tokens among the last 64 generated (1 = off; CTRL-style:
    /// divide positive logits, multiply negative ones). Punctuation is never penalized.
    #[arg(long, default_value_t = 1.15)]
    repeat_penalty: f32,
    /// Markdown report path (default `<checkpoint>/preview.md`).
    #[arg(long)]
    out: Option<PathBuf>,
}

const PROMPTS: &[&str] = &[
    "note: returns the number of whole days between two dates.\nfunction days_between taking a, b {",
    "note: add up all the numbers in the array.\nfunction sum taking numbers {",
    "note: return the largest number in the array.\nfunction max_value taking numbers {",
    "note: return true if the text reads the same forwards and backwards.\nfunction is_palindrome taking text {",
    "note: remove duplicate values from the array, keeping the first one.\nfunction unique taking items {",
    "note: split the array into chunks of the given size.\nfunction chunk taking items, size {",
    "note: count how many times each word appears in text.\nfunction count_words taking text {",
    "note: group items into an object keyed by the value of key.\nfunction group_by taking items, key {",
    "note: binary search for target in a sorted array. returns -1 when it is missing.\nfunction binary_search taking nums, target {",
    "note: wait ms milliseconds before calling callback, restarting the timer on every call.\nfunction debounce taking callback, ms {",
    "note: fetch a user by id, retrying up to three times before giving up.\nasync function fetch_user taking id, retries defaulting to 3 {",
    "note: read every .json file in the directory and return the parsed objects.\nfunction load_configs taking dir {",
    "class stack {\nnote: remove and return the top item, or nothing when the stack is empty.\nfunction pop {",
    "class lru_cache {\nconstructor taking max_size {",
    "function clamp taking value, min, max {",
];

#[derive(Clone, Copy)]
enum Mode { Greedy, Sample(f32) }

impl Mode {
    fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        if s == "greedy" { return Ok(Mode::Greedy); }
        let t: f32 = s.strip_prefix('t').context("mode must be greedy or t<temperature>")?.parse()?;
        Ok(Mode::Sample(t))
    }
    fn label(self) -> String {
        match self { Mode::Greedy => "greedy".into(), Mode::Sample(t) => format!("t{t}") }
    }
}

enum Stop { Closed, Eos, Loop, Runaway, Limit }

impl Stop {
    fn label(&self) -> &'static str {
        match self { Stop::Closed => "closed", Stop::Eos => "eos", Stop::Loop => "loop", Stop::Runaway => "runaway", Stop::Limit => "limit" }
    }
}

/// Brace depth of `text`, ignoring braces inside double-quoted strings.
fn brace_depth(text: &str) -> i32 {
    let (mut depth, mut in_str, mut esc) = (0, false, false);
    for c in text.chars() {
        if in_str {
            match (esc, c) { (true, _) => esc = false, (false, '\\') => esc = true, (false, '"') => in_str = false, _ => {} }
            continue;
        }
        match c { '"' => in_str = true, '{' => depth += 1, '}' => depth -= 1, _ => {} }
    }
    depth
}

/// `(` / `[` balanced over the whole text (outside strings) and never closed early.
fn brackets_balanced(text: &str) -> bool {
    let (mut stack, mut in_str, mut esc) = (Vec::new(), false, false);
    for c in text.chars() {
        if in_str {
            match (esc, c) { (true, _) => esc = false, (false, '\\') => esc = true, (false, '"') => in_str = false, _ => {} }
            continue;
        }
        match c {
            '"' => in_str = true,
            '(' | '[' => stack.push(c),
            ')' => if stack.pop() != Some('(') { return false; },
            ']' => if stack.pop() != Some('[') { return false; },
            _ => {}
        }
    }
    stack.is_empty() && !in_str
}

/// Line forms of v2 pseudo-code (docs/PSEUDO_CODE.md).
fn line_forms() -> Vec<regex::Regex> {
    [
        r"^note: ",
        r"^[})\],]+$",
        r"^(static )?(async )?(generator )?function( [\w$#]+)?( taking .+)? \{$",
        r"^(async )?(generator )?function( taking .+)? giving .+$",
        r"^class [\w$#]+( extends .+)? \{$",
        r"^constructor( taking .+)? \{$",
        r"^(static )?field [\w$#]+( is .+)?$",
        r"^(static )?(property|setter) [\w$#]+( taking .+)? \{$",
        r"^variable [\w$#\[\]{}, ]+( is .+)?$",
        r"^take .+ from .+$",
        r"^set .+ to .+$",
        r"^(increase|decrease|multiply|divide) .+ by .+$",
        r"^finish( with .+)?$",
        r"^fail( with .+)?$",
        r"^(stop loop|skip to next)( [\w$]+)?$",
        r"^if .+ \{$",
        r"^\} otherwise( if .+)? \{$",
        r"^for each .+ (in|from) .+ \{$",
        r"^(while .+|loop .+|repeat|try|check .+) \{$",
        r"^\} while .+$",
        r"^when .+:$",
        r"^otherwise:$",
        r"^\} (on error( [\w$#\[\]{}, ]+)?|finally) \{$",
        r"^add .+ to .+$",
        r"^(print|warn|print error|wait for|after|every|cancel timer|make directory|write|append|delete file|copy|remove|produce|ignore) .+$",
        r"^(my |super\.)?[\w$#][\w$#.\[\]]*(\(.*\))+[\w$#.\[\]()]*[,;]?$",
        r"^[\w$#]+: .+$",
        r"^[\w$#]+,?$",
    ]
    .iter()
    .map(|p| regex::Regex::new(p).unwrap())
    .collect()
}

struct Output { text: String, stop: Stop, tokens: usize, ms_per_token: f64 }

fn generate(model: &YumonDecBrain<B>, tok: &TokenizerKind, prompt: &str, mode: Mode, top_k: usize, repeat_penalty: f32,
            max_tokens: usize, max_seq_len: usize, rng: &mut StdRng, device: &<B as Backend>::Device) -> Output {
    let mut ids = vec![BOS_TOKEN];
    ids.extend(tok.encode(prompt));
    let prompt_len = ids.len();
    let start_depth = brace_depth(prompt);
    let mut cache = model.new_kv_cache(device);
    let mut fed = 0;
    let started = Instant::now();
    let mut stop = Stop::Limit;
    while ids.len() - prompt_len < max_tokens && ids.len() < max_seq_len {
        let new: Vec<i32> = ids[fed..].iter().map(|&t| t as i32).collect();
        let n = new.len();
        let logits = model.forward_cached(Tensor::from_ints(TensorData::new(new, [1, n]), device), &mut cache);
        fed = ids.len();
        let vocab = logits.dims()[2];
        let mut row: Vec<f32> = logits.slice([0..1, n - 1..n, 0..vocab]).reshape([vocab]).to_data().convert::<f32>().to_vec().unwrap();
        if repeat_penalty != 1.0 {
            let recent: std::collections::HashSet<usize> = ids[prompt_len.max(ids.len().saturating_sub(64))..].iter().copied().collect();
            // Words only: brackets, braces and newlines must repeat to close what was opened.
            for t in recent.into_iter().filter(|&t| tok.decode(&[t]).chars().any(char::is_alphanumeric)) {
                row[t] = if row[t] > 0.0 { row[t] / repeat_penalty } else { row[t] * repeat_penalty };
            }
        }
        let next = match mode {
            Mode::Greedy => row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap(),
            Mode::Sample(t) => sample(&row, top_k, t, rng),
        };
        if next == EOS_TOKEN || next == PAD_TOKEN { stop = Stop::Eos; break; }
        ids.push(next);
        // The same token 12 times in a row (`((((((`) never recovers.
        if ids.len() - prompt_len >= 12 && ids[ids.len() - 12..].iter().all(|&t| t == next) { stop = Stop::Runaway; break; }
        let text = tok.decode(&ids[prompt_len..]);
        if start_depth + brace_depth(&text) <= 0 { stop = Stop::Closed; break; }
        // Three identical complete lines in a row: a loop.
        let lines: Vec<&str> = text.lines().collect();
        if text.ends_with('\n') && lines.len() >= 3 && lines[lines.len() - 3..].iter().all(|l| *l == lines[lines.len() - 1]) {
            stop = Stop::Loop;
            break;
        }
    }
    let tokens = ids.len() - prompt_len;
    Output {
        text: tok.decode(&ids[prompt_len..]),
        stop,
        tokens,
        ms_per_token: started.elapsed().as_secs_f64() * 1000.0 / tokens.max(1) as f64,
    }
}

fn sample(logits: &[f32], k: usize, temperature: f32, rng: &mut StdRng) -> usize {
    use rand::distributions::{Distribution, WeightedIndex};
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k.max(1));
    let top = logits[idx[0]];
    let weights: Vec<f32> = idx.iter().map(|&i| ((logits[i] - top) / temperature.max(1e-3)).exp()).collect();
    idx[WeightedIndex::new(&weights).unwrap().sample(rng)]
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dir = args.checkpoint.to_str().context("checkpoint path is not UTF-8")?;
    let device = Default::default();
    let tok = TokenizerKind::Bpe(BpeTokenizer::load(dir)?);
    let (model, _, config) = YumonDecBrain::<B>::load(dir, &device)?;
    let prompts: Vec<String> = if let Some(p) = &args.prompt {
        vec![p.replace("\\n", "\n")]
    } else if let Some(path) = &args.prompts {
        std::fs::read_to_string(path)?.replace("\r\n", "\n").split("\n\n")
            .map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    } else {
        PROMPTS.iter().map(|s| s.to_string()).collect()
    };
    let modes: Vec<Mode> = args.modes.split(',').map(Mode::parse).collect::<Result<_>>()?;
    let forms = line_forms();
    let mut rng = StdRng::seed_from_u64(args.seed);

    let mut report = String::new();
    writeln!(report, "# Pseudo-code preview\n\nCheckpoint `{dir}`, modes {}, top-k {}, repeat penalty {}, max {} tokens, seed {}.\n",
        args.modes, args.top_k, args.repeat_penalty, args.max_tokens, args.seed)?;
    let (mut total, mut closed, mut balanced, mut known, mut lines) = (0, 0, 0, 0, 0);
    let mut rows = Vec::new();
    for (pi, prompt) in prompts.iter().enumerate() {
        writeln!(report, "## {}. {}\n", pi + 1, prompt.lines().next().unwrap_or(""))?;
        for &mode in &modes {
            let runs = if matches!(mode, Mode::Greedy) { 1 } else { args.samples };
            for run in 0..runs {
                let out = generate(&model, &tok, prompt, mode, args.top_k, args.repeat_penalty, args.max_tokens, config.max_seq_len, &mut rng, &device);
                let body: Vec<&str> = out.text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
                let unknown: Vec<&str> = body.iter().copied().filter(|l| !forms.iter().any(|f| f.is_match(l))).collect();
                let is_closed = matches!(out.stop, Stop::Closed);
                let is_balanced = brackets_balanced(&out.text);
                total += 1;
                closed += is_closed as usize;
                balanced += is_balanced as usize;
                lines += body.len();
                known += body.len() - unknown.len();
                let label = if runs > 1 { format!("{} #{}", mode.label(), run + 1) } else { mode.label() };
                writeln!(report, "**{label}**: {} after {} tokens, brackets {}, {}/{} lines in known forms, {:.1} ms/token\n",
                    out.stop.label(), out.tokens, if is_balanced { "balanced" } else { "unbalanced" },
                    body.len() - unknown.len(), body.len(), out.ms_per_token)?;
                writeln!(report, "```\n{prompt}{}\n```\n", out.text)?;
                if !unknown.is_empty() {
                    writeln!(report, "Unrecognized lines: {}\n", unknown.iter().map(|l| format!("`{l}`")).collect::<Vec<_>>().join(", "))?;
                }
                rows.push(format!("| {} | {label} | {} | {} | {}/{} |", pi + 1, out.stop.label(),
                    if is_balanced { "yes" } else { "no" }, body.len() - unknown.len(), body.len()));
                eprintln!("prompt {}/{} {label}: {} ({} tokens)", pi + 1, prompts.len(), out.stop.label(), out.tokens);
            }
        }
    }
    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    let summary = format!("## Summary\n\n{total} outputs: {closed} closed their braces ({:.0}%), {balanced} balanced brackets ({:.0}%), \
        {known}/{lines} lines in known v2 forms ({:.0}%).\n\n| prompt | mode | stop | brackets | known lines |\n|---|---|---|---|---|\n{}\n",
        pct(closed, total), pct(balanced, total), pct(known, lines), rows.join("\n"));
    let report = report.replacen("\n## 1.", &format!("\n{summary}\n## 1."), 1);
    let out = args.out.unwrap_or_else(|| args.checkpoint.join("preview.md"));
    std::fs::write(&out, &report)?;
    println!("{report}");
    eprintln!("wrote {}", out.display());
    Ok(())
}
