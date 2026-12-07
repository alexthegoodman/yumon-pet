//! Augment a PromptReply Language training cache (e.g. massive-512) 4x using
//! N-Gram-Validated Synonym Swapping on the reply text.

#[cfg(not(target_arch = "wasm32"))]
use {
    anyhow::{Result, ensure},
    clap::Parser,
    indicatif::{ProgressBar, ProgressStyle},
    rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom},
    rayon::prelude::*,
    std::collections::{HashMap, HashSet},
    std::path::PathBuf,
    std::sync::atomic::{AtomicUsize, Ordering},
    std::time::Instant,
    yumon_pet::brain::{
        EOS_TOKEN, PAD_TOKEN,
        bpe::{BpeTokenizer, TokenizerKind},
        decompressor::{END_ID, NGramDecompressor, START_ID, UNK_ID, WordId},
        sample_cache::{
            CacheObjective, StreamingCacheWriter, read_metadata, stream_samples_lenient,
        },
        samples::{Sample, TrainingStage, language_separator_for},
        yumon_talk::{get_curated_synonyms, get_thesaurus_dict},
    },
};

#[cfg(not(target_arch = "wasm32"))]
#[derive(Parser, Debug)]
#[command(about = "Augment a PromptReply Language sample cache 4x via N-gram-validated synonym swapping")]
struct Args {
    /// Input sample cache path
    #[arg(long, default_value = "training-cache/massive-512/pretrain/samples.bin")]
    input: PathBuf,

    /// Output augmented sample cache path
    #[arg(long, default_value = "training-cache/massive-512-4x/pretrain/samples.bin")]
    output: PathBuf,

    /// Path to NGramDecompressor binary (loaded if present, otherwise trained from --input and saved here)
    #[arg(long, default_value = "training-cache/massive-512/pretrain/ngram_decompressor.bin")]
    decompressor: PathBuf,

    /// N-gram order if training a new decompressor (2..=4)
    #[arg(long, default_value_t = 3)]
    order: usize,

    /// Path to BPE tokenizer directory (must match input cache tokenizer_sha256)
    #[arg(long, default_value = "yumon_bpe")]
    tokenizer: String,

    /// Number of new augmented variations per original sample (3 => 1 orig + 3 new = 4x)
    #[arg(long, default_value_t = 3)]
    variants: usize,

    /// Fraction of eligible content words to swap in each variation (e.g. 0.20 = 20%)
    #[arg(long, default_value_t = 0.20)]
    swap_rate: f64,

    /// Minimum bidirectional log-probability to accept a swap (filters ultra-rare collocations)
    #[arg(long, default_value_t = -24.0)]
    min_log_prob: f64,

    /// Batch size for streaming + parallel processing
    #[arg(long, default_value_t = 4096)]
    batch_size: usize,

    /// Number of before/after sample previews to print
    #[arg(long, default_value_t = 10)]
    previews: usize,

    /// Optional limit on input samples to process (for quick testing)
    #[arg(long)]
    limit: Option<usize>,

    /// Random seed
    #[arg(long, default_value_t = 4815162342)]
    seed: u64,

    /// Overwrite existing output cache
    #[arg(long, short = 'f')]
    force: bool,
}

#[cfg(not(target_arch = "wasm32"))]
const CLOSED_CLASS_WORDS: &[&str] = &[
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must", "ought", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "just", "now",
    "yes", "yeah", "nah", "okay", "ok", "hey", "hi", "hello", "bye", "oh", "ah", "um", "uh",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "like", "get", "got", "make", "made", "go", "went", "gone", "know", "knew", "think",
    "say", "said", "tell", "told", "see", "saw", "feel", "felt", "want", "need", "use", "used", "way",
];

#[cfg(not(target_arch = "wasm32"))]
struct SynonymTable {
    map: HashMap<String, Vec<String>>,
    protected: HashSet<String>,
}

#[cfg(not(target_arch = "wasm32"))]
fn is_clean_word(w: &str) -> bool {
    w.len() >= 3 && w.bytes().all(|b| b.is_ascii_lowercase())
}

#[cfg(not(target_arch = "wasm32"))]
fn same_inflection_class(a: &str, b: &str) -> bool {
    for suffix in ["ing", "ed", "ly", "er", "est", "tion", "ment", "ness"] {
        if a.ends_with(suffix) != b.ends_with(suffix) {
            return false;
        }
    }
    let a_plural = a.ends_with('s') && !a.ends_with("ss") && !a.ends_with("us") && !a.ends_with("is");
    let b_plural = b.ends_with('s') && !b.ends_with("ss") && !b.ends_with("us") && !b.ends_with("is");
    a_plural == b_plural
}

#[cfg(not(target_arch = "wasm32"))]
impl SynonymTable {
    fn build(decompressor: &NGramDecompressor) -> Self {
        let mut protected: HashSet<String> = stop_words::get(stop_words::LANGUAGE::English)
            .into_iter()
            .map(|s| s.to_lowercase())
            .collect();
        for &w in CLOSED_CLASS_WORDS {
            protected.insert(w.to_string());
        }

        let mut clusters: HashMap<String, HashSet<String>> = HashMap::new();

        // 1. Curated synonyms (human-curated clusters)
        for (canon, syns) in get_curated_synonyms() {
            let mut group = Vec::new();
            let c = canon.trim().to_lowercase();
            if is_clean_word(&c) && !protected.contains(&c) && decompressor.get_word_id(&c).is_some() {
                group.push(c);
            }
            for s in syns {
                let sc = s.trim().to_lowercase();
                if is_clean_word(&sc) && !protected.contains(&sc) && decompressor.get_word_id(&sc).is_some() {
                    group.push(sc);
                }
            }
            if group.len() >= 2 {
                for i in 0..group.len() {
                    let entry = clusters.entry(group[i].clone()).or_default();
                    for j in 0..group.len() {
                        if i != j {
                            entry.insert(group[j].clone());
                        }
                    }
                }
            }
        }

        // 2. Mutual-confirmed thesaurus entries
        let dict = get_thesaurus_dict();
        for (word, syns) in dict {
            let w = word.trim().to_lowercase();
            if !is_clean_word(&w) || protected.contains(&w) || decompressor.get_word_id(&w).is_none() {
                continue;
            }
            for syn in syns {
                let s = syn.trim().to_lowercase();
                if s == w || !is_clean_word(&s) || protected.contains(&s) || decompressor.get_word_id(&s).is_none() {
                    continue;
                }
                if !same_inflection_class(&w, &s) {
                    continue;
                }
                let mutual = dict
                    .get(&s)
                    .map_or(false, |back| back.iter().any(|b| b.trim().eq_ignore_ascii_case(&w)));
                if mutual {
                    clusters.entry(w.clone()).or_default().insert(s);
                }
            }
        }

        let mut map = HashMap::with_capacity(clusters.len());
        for (k, set) in clusters {
            let mut v: Vec<String> = set.into_iter().collect();
            v.sort();
            v.truncate(16);
            if !v.is_empty() {
                map.insert(k, v);
            }
        }

        Self { map, protected }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
struct Span {
    start: usize,
    end: usize,
    is_word: bool,
    sentence_start: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn tokenize_spans(text: &str) -> Vec<Span> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0;
    let mut at_sentence_start = true;

    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            // Skip words attached to apostrophes, hyphens, underscores, digits, slashes, or '@'
            let prev_bad = start > 0 && matches!(bytes[start - 1], b'\'' | b'-' | b'_' | b'/' | b'@' | b'0'..=b'9');
            let next_bad = i < bytes.len() && matches!(bytes[i], b'\'' | b'-' | b'_' | b'/' | b'@' | b'0'..=b'9');
            spans.push(Span {
                start,
                end: i,
                is_word: !prev_bad && !next_bad,
                sentence_start: at_sentence_start,
            });
            at_sentence_start = false;
        } else {
            let start = i;
            let b = bytes[i];
            i += 1;
            while i < bytes.len() && !bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            let slice = &text[start..i];
            if slice.contains('.') || slice.contains('!') || slice.contains('?') || slice.contains('\n') {
                at_sentence_start = true;
            } else if b != b' ' && b != b'\t' && slice.trim().is_empty() {
                // keep previous sentence_start
            }
            spans.push(Span {
                start,
                end: i,
                is_word: false,
                sentence_start: false,
            });
        }
    }
    spans
}

#[cfg(not(target_arch = "wasm32"))]
fn match_case(template: &str, replacement: &str) -> String {
    if template.chars().all(|c| c.is_ascii_uppercase()) {
        return replacement.to_ascii_uppercase();
    }
    let mut chars = template.chars();
    if let Some(first) = chars.next() {
        if first.is_ascii_uppercase() {
            let mut out = String::with_capacity(replacement.len());
            let mut r_chars = replacement.chars();
            if let Some(rf) = r_chars.next() {
                out.push(rf.to_ascii_uppercase());
            }
            out.extend(r_chars);
            return out;
        }
    }
    replacement.to_string()
}

#[cfg(not(target_arch = "wasm32"))]
struct AugmentationStats {
    swaps_made: usize,
    candidates_checked: usize,
    candidates_accepted: usize,
    fallback_to_orig: usize,
}

#[cfg(not(target_arch = "wasm32"))]
fn augment_reply_variants(
    sample: &Sample,
    tokenizer: &TokenizerKind,
    decompressor: &NGramDecompressor,
    synonyms: &SynonymTable,
    max_seq_len: usize,
    language_separator_len: usize,
    variants: usize,
    swap_rate: f64,
    min_log_prob: f64,
    seed: u64,
) -> (Vec<Sample>, AugmentationStats) {
    let mut out = Vec::with_capacity(1 + variants);
    out.push(sample.clone());

    let mut stats = AugmentationStats {
        swaps_made: 0,
        candidates_checked: 0,
        candidates_accepted: 0,
        fallback_to_orig: 0,
    };

    let reply = &sample.pair.1;
    let spans = tokenize_spans(reply);
    let orig_input_len = sample
        .input_ids
        .iter()
        .rposition(|&id| id != PAD_TOKEN)
        .map_or(0, |i| i + 1);

    // Extract word-only sequence with span indices and sentence boundaries for N-gram context lookup
    let mut word_span_indices = Vec::new();
    let mut word_ids: Vec<WordId> = Vec::new();
    let mut word_sent_starts: Vec<bool> = Vec::new();
    for (idx, sp) in spans.iter().enumerate() {
        if sp.is_word {
            let raw = &reply[sp.start..sp.end];
            let lower = raw.to_ascii_lowercase();
            let wid = decompressor.get_word_id(&lower).unwrap_or(UNK_ID);
            word_span_indices.push(idx);
            word_ids.push(wid);
            word_sent_starts.push(sp.sentence_start);
        }
    }

    // Precompute validated swap candidates for each eligible word position
    let mut eligible: Vec<(usize, Vec<(String, f64)>)> = Vec::new();
    for (w_pos, &span_idx) in word_span_indices.iter().enumerate() {
        let sp = &spans[span_idx];
        let raw = &reply[sp.start..sp.end];
        let lower = raw.to_ascii_lowercase();

        // Skip mid-sentence capitalized words (likely proper nouns/entities)
        if !sp.sentence_start && raw.chars().next().map_or(false, |c| c.is_ascii_uppercase()) {
            continue;
        }
        if !is_clean_word(&lower) || synonyms.protected.contains(&lower) {
            continue;
        }
        let Some(cands) = synonyms.map.get(&lower) else {
            continue;
        };
        let orig_id = word_ids[w_pos];
        if orig_id == UNK_ID {
            continue;
        }

        let prev1 = if !word_sent_starts[w_pos] && w_pos >= 1 { word_ids[w_pos - 1] } else { START_ID };
        let prev2 = if prev1 != START_ID && !word_sent_starts[w_pos - 1] && w_pos >= 2 { word_ids[w_pos - 2] } else { START_ID };
        let prev3 = if prev2 != START_ID && !word_sent_starts[w_pos - 2] && w_pos >= 3 { word_ids[w_pos - 3] } else { START_ID };
        let next1 = if w_pos + 1 < word_ids.len() && !word_sent_starts[w_pos + 1] { word_ids[w_pos + 1] } else { END_ID };
        let next2 = if next1 != END_ID && w_pos + 2 < word_ids.len() && !word_sent_starts[w_pos + 2] { word_ids[w_pos + 2] } else { END_ID };

        let (_orig_log, _orig_left_ord, _orig_right_ord) =
            decompressor.score_bidirectional_window(prev3, prev2, prev1, orig_id, next1, next2);

        let mut valid = Vec::new();
        for cand in cands {
            if !same_inflection_class(&lower, cand) {
                continue;
            }
            let Some(cand_id) = decompressor.get_word_id(cand) else {
                continue;
            };
            stats.candidates_checked += 1;
            let (cand_log, cand_left_ord, cand_right_ord) =
                decompressor.score_bidirectional_window(prev3, prev2, prev1, cand_id, next1, next2);

            // Require actual bigram+ support on both known sides (or at least one side at boundaries).
            let both_known = prev1 != START_ID && prev1 != UNK_ID && next1 != END_ID && next1 != UNK_ID;
            let has_support = if both_known {
                cand_left_ord >= 2 && cand_right_ord >= 2
            } else {
                cand_left_ord >= 2 || cand_right_ord >= 2
            };

            if has_support && cand_log >= min_log_prob {
                stats.candidates_accepted += 1;
                let trigram_bonus = if cand_left_ord >= 3 && cand_right_ord >= 3 { 4.0 } else { 1.0 };
                // Softly weight by N-gram likelihood without letting one ultra-common word dominate
                let weight = (cand_log / 4.0).exp().max(1e-6) * trigram_bonus;
                valid.push((cand.clone(), weight));
            }
        }

        if !valid.is_empty() {
            eligible.push((w_pos, valid));
        }
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen_replies: HashSet<String> = HashSet::new();
    seen_replies.insert(reply.clone());

    for _v in 0..variants {
        if eligible.is_empty() {
            stats.fallback_to_orig += 1;
            out.push(sample.clone());
            continue;
        }

        let target_swaps = ((eligible.len() as f64) * swap_rate).round().max(1.0) as usize;
        let mut order: Vec<usize> = (0..eligible.len()).collect();
        order.shuffle(&mut rng);

        let mut chosen: HashMap<usize, String> = HashMap::new();
        let mut used_w_pos: HashSet<usize> = HashSet::new();

        for idx in order {
            if chosen.len() >= target_swaps {
                break;
            }
            let (w_pos, ref cands) = eligible[idx];
            // Avoid swapping adjacent words so N-gram window assumptions hold
            if (w_pos > 0 && used_w_pos.contains(&(w_pos - 1))) || used_w_pos.contains(&(w_pos + 1)) {
                continue;
            }
            // Weighted random pick among N-gram-validated synonyms
            let total_w: f64 = cands.iter().map(|(_, w)| *w).sum();
            let mut r = rng.r#gen::<f64>() * total_w.max(1e-12);
            let mut picked = &cands[0].0;
            for (cand, w) in cands {
                r -= *w;
                if r <= 0.0 {
                    picked = cand;
                    break;
                }
            }
            chosen.insert(word_span_indices[w_pos], picked.clone());
            used_w_pos.insert(w_pos);
        }

        if chosen.is_empty() {
            stats.fallback_to_orig += 1;
            out.push(sample.clone());
            continue;
        }

        let mut new_reply = String::with_capacity(reply.len() + 16);
        for (span_idx, sp) in spans.iter().enumerate() {
            let orig_slice = &reply[sp.start..sp.end];
            if let Some(rep) = chosen.get(&span_idx) {
                new_reply.push_str(&match_case(orig_slice, rep));
            } else {
                new_reply.push_str(orig_slice);
            }
        }

        // Re-tokenize reply and ensure it still fits within max_seq_len
        let mut target_encoded = tokenizer.encode(&new_reply);
        target_encoded.push(EOS_TOKEN);
        if target_encoded.len() > max_seq_len
            || orig_input_len + language_separator_len + target_encoded.len() > max_seq_len
        {
            stats.fallback_to_orig += 1;
            out.push(sample.clone());
            continue;
        }

        if seen_replies.insert(new_reply.clone()) {
            stats.swaps_made += chosen.len();
        }
        target_encoded.resize(max_seq_len, PAD_TOKEN);

        let mut var_sample = sample.clone();
        var_sample.target_labels = target_encoded;
        var_sample.pair.1 = new_reply;
        out.push(var_sample);
    }

    (out, stats)
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<()> {
    let args = Args::parse();

    println!("==========================================================");
    println!("   Yumon Cache 4x Augmenter (N-Gram-Validated Synonyms)   ");
    println!("==========================================================");
    println!("Input cache:   {}", args.input.display());
    println!("Output cache:  {}", args.output.display());
    println!("Decompressor:  {}", args.decompressor.display());
    println!("Variants:      1 original + {} augmented ({}x)", args.variants, 1 + args.variants);
    println!("Swap scope:    reply only (pair.1)");
    println!("Swap rate:     {:.0}% of eligible content words", args.swap_rate * 100.0);

    ensure!(args.input.exists(), "Input cache not found: {}", args.input.display());
    if args.output.exists() {
        if args.force {
            std::fs::remove_file(&args.output)?;
        } else {
            anyhow::bail!("{} already exists; pass --force to overwrite", args.output.display());
        }
    }

    let in_meta = read_metadata(&args.input)?;
    ensure!(
        in_meta.objective == CacheObjective::PromptReply && in_meta.stage == TrainingStage::Language,
        "Expected PromptReply/Language cache, got {:?}/{:?}",
        in_meta.objective,
        in_meta.stage
    );
    let total_input = args.limit.map_or(in_meta.samples, |l| l.min(in_meta.samples));
    let expected_output = total_input * (1 + args.variants);
    println!("Input samples: {} -> Output samples: {}", total_input, expected_output);

    let tokenizer = TokenizerKind::Bpe(BpeTokenizer::load(&args.tokenizer)?);
    let language_separator_len = tokenizer.encode(language_separator_for(&tokenizer)).len();

    // 1. Load or train NGramDecompressor
    let t_dec = Instant::now();
    let decompressor = if args.decompressor.exists() {
        println!("\n[1/3] Loading NGramDecompressor from {} ...", args.decompressor.display());
        NGramDecompressor::load_from_file(&args.decompressor)?
    } else {
        println!(
            "\n[1/3] Training {}-gram NGramDecompressor on {} ...",
            args.order,
            args.input.display()
        );
        let mut dec = NGramDecompressor::new(args.order);
        let scanned = dec.train_on_cache(&args.input, None)?;
        println!(
            "Trained on {} samples ({} unique words, {} bigrams, {} trigrams) in {:.1}s",
            scanned,
            dec.vocab_size(),
            dec.bigrams.len(),
            dec.trigrams.len(),
            t_dec.elapsed().as_secs_f64()
        );
        dec.save_to_file(&args.decompressor)?;
        println!("Saved NGramDecompressor to {}", args.decompressor.display());
        dec
    };
    println!(
        "NGramDecompressor ready ({} words, {:.1}s)",
        decompressor.vocab_size(),
        t_dec.elapsed().as_secs_f64()
    );

    // 2. Build synonym table
    println!("\n[2/3] Building curated + mutual-confirmed thesaurus synonym table...");
    let synonyms = SynonymTable::build(&decompressor);
    println!("Synonym table ready: {} swappable words, {} protected words", synonyms.map.len(), synonyms.protected.len());

    // 3. Stream, augment in parallel batches, and stream-write
    println!("\n[3/3] Augmenting cache...");
    let pb = ProgressBar::new(total_input as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({per_sec}, ETA {eta})")
            .unwrap()
            .progress_chars("#>-"),
    );

    let mut writer = StreamingCacheWriter::create(
        &args.output,
        &tokenizer,
        in_meta.stage,
        in_meta.max_seq_len,
        args.seed,
        expected_output,
        in_meta.objective,
        in_meta.order.as_deref(),
    )?;

    let total_swaps = AtomicUsize::new(0);
    let total_checked = AtomicUsize::new(0);
    let total_accepted = AtomicUsize::new(0);
    let total_fallbacks = AtomicUsize::new(0);
    let mut previews_printed = 0usize;
    let mut batch: Vec<(usize, Sample)> = Vec::with_capacity(args.batch_size);
    let mut idx_counter = 0usize;
    let started = Instant::now();

    let flush_batch = |batch: &mut Vec<(usize, Sample)>,
                       writer: &mut StreamingCacheWriter,
                       previews_printed: &mut usize|
     -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let results: Vec<(Vec<Sample>, AugmentationStats)> = batch
            .par_iter()
            .map(|(idx, sample)| {
                let sample_seed = args.seed ^ ((*idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
                augment_reply_variants(
                    sample,
                    &tokenizer,
                    &decompressor,
                    &synonyms,
                    in_meta.max_seq_len,
                    language_separator_len,
                    args.variants,
                    args.swap_rate,
                    args.min_log_prob,
                    sample_seed,
                )
            })
            .collect();

        for (group, st) in results {
            total_swaps.fetch_add(st.swaps_made, Ordering::Relaxed);
            total_checked.fetch_add(st.candidates_checked, Ordering::Relaxed);
            total_accepted.fetch_add(st.candidates_accepted, Ordering::Relaxed);
            total_fallbacks.fetch_add(st.fallback_to_orig, Ordering::Relaxed);

            if *previews_printed < args.previews && group.len() > 1 {
                *previews_printed += 1;
                pb.suspend(|| {
                    println!("\n--- Sample Preview {}/{} ---", *previews_printed, args.previews);
                    println!("  Prompt:   {}", group[0].pair.0.replace('\n', " "));
                    println!("  Original: {}", group[0].pair.1.replace('\n', " "));
                    for (vi, var) in group.iter().skip(1).enumerate() {
                        println!("  Var {}:    {}", vi + 1, var.pair.1.replace('\n', " "));
                    }
                });
            }

            for s in group {
                writer.write_sample(&s)?;
            }
        }
        pb.inc(batch.len() as u64);
        batch.clear();
        Ok(())
    };

    stream_samples_lenient(&args.input, args.limit, |sample| {
        batch.push((idx_counter, sample));
        idx_counter += 1;
        if batch.len() >= args.batch_size {
            flush_batch(&mut batch, &mut writer, &mut previews_printed)?;
        }
        Ok(())
    })?;
    flush_batch(&mut batch, &mut writer, &mut previews_printed)?;
    pb.finish_with_message("Done");

    let out_meta = writer.finish()?;
    let elapsed = started.elapsed().as_secs_f64();
    let out_mib = std::fs::metadata(&args.output)?.len() as f64 / 1048576.0;
    let checked = total_checked.load(Ordering::Relaxed);
    let accepted = total_accepted.load(Ordering::Relaxed);
    let swaps = total_swaps.load(Ordering::Relaxed);
    let fallbacks = total_fallbacks.load(Ordering::Relaxed);

    println!("\n==========================================================");
    println!("Augmentation complete in {:.1}s!", elapsed);
    println!("  Output file:       {} ({:.1} MiB)", args.output.display(), out_mib);
    println!("  Total samples:     {}", out_meta.samples);
    println!("  Total word swaps:  {} ({:.2} swaps/variant avg)", swaps, swaps as f64 / (total_input * args.variants).max(1) as f64);
    println!(
        "  N-gram acceptance: {}/{} ({:.1}%)",
        accepted,
        checked,
        if checked > 0 { 100.0 * accepted as f64 / checked as f64 } else { 0.0 }
    );
    println!("  Orig fallbacks:    {}", fallbacks);
    println!("==========================================================");

    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {
    eprintln!("augment_cache requires a native build.");
}
