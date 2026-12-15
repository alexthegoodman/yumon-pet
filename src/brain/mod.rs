#![allow(warnings)]

pub mod model;
pub mod decoder_model;
pub mod safetensors_loader;
pub type WgpuInferenceBackend = burn_cubecl::CubeBackend<cubecl::wgpu::WgpuRuntime, f32, i32, u32>;
pub mod jl;
pub mod ngrammer;
pub mod engram;
pub mod looped;
pub mod dca;
pub mod grow;
pub mod batch_probe;
pub mod blt;
pub use decoder_model::KvCache;
pub mod reference_model;
pub mod xlstm_model;
pub mod mamba2_model;
pub mod moe_model;
pub mod adaptive_depth;
pub mod wiki;
pub mod train;
pub mod tokenizer;
pub mod bpe;
pub mod mdx;
pub mod chart;
pub mod pdf;
pub mod samples;
#[cfg(not(target_arch = "wasm32"))]
pub mod sample_cache;
#[cfg(not(target_arch = "wasm32"))]
pub mod sample_order;
#[cfg(not(target_arch = "wasm32"))]
pub mod code_corpus;
#[cfg(not(target_arch = "wasm32"))]
pub mod kilo;
#[cfg(not(target_arch = "wasm32"))]
pub mod kilo_vocab;
#[cfg(not(target_arch = "wasm32"))]
pub use kilo_vocab::KiloVocab;
#[cfg(not(target_arch = "wasm32"))]
pub mod yumon_talk;
#[cfg(not(target_arch = "wasm32"))]
pub mod decompressor;
#[cfg(not(target_arch = "wasm32"))]
pub use decompressor::NGramDecompressor;
#[cfg(not(target_arch = "wasm32"))]
pub mod code_complexity;
#[cfg(not(target_arch = "wasm32"))]
pub mod code_curriculum;
#[cfg(not(target_arch = "wasm32"))]
pub mod code_data;
pub mod code_documented;
#[cfg(not(target_arch = "wasm32"))]
pub mod code_docs;
#[cfg(not(target_arch = "wasm32"))]
pub mod loss_stats;
#[cfg(not(target_arch = "wasm32"))]
pub mod adaptive_loss;
#[cfg(not(target_arch = "wasm32"))]
pub mod optimizers;
pub mod model_summary;
pub mod keywords;
pub mod fixer;
pub mod loader;
mod loading;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod loading_tests;
pub mod flash_attn;
pub mod selective_attn;
pub mod classic_attn;
pub mod sentiment;
pub mod chats;
#[cfg(not(target_arch = "wasm32"))]
pub mod am_distill;

// Re-export tokenizer for convenience
pub use tokenizer::{Tokenizer, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN};


// ─── Context vector layout ────────────────────────────────────────────────────
//
// At each LSTM timestep, a context vector is concatenated with the token embedding:
//
//   context = [class_probs: 100, emote_probs: 7, user_emote_onehot: 7] = 114 dims
//
// This tells the LSTM *what Yumon sees* and *what the user is feeling*.

use crate::vision::{CIFAR_CLASSES, EMOTE_CLASSES};

// pub const CONTEXT_DIMS: usize = CIFAR_CLASSES + EMOTE_CLASSES + EMOTE_CLASSES;
// = 100 + 7 + 7 = 114
