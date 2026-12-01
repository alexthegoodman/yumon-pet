// Procedural ML Architecture Gherkin IR: closed-template neural network specs
// across 8 families (MLP, CNN/ResNet, Transformer Decoder, Transformer Encoder,
// Looped/MoE Transformer, VAE, Diffusion UNet, GNN).
//
//   node scripts/gherkin/ml_arch.mjs --out training-cache/gherkin-ml-arch --count 10000
//   node scripts/gherkin/ml_arch.mjs --out training-cache/gherkin-ml-arch-test --count 400 --themes test --seed 7
import { int, pick, chance, cap, sc, maybe, runGherkinGenerator } from "./lib.mjs";

const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "{pitch}",
  "h.background": "Background:",
  "t.stem": "Scenario: Input stem",
  "t.backbone": "Scenario: Core {family} block",
  "t.attn": "Scenario: Attention and gating",
  "t.moe": "Scenario: Mixture of experts routing",
  "t.loop": "Scenario: Recurrent depth loop",
  "t.latent": "Scenario: Latent bottleneck",
  "t.skip": "Scenario: Skip and residual wiring",
  "t.head": "Scenario: Output head and loss",
  "t.train": "Scenario: Optimization schedule",
  "g.task": "the task is {task}",
  "g.input": "the input tensor has shape {in_shape}",
  "g.output": "the output tensor has shape {out_shape}",
  "g.norm": "normalization uses {norm}",
  "g.act": "activations use {act}",
  "g.loss": "the training loss is {loss}",
  "g.opt": "the optimizer is {opt} with learning rate {lr}",
  "g.depth": "the backbone repeats {layers} blocks at width {width}",
  "w.forward": "a batch enters the {stage}",
  "w.route": "tokens enter the {stage}",
  "w.sample": "the model samples a latent vector",
  "w.step": "training runs for {epochs} epochs",
  "t_.proj": "a {proj} layer maps features to {width} channels",
  "t_.conv": "a {k}x{k} convolution with stride {stride} extracts local patterns",
  "t_.attn": "{heads} attention heads operate with {pos} position encoding",
  "t_.ffn": "an mlp expands width by {mult}x with {act}",
  "t_.resid": "a residual add merges the branch back into the stream",
  "t_.gate": "an elementwise gate scales the attention output",
  "t_.router": "top-{topk} routing dispatches each token across {experts} experts",
  "t_.loop_pass": "the core block runs {passes} passes with {inject} injection",
  "t_.kl": "a linear head predicts mean and log-variance of size {latent}",
  "t_.time": "sinusoidal timestep embeddings condition every block",
  "t_.graph": "message passing aggregates {hops}-hop neighbor features",
  "t_.head_out": "a {head_type} head produces {out_shape}",
  "t_.sched": "cosine decay lowers learning rate from {lr} to {lr_min} with {wd} weight decay",
};

const POOLS = {
  train: {
    tasks: ["image classification", "text generation", "sequence tagging", "tabular regression", "audio denoising", "graph node classification", "image reconstruction", "time series forecasting"],
    prefixes: ["tiny", "swift", "cobalt", "amber", "prism", "atlas", "pulse", "lumen", "vector", "crest"],
    suffixes: ["net", "former", "core", "stack", "flow", "block", "craft", "beam"],
  },
  test: {
    tasks: ["point cloud segmentation", "protein contact prediction", "speech intent detection", "satellite change detection"],
    prefixes: ["quartz", "velvet", "beacon", "cipher", "saffron", "tundra"],
    suffixes: ["arch", "mind", "weave", "graph"],
  },
};

const KINDS = ["mlp", "cnn", "transformer_dec", "transformer_enc", "moe_loop", "vae", "diffusion_unet", "gnn"];

await runGherkinGenerator({
  title: "Procedural ML Architecture Gherkin IR",
  repo: "procedural-ml-arch",
  defaultOut: "training-cache/gherkin-ml-arch",
  steps: STEPS,
  kinds: KINDS,
  pools: POOLS,
  buildFeature(kind, pool) {
    const task = pick(pool.tasks);
    const name = `${cap(pick(pool.prefixes))}${cap(pick(pool.suffixes))}`;
    const width = pick([64, 128, 256, 384, 512]);
    const layers = pick([2, 4, 6, 8, 12]);
    const heads = pick([4, 8, 12]);
    const norm = pick(["rmsnorm", "layernorm", "batchnorm", "groupnorm"]);
    const act = pick(["gelu", "silu", "relu2", "swiglu"]);
    const opt = pick(["adamw", "lion", "sgd with momentum"]);
    const lr = pick(["1e-3", "3e-4", "1e-4"]);
    const lr_min = pick(["1e-5", "1e-6"]);
    const wd = pick(["0.01", "0.05", "0.1"]);

    const shapeMap = {
      mlp: ["[batch, 64]", "[batch, 10]"],
      cnn: ["[batch, 3, 64, 64]", "[batch, 100]"],
      transformer_dec: ["[batch, 512]", "[batch, 512, 8192]"],
      transformer_enc: ["[batch, 256]", "[batch, 256, 16]"],
      moe_loop: ["[batch, 512]", "[batch, 512, 8192]"],
      vae: ["[batch, 3, 64, 64]", "[batch, 3, 64, 64]"],
      diffusion_unet: ["[batch, 4, 32, 32]", "[batch, 4, 32, 32]"],
      gnn: ["[nodes, 32]", "[nodes, 8]"],
    };
    const [in_shape, out_shape] = shapeMap[kind];
    const loss =
      kind === "vae" ? "reconstruction mse plus kl divergence" :
      kind === "diffusion_unet" ? "noise prediction mse" :
      task.includes("regression") || task.includes("forecasting") ? "huber loss" : "cross entropy";

    const s = {
      name,
      pitch: `${kind.replace("_", " ")} architecture for ${task}`,
      family: kind.replace("_", " "),
      task,
      in_shape,
      out_shape,
      norm,
      act,
      loss,
      opt,
      lr,
      lr_min,
      wd,
      layers,
      width,
      heads,
      pos: pick(["rope", "alibi", "learned absolute"]),
      mult: pick([2, 3, 4]),
      k: pick([3, 5]),
      stride: pick([1, 2]),
      proj: kind === "cnn" || kind === "diffusion_unet" ? "conv2d" : kind.includes("transformer") || kind === "moe_loop" ? "token embedding" : "linear",
      topk: pick([1, 2]),
      experts: pick([4, 8, 16]),
      passes: pick([2, 3, 4]),
      inject: pick(["add_norm", "gated_residual"]),
      latent: pick([32, 64, 128]),
      hops: pick([2, 3]),
      head_type: kind === "cnn" || kind === "mlp" ? "global pool and linear" : kind === "vae" || kind === "diffusion_unet" ? "upsample conv" : "linear projection",
      epochs: pick([10, 20, 40, 80]),
      stage: "backbone",
    };

    const bg = [
      ["g.task", s],
      ["g.input", s],
      ["g.output", s],
      ["g.depth", s],
      ["g.norm", s],
      ["g.act", s],
      ["g.loss", s],
      ...maybe(0.7, ["g.opt", s]),
    ];

    const rules = [
      sc(["t.stem", s], [], [["w.forward", { stage: "input stem" }]], [["t_.proj", s]]),
    ];

    if (kind === "cnn" || kind === "diffusion_unet") {
      rules.push(sc(["t.backbone", s], [], [["w.forward", { stage: "encoder stage" }]], [["t_.conv", s], ["t_.resid", s]]));
    }
    if (kind === "transformer_dec" || kind === "transformer_enc" || kind === "moe_loop") {
      rules.push(sc(["t.attn", s], [], [["w.forward", { stage: "attention block" }]], [["t_.attn", s], ...maybe(0.6, ["t_.gate", s]), ["t_.ffn", s], ["t_.resid", s]]));
    }
    if (kind === "moe_loop") {
      rules.push(
        sc(["t.moe", s], [], [["w.route", { stage: "moe layer" }]], [["t_.router", s], ["t_.ffn", s]]),
        sc(["t.loop", s], [], [["w.forward", { stage: "looped core" }]], [["t_.loop_pass", s]])
      );
    }
    if (kind === "mlp") {
      rules.push(sc(["t.backbone", s], [], [["w.forward", { stage: "dense block" }]], [["t_.ffn", s], ["t_.resid", s]]));
    }
    if (kind === "vae") {
      rules.push(sc(["t.latent", s], [], [["w.sample", s]], [["t_.kl", s], ["t_.resid", s]]));
    }
    if (kind === "diffusion_unet") {
      rules.push(sc(["t.skip", s], [], [["w.forward", { stage: "unet decoder" }]], [["t_.time", s], ["t_.resid", s]]));
    }
    if (kind === "gnn") {
      rules.push(sc(["t.backbone", s], [], [["w.forward", { stage: "graph layer" }]], [["t_.graph", s], ["t_.resid", s]]));
    }

    rules.push(
      sc(["t.head", s], [], [["w.forward", { stage: "output head" }]], [["t_.head_out", s]]),
      sc(["t.train", s], [], [["w.step", s]], [["t_.sched", s]])
    );

    return {
      domain: `${kind}:${task}`,
      head: [["h.feature", s], ...(chance(0.9) ? [["h.pitch", s]] : [])],
      bg,
      rules,
      fixed: 1,
    };
  },
});
