# Generates all Yumon Studio procedural datasets and packs samples.bin caches.
# Usage: .\scripts\build_studio_caches.ps1 [-Count 10000] [-SkipPack]
param(
  [int]$Count = 10000,
  [switch]$SkipPack
)

$ErrorActionPreference = "Stop"

Write-Host "=== 1. Generating Gherkin IR datasets ($Count per domain) ==="
node scripts/gherkin/generate.mjs --mode api --out training-cache/gherkin-crud-api --count $Count --context 512 --min-tokens 128
node scripts/gherkin/generate.mjs --mode ui  --out training-cache/gherkin-ui-logic --count $Count --context 512 --min-tokens 128
node scripts/gherkin/game_logic.mjs --out training-cache/gherkin-game --count $Count --context 512
node scripts/gherkin/idea.mjs --out training-cache/gherkin-idea --count $Count --context 512
node scripts/gherkin/ml_arch.mjs --out training-cache/gherkin-ml-arch --count $Count --context 512
node scripts/gherkin/short_article.mjs --out training-cache/gherkin-article --count $Count --context 512
node scripts/gherkin/motion_video.mjs --out training-cache/gherkin-motion --count $Count --context 512
# 3D assets are a 1024-context fine-tune: procedural recipes plus the ThreeJS-3D-GLB-Assets import
# (threejs_fetch.mjs -> threejs_extract.mjs -> asset_3d_import.mjs --out training-cache/gherkin-3d-v3-threejs)
# when it has been built. Grammar v3 (asset_3d_ir.mjs); the v2 sets stay in gherkin-3d*.
$threejs = "training-cache/gherkin-3d-v3-threejs/units.jsonl"
if (Test-Path $threejs) {
  node scripts/gherkin/asset_3d.mjs --out training-cache/gherkin-3d-v3 --count $Count --context 1024 --import $threejs
} else {
  Write-Host "No $threejs (run asset_3d_import.mjs); gherkin-3d-v3 is procedural only."
  node scripts/gherkin/asset_3d.mjs --out training-cache/gherkin-3d-v3 --count $Count --context 1024
}

# 3D planner: gherkin-3d-v3 cut to header + scenario titles (plan.mjs; needs the v3 -test sets,
# also writes gherkin-3d-plan-test and configs/studio/plan-eval/asset_3d.json).
node scripts/gherkin/plan.mjs --domain asset_3d

Write-Host "=== 2. Generating Non-Gherkin & Router datasets ($Count per domain) ==="
node scripts/non_gherkin/generate.mjs --task router --out training-cache/ng-router --count $Count --context 512
node scripts/non_gherkin/generate.mjs --task summarizer --out training-cache/ng-summarizer --count $Count --context 512
node scripts/non_gherkin/generate.mjs --task extractor --out training-cache/ng-extractor --count $Count --context 512
node scripts/non_gherkin/generate.mjs --task categorizer --out training-cache/ng-categorizer --count $Count --context 512

if ($SkipPack) {
  Write-Host "Skipping cache_samples (-SkipPack)."
  exit 0
}

Write-Host "=== 3. Packing samples.bin caches ==="
$dirs = @(
  "gherkin-crud-api", "gherkin-ui-logic", "gherkin-game",
  "gherkin-idea", "gherkin-ml-arch", "gherkin-article",
  "gherkin-motion", "gherkin-3d-v3", "gherkin-3d-plan",
  "ng-router", "ng-summarizer", "ng-extractor", "ng-categorizer"
)

foreach ($d in $dirs) {
  Write-Host "Packing training-cache/$d/samples.bin..."
  $len = if ($d -eq "gherkin-3d-v3") { 1024 } else { 512 }
  cargo run --release --bin cache_samples -- --files "training-cache/$d/units.jsonl" --kind pseudo-code --output "training-cache/$d/samples.bin" --max-seq-len $len --force
}

Write-Host "=== Done! ==="
