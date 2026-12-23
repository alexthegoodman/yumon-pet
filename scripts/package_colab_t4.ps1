<#
.SYNOPSIS
    Packages only the files needed for Yumon decoder T4 training on Google Colab.

.DESCRIPTION
    Creates a clean tar archive containing only:
      - python-train/ (dec_data.py, dec_model.py, train_dec.py, generate_dec.py, test_dec.py, requirements.txt)
      - configs/decoder-base/yumon-newbird-t4.json (override with -Config)
      - yumon_bpe/tokenizer.json
      - training-cache/massive-512-4x/pretrain/samples.bin (skip with -CodeOnly)

    Defaults to an uncompressed .tar because samples.bin is already zstd-compressed,
    making packaging near-instant. Pass -Gzip for a .tar.gz archive.

.EXAMPLE
    .\scripts\package_colab_t4.ps1

.EXAMPLE
    .\scripts\package_colab_t4.ps1 -CodeOnly -Gzip
#>
param(
    [string]$Config = "configs/decoder-base/yumon-talkbird-short-tiny-mhc-dca.json",
    [string]$Output = "",
    [switch]$CodeOnly,
    [switch]$Gzip
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ConfigPath = Join-Path $RepoRoot $Config
if (-not (Test-Path $ConfigPath)) {
    throw "Config not found: $ConfigPath"
}

$CfgJson = Get-Content $ConfigPath -Raw | ConvertFrom-Json
$CacheRel = ($CfgJson.cache -replace '\\', '/')
$TokRel = ($CfgJson.tokenizer -replace '\\', '/')
if (Test-Path (Join-Path $RepoRoot $TokRel) -PathType Container) {
    $TokRel = "$TokRel/tokenizer.json"
}

$Files = @(
    "python-train/dec_data.py",
    "python-train/dec_model.py",
    "python-train/train_dec.py",
    "python-train/generate_dec.py",
    "python-train/test_dec.py",
    "python-train/requirements.txt",
    ($Config -replace '\\', '/'),
    $TokRel
)

if (-not $CodeOnly) {
    $Files += $CacheRel
}

foreach ($rel in $Files) {
    $full = Join-Path $RepoRoot $rel
    if (-not (Test-Path $full -PathType Leaf)) {
        throw "Required file missing: $full"
    }
}

if (-not $Output) {
    $Name = if ($CodeOnly) { "yumon-colab-t4-code" } else { "yumon-colab-t4" }
    $Ext = if ($Gzip) { ".tar.gz" } else { ".tar" }
    $Output = Join-Path $RepoRoot "dist\$Name$Ext"
} elseif (-not [System.IO.Path]::IsPathRooted($Output)) {
    $Output = Join-Path $RepoRoot $Output
}

$OutDir = Split-Path -Parent $Output
if (-not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir | Out-Null
}
if (Test-Path $Output) {
    Remove-Item $Output -Force
}

$TarFlags = if ($Gzip) { "-czf" } else { "-cf" }
$TarArgs = @($TarFlags, $Output, "-C", $RepoRoot) + $Files

Write-Host "Creating $Output ..."
& tar.exe @TarArgs
if ($LASTEXITCODE -ne 0) {
    throw "tar.exe failed with exit code $LASTEXITCODE"
}

$SizeMB = [math]::Round((Get-Item $Output).Length / 1MB, 2)
Write-Host "Done: $Output ($SizeMB MB)"
Write-Host "Contents:"
& tar.exe -tf $Output
