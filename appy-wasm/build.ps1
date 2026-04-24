# build.ps1 — compile Appy to WASM and stage assets for serving
# Usage: .\build.ps1            (release build)
#        .\build.ps1 -Dev       (dev build, faster compile, bigger bundle)
#        .\build.ps1 -Serve     (build then start dev server on :8080)

param(
    [switch]$Dev,
    [switch]$Serve
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

Write-Host "── Appy WASM build ──" -ForegroundColor Cyan

# 1. Ensure wasm-bindgen-cli is installed
$wbg = Get-Command wasm-bindgen -ErrorAction SilentlyContinue
if (-not $wbg) {
    Write-Host "Installing wasm-bindgen-cli..." -ForegroundColor Yellow
    cargo install wasm-bindgen-cli --version 0.2.118
}

# 2. Ensure wasm32 target is available
rustup target add wasm32-unknown-unknown 2>&1 | Out-Null

# 3. Copy RO_Kis.glb from ../source/ into ./assets/models/
$assetsDir = Join-Path $root "assets\models"
if (-not (Test-Path $assetsDir)) { New-Item -ItemType Directory -Force -Path $assetsDir | Out-Null }
$srcGlb = Join-Path $root "..\source\RO_Kis.glb"
$dstGlb = Join-Path $assetsDir "RO_Kis.glb"
if ((Test-Path $srcGlb) -and (-not (Test-Path $dstGlb))) {
    Copy-Item $srcGlb $dstGlb
    Write-Host "Copied RO_Kis.glb into assets/models/" -ForegroundColor Green
}

# 4. Cargo build
$cargoFlag = if ($Dev) { "" } else { "--release" }
$targetDir = if ($Dev) { "debug" } else { "release" }
Write-Host "Cargo build (profile=$targetDir)..." -ForegroundColor Yellow
cargo build --target wasm32-unknown-unknown $cargoFlag

# 5. wasm-bindgen
$wasmPath = Join-Path $root "target\wasm32-unknown-unknown\$targetDir\appy.wasm"
$pkgDir = Join-Path $root "pkg"
if (-not (Test-Path $pkgDir)) { New-Item -ItemType Directory -Force -Path $pkgDir | Out-Null }
wasm-bindgen --out-dir $pkgDir --target web --no-typescript $wasmPath
Write-Host "WASM bindings emitted to pkg/" -ForegroundColor Green

# 6. Serve if requested
if ($Serve) {
    Write-Host "Serving on http://localhost:8080 (Ctrl+C to stop)..." -ForegroundColor Cyan
    python -m http.server 8080
}
