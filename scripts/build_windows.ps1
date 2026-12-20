<#
.SYNOPSIS
    Builds a standalone Windows StockfishOverlay.exe with Stockfish bundled inside.
.DESCRIPTION
    1. Downloads the latest official Stockfish Windows binary into bin\stockfish.exe if missing.
    2. Installs Python dependencies and PyInstaller if needed.
    3. Runs PyInstaller using StockfishOverlay.spec to produce dist\StockfishOverlay.exe.
#>

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$BinDir = Join-Path $RepoRoot "bin"
$StockfishExe = Join-Path $BinDir "stockfish.exe"

if (-not (Test-Path $StockfishExe)) {
    Write-Host "Downloading official Stockfish Windows binary..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

    $Headers = @{ "User-Agent" = "StockfishOverlay-Build" }
    if ($env:GITHUB_TOKEN) {
        $Headers["Authorization"] = "Bearer $env:GITHUB_TOKEN"
    }

    $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/official-stockfish/Stockfish/releases/latest" -Headers $Headers
    $PreferredNames = @(
        "stockfish-windows-x86-64-universal.zip",
        "stockfish-windows-x86-64-sse41-popcnt.zip",
        "stockfish-windows-x86-64-avx2.zip",
        "stockfish-windows-x86-64.zip"
    )

    $Asset = $null
    foreach ($Name in $PreferredNames) {
        $Asset = $Release.assets | Where-Object { $_.name -eq $Name } | Select-Object -First 1
        if ($Asset) { break }
    }
    if (-not $Asset) {
        $Asset = $Release.assets | Where-Object { $_.name -like "stockfish-windows-x86-64*.zip" } | Select-Object -First 1
    }
    if (-not $Asset) {
        throw "Could not find a Windows x86-64 Stockfish asset in the latest official release."
    }

    Write-Host "Using release asset: $($Asset.name)" -ForegroundColor Green
    $TempDir = Join-Path $env:TEMP ("stockfish_dl_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
    $ZipPath = Join-Path $TempDir $Asset.name
    $ExtractDir = Join-Path $TempDir "extracted"

    try {
        Invoke-WebRequest -Uri $Asset.browser_download_url -OutFile $ZipPath
        Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force
        $FoundExe = Get-ChildItem -Path $ExtractDir -Recurse -Filter "*.exe" | Select-Object -First 1
        if (-not $FoundExe) {
            throw "Downloaded Stockfish archive did not contain an .exe binary."
        }
        Copy-Item -Path $FoundExe.FullName -Destination $StockfishExe -Force
        Write-Host "Saved Stockfish binary to $StockfishExe" -ForegroundColor Green
    } finally {
        Remove-Item -Recurse -Force $TempDir -ErrorAction SilentlyContinue
    }
} else {
    Write-Host "Using existing $StockfishExe" -ForegroundColor Green
}

Write-Host "Building dist\StockfishOverlay.exe with PyInstaller..." -ForegroundColor Cyan
python -m PyInstaller --clean --noconfirm StockfishOverlay.spec

$OutputExe = Join-Path $RepoRoot "dist\StockfishOverlay.exe"
if (-not (Test-Path $OutputExe)) {
    throw "Build failed: $OutputExe was not produced."
}

$SizeMB = [math]::Round((Get-Item $OutputExe).Length / 1MB, 1)
Write-Host "Success! Built $OutputExe ($SizeMB MB)" -ForegroundColor Green
