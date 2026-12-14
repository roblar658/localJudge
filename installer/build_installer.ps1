$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "==> 1/3 Stopping any running LocalJudge processes..." -ForegroundColor Cyan
Stop-Process -Name "local-judge","kompress-judge" -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 400

Write-Host "==> 2/3 Building LocalJudge v1.4.0 (release) with icon and copyright metadata..." -ForegroundColor Cyan
cargo build --release --bin local-judge
if ($LASTEXITCODE -ne 0) {
    throw "cargo build failed with exit code $LASTEXITCODE"
}

$WixExe = (Get-Command wix -ErrorAction SilentlyContinue).Source
if (-not $WixExe) {
    $FallbackWix = Join-Path $env:USERPROFILE ".dotnet\tools\wix.exe"
    if (Test-Path $FallbackWix) {
        $WixExe = $FallbackWix
    } else {
        throw "WiX Toolset 4 (wix.exe) not found. Install with: dotnet tool install --global wix"
    }
}

$OutputMsi = Join-Path $ProjectRoot "installer\LocalJudge-Setup-1.4.0.msi"
if (Test-Path $OutputMsi) {
    Remove-Item $OutputMsi -Force
}

Write-Host "==> 3/3 Building Windows MSI installer ($OutputMsi)..." -ForegroundColor Cyan
& $WixExe build `
    -arch x64 `
    -ext WixToolset.UI.wixext `
    -ext WixToolset.Util.wixext `
    -o $OutputMsi `
    "installer\LocalJudge.wxs"

if ($LASTEXITCODE -ne 0) {
    throw "wix build failed with exit code $LASTEXITCODE"
}

$MsiInfo = Get-Item $OutputMsi
$SizeMB = [Math]::Round($MsiInfo.Length / 1MB, 2)
Write-Host ""
Write-Host "DONE! Installer created:" -ForegroundColor Green
Write-Host "  $($MsiInfo.FullName) ($SizeMB MB)" -ForegroundColor Green
