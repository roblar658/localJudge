Set-Location $PSScriptRoot
$exe = Join-Path $PSScriptRoot "target\release\local-judge.exe"
if (-not (Test-Path $exe)) {
    Write-Host "Bygger LocalJudge (første gang tar ca. 1 minutt)..." -ForegroundColor Cyan
    cargo build --release --bin local-judge
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Bygging feilet!" -ForegroundColor Red
        exit 1
    }
}
Start-Process $exe
