@echo off
cd /d "%~dp0"
if not exist "target\release\local-judge.exe" (
    echo Bygger LocalJudge (forste gang tar ca. 1 minutt)...
    cargo build --release --bin local-judge
    if errorlevel 1 (
        echo Bygging feilet!
        pause
        exit /b 1
    )
)
start "" "target\release\local-judge.exe"
