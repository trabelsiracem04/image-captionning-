# Start the FastAPI backend and the Vite dev server together.
# Usage: powershell -ExecutionPolicy Bypass -File scripts/run_web.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Python environment not found at $python"
}

$frontend = Join-Path $root "web\frontend"
if (-not (Test-Path (Join-Path $frontend "node_modules"))) {
    Write-Host "Installing frontend dependencies..."
    Push-Location $frontend
    npm install
    Pop-Location
}

$backend = Start-Process -FilePath $python `
    -ArgumentList @("-m", "uvicorn", "web.backend.app.main:app", "--host", "127.0.0.1", "--port", "8000") `
    -WorkingDirectory $root -PassThru

$ui = Start-Process -FilePath "npm.cmd" `
    -ArgumentList @("run", "dev", "--", "--port", "5173") `
    -WorkingDirectory $frontend -PassThru

Write-Host ""
Write-Host "Backend API: http://127.0.0.1:8000/docs"
Write-Host "Web UI:      http://localhost:5173"
Write-Host "Press Ctrl+C to stop both."
Write-Host ""

try {
    Wait-Process -Id $backend.Id, $ui.Id
}
finally {
    Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $ui.Id -Force -ErrorAction SilentlyContinue
}
