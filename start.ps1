# Launch the local workspace from any working directory.
param([switch]$Legacy)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
    if (-not (Test-Path $python)) { throw "Create venv and install requirements.txt first. See README.md." }
    if (-not (Test-Path "frontend\node_modules")) {
        npm.cmd --prefix frontend ci
        if ($LASTEXITCODE) { throw "npm ci failed" }
    }
    npm.cmd --prefix frontend run build
    if ($LASTEXITCODE) { throw "Frontend build failed" }
    $previous = $env:MRI_MODEL
    try {
        if ($Legacy) { $env:MRI_MODEL = "legacy" }
        Write-Host "Open http://127.0.0.1:5000 after the model is ready."
        & $python -m backend.app
    } finally { $env:MRI_MODEL = $previous }
} finally { Pop-Location }
