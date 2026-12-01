# Set up AgentLens, load the demo experiments and open the dashboard.
# Safe to run again: finished steps are skipped.
#
#   powershell -ExecutionPolicy Bypass -File .\start.ps1
param(
    [int]$Port = 8000,
    [switch]$NoServe
)

Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$agentlens = Join-Path $PSScriptRoot ".venv\Scripts\agentlens.exe"

function Assert-LastExit([string]$step) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "$step failed with exit code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

if (-not (Test-Path $python)) {
    Write-Host "Creating the virtual environment..."
    python -m venv .venv
    Assert-LastExit "Creating the virtual environment (is Python 3.11+ installed?)"
}

if (-not (Test-Path $agentlens)) {
    Write-Host "Installing AgentLens..."
    & $python -m pip install --quiet -e ".[dev]"
    Assert-LastExit "Installing AgentLens"
}

$dataset = "examples/support_agent/dataset.jsonl"
$evaluators = "examples/support_agent/evaluators.py"
$demo = [ordered]@{ baseline = "app"; improved = "app_improved"; degraded = "app_degraded" }
foreach ($name in $demo.Keys) {
    & $agentlens report --experiment $name 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) { continue }
    Write-Host "Running the demo experiment '$name'..."
    & $agentlens run --agent "examples/support_agent/graph.py:$($demo[$name])" `
        --dataset $dataset --evaluators $evaluators --name $name
    Assert-LastExit "The experiment '$name'"
}

if (-not (Test-Path "dashboard\dist\index.html")) {
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Write-Host "Building the dashboard..."
        if (-not (Test-Path "dashboard\node_modules")) {
            npm --prefix dashboard ci
            Assert-LastExit "Installing the dashboard packages"
        }
        npm --prefix dashboard run build
        Assert-LastExit "Building the dashboard"
    }
    else {
        Write-Host "npm was not found, so only the API will be served. Install Node.js 22.22 or newer."
    }
}

if ($NoServe) {
    Write-Host "Setup finished. Start the dashboard with: .venv\Scripts\agentlens.exe serve"
    exit 0
}

& $agentlens serve --port $Port
