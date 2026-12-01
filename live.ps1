# Smoke test AgentLens against a real model. This calls your provider and can cost money.
#
#   powershell -ExecutionPolicy Bypass -File .\live.ps1
#   powershell -ExecutionPolicy Bypass -File .\live.ps1 -Model groq:<model-name>
#   powershell -ExecutionPolicy Bypass -File .\live.ps1 -Model groq:<model-name> -KeyFile .env
#
# The key comes from the environment, from -KeyFile (a NAME=value file you already have), or
# from a hidden prompt. It stays in this process only and this script never writes or prints it.
param(
    [string]$Model,
    [string]$JudgeModel,
    [string]$KeyFile
)

Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Run start.ps1 -NoServe first to create the virtual environment." -ForegroundColor Red
    exit 2
}

# Only the one variable that is needed is taken from the file.
function Get-KeyFromFile([string]$path, [string]$name) {
    foreach ($line in Get-Content -LiteralPath $path) {
        if ($line -match "^\s*(?:export\s+)?$name\s*=(.*)$") {
            return $Matches[1].Trim().Trim('"', "'")
        }
    }
    return ""
}

$providers = @{
    openai    = @{ Package = "langchain_openai"; Key = "OPENAI_API_KEY" }
    anthropic = @{ Package = "langchain_anthropic"; Key = "ANTHROPIC_API_KEY" }
    groq      = @{ Package = "langchain_groq"; Key = "GROQ_API_KEY" }
    ollama    = @{ Package = "langchain_ollama"; Key = $null }
}

if ($KeyFile -and -not (Test-Path -LiteralPath $KeyFile -PathType Leaf)) {
    Write-Host "Key file '$KeyFile' was not found." -ForegroundColor Red
    exit 2
}

if (-not $Model) {
    Write-Host "Providers: openai, anthropic, groq, ollama"
    $Model = (Read-Host "Model as provider:model").Trim()
}
if (-not $JudgeModel) { $JudgeModel = $Model }

$addedKeys = @()
try {
    foreach ($spec in @($Model, $JudgeModel) | Select-Object -Unique) {
        $provider = ($spec -split ":", 2)[0]
        if (-not $providers.ContainsKey($provider)) {
            Write-Host "'$spec' must look like provider:model with one of the providers above." -ForegroundColor Red
            exit 2
        }
        $info = $providers[$provider]

        & $python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$($info.Package)') else 1)"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Installing the $provider package..."
            & $python -m pip install --quiet -e ".[$provider]"
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }

        $name = $info.Key
        if ($name -and -not [Environment]::GetEnvironmentVariable($name)) {
            if ($KeyFile) {
                $plain = Get-KeyFromFile $KeyFile $name
                $missing = "No value for $name in '$KeyFile'."
            }
            else {
                $secure = Read-Host "Paste your $name (hidden, not saved)" -AsSecureString
                $plain = [System.Net.NetworkCredential]::new("", $secure).Password.Trim()
                $missing = "No key entered."
            }
            if (-not $plain) {
                Write-Host $missing -ForegroundColor Red
                exit 2
            }
            [Environment]::SetEnvironmentVariable($name, $plain)
            $addedKeys += $name
        }
    }

    & $python scripts\live_smoke.py --model $Model --judge-model $JudgeModel
    $code = $LASTEXITCODE
}
finally {
    foreach ($name in $addedKeys) { [Environment]::SetEnvironmentVariable($name, $null) }
}
exit $code
