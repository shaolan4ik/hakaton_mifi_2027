param(
    [switch]$Replay,
    [ValidateRange(1024, 65535)][int]$Port = 8502,
    [string]$Config = "configs/marketscreener-trained.json"
)
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Create .venv and install requirements.txt first.'
}
$chartArguments = @('-m', 'streamlit', 'run', 'src/service/charts.py',
                    '--server.address', '127.0.0.1', '--server.port', "$Port",
                    '--server.headless', 'true', '--browser.gatherUsageStats', 'false', '--', '--config', $Config)
if ($Replay) { $chartArguments += '--replay' }
Write-Host "Open http://127.0.0.1:$Port in your browser. Stop with Ctrl+C."
Push-Location $projectRoot
try {
    & $pythonExe @chartArguments
    $chartExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $chartExitCode
