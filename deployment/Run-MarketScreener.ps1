param(
    [switch]$Replay,
    [switch]$Once,
    [switch]$Status,
    [string]$Config = "configs/marketscreener-trained.json"
)
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Create .venv and install requirements.txt first. See README.md.'
}
if ($Replay -and $Once) { throw '-Once applies only to live mode.' }
$runArguments = @('-B', '-m', 'src.service.worker', '--config', $Config)
if ($Replay) {
    $runArguments += '--replay'
    if (-not $Status) {
        $runArguments += @('--fixture', 'fixtures/marketscreener/response_001.json',
                           '--fixture', 'fixtures/marketscreener/response_002.json')
    }
}
if ($Once) { $runArguments += '--once' }
if ($Status) { $runArguments += '--status' }
$previousUser = [Environment]::GetEnvironmentVariable('MS_API_USERNAME', 'Process')
$previousPassword = [Environment]::GetEnvironmentVariable('MS_API_PASSWORD', 'Process')
$workerExitCode = 1
Push-Location $projectRoot
try {
    if (-not $Replay -and -not $Status -and (-not $previousUser -or -not $previousPassword)) {
        $credential = Get-Credential -Message 'MarketScreener API Basic Auth (not stored on disk)'
        if ($null -eq $credential) { throw 'API credentials were not entered.' }
        $env:MS_API_USERNAME = $credential.UserName
        $env:MS_API_PASSWORD = $credential.GetNetworkCredential().Password
    }
    & $pythonExe @runArguments
    $workerExitCode = $LASTEXITCODE
} finally {
    [Environment]::SetEnvironmentVariable('MS_API_USERNAME', $previousUser, 'Process')
    [Environment]::SetEnvironmentVariable('MS_API_PASSWORD', $previousPassword, 'Process')
    Pop-Location
}
exit $workerExitCode
