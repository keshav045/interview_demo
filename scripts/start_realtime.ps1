param([int]$ApiPort = 8001, [int]$WebPort = 5174, [switch]$NeuralRetrieval)
$ErrorActionPreference = "Stop"
$RepoPath = Split-Path -Parent $PSScriptRoot
Set-Location $RepoPath
if ($NeuralRetrieval) {
    & (Join-Path $RepoPath "venv\Scripts\python.exe") (Join-Path $PSScriptRoot "prepare_retrieval.py")
    if ($LASTEXITCODE -ne 0) { throw "Neural model preparation failed." }
    $env:RAG_BACKEND = "neural"
}
$DockerCommand = Get-Command docker -ErrorAction SilentlyContinue
$DockerPath = if ($DockerCommand) { $DockerCommand.Source } else { "C:\Program Files\Docker\Docker\resources\bin\docker.exe" }
& $DockerPath compose -p interviewx-voice -f (Join-Path $RepoPath "docker\livekit.compose.yml") up -d
if ($LASTEXITCODE -ne 0) { throw "Start Docker Desktop, then run this script again." }
$env:LIVEKIT_ENABLED = "true"
$env:LIVEKIT_URL = "ws://127.0.0.1:7880"
$env:LIVEKIT_API_KEY = "devkey"
$env:LIVEKIT_API_SECRET = "secret"
$env:VOICE_API_URL = "http://127.0.0.1:$ApiPort"
& (Join-Path $PSScriptRoot "start_local.ps1") -ApiPort $ApiPort -WebPort $WebPort
