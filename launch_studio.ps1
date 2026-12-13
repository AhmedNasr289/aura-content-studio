$ErrorActionPreference = 'SilentlyContinue'
$port = if ($env:AURA_PORT) { $env:AURA_PORT } else { 8765 }
$url = "http://127.0.0.1:$port"
$appPy = Join-Path $PSScriptRoot 'app.py'

# Prefer local .venv python if present, otherwise system pythonw/python
$venvPyW = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
$venvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$pyExe = if (Test-Path $venvPyW) { $venvPyW } elseif (Test-Path $venvPy) { $venvPy } elseif (Get-Command pythonw.exe -ErrorAction SilentlyContinue) { 'pythonw.exe' } else { 'python.exe' }

# Check if AURA Content Studio is already running
$alive = $false
try {
    $resp = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 5
    if ($resp.status -eq 'ok') { $alive = $true }
} catch {}

if (-not $alive) {
    Start-Process -FilePath $pyExe -ArgumentList "`"$appPy`"", "$port" -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(20)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 350
        try {
            $resp = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 2
            if ($resp.status -eq 'ok') { $alive = $true; break }
        } catch {}
    }
}

Start-Process $url
