$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$python = "python"
$url = "http://127.0.0.1:8000"

Write-Host "Starting Airplane RAG service..."
Start-Process -FilePath $python -ArgumentList @("api_server.py", "--host", "127.0.0.1", "--port", "8000", "--open") -WorkingDirectory $Root -WindowStyle Hidden
Start-Sleep -Seconds 2
Start-Process $url

