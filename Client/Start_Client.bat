@echo off
rem Opens only the Manga Translator client; it never starts the catalog API.
rem Keep this file in the Client folder. The catalog server address (for example your
rem PC's Tailscale address) is asked on the first run and kept in catalog-server.txt here.
rem The PowerShell part below the #PS# line does the work.
setlocal
set "LAUNCHER=%~f0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "iex (((Get-Content -LiteralPath $env:LAUNCHER -Raw -Encoding UTF8) -split '(?m)^#PS#\r?$', 2)[1])"
exit /b %ERRORLEVEL%
#PS#
$ErrorActionPreference = 'Stop'
$client = Split-Path -Parent $env:LAUNCHER
$clientPython = Join-Path $client 'runtime\python.exe'
$clientPythonw = Join-Path $client 'runtime\pythonw.exe'

function Stop-WithMessage([string]$text) {
    Write-Host $text -ForegroundColor Yellow
    Read-Host 'Press Enter to close'
    exit 1
}

# ---- Catalog server address, asked once.
$addressFile = Join-Path $client 'catalog-server.txt'
$pattern = '^https?://[^/\s?#]+/?$'
$address = if (Test-Path -LiteralPath $addressFile) { "$(Get-Content -LiteralPath $addressFile -Raw)".Trim() } else { '' }
if ($address -notmatch $pattern) {
    Write-Host 'Enter the catalog server address, for example https://my-pc.tail1234.ts.net'
    Write-Host '(on the PC that runs the server itself: http://127.0.0.1:8000)'
    $address = "$(Read-Host 'Catalog server address')".Trim()
    if ($address -notmatch $pattern) { Stop-WithMessage 'That is not an http:// or https:// server address.' }
    Set-Content -LiteralPath $addressFile -Value $address -Encoding UTF8
}
$env:MANGA_CATALOG_URL = $address.TrimEnd('/')
Write-Host "Using the catalog server at $($env:MANGA_CATALOG_URL). Edit or delete catalog-server.txt to change it."

# ---- The client window. One already open stays open unless its code changed after it
# started (for example after an update); then it is closed and opened again.
$running = @(Get-CimInstance Win32_Process | Where-Object {
    $_.ExecutablePath -and ($_.ExecutablePath -ieq $clientPythonw -or $_.ExecutablePath -ieq $clientPython) -and
    $_.CommandLine -like '*native_app*' })
if ($running) {
    $started = ($running | Measure-Object CreationDate -Minimum).Minimum
    $changed = (@(foreach ($folder in 'native_app', 'core', 'ui', 'utils') {
        $path = Join-Path $client $folder
        if (Test-Path -LiteralPath $path) { Get-ChildItem -LiteralPath $path -Recurse -File -Filter *.py }
    }) | Where-Object { $_.FullName -notlike '*__pycache__*' } | Measure-Object LastWriteTime -Maximum).Maximum
    if (-not ($changed -gt $started)) {
        Write-Host 'The client is already open and unchanged; leaving it open.'
        exit 0
    }
    Write-Host 'Client code changed since it started: closing and reopening the client.'
    foreach ($process in $running) {
        $window = Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue
        if ($window) { [void]$window.CloseMainWindow() }
    }
    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $deadline -and
           @($running | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue })) {
        Start-Sleep -Milliseconds 300
    }
    if (@($running | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue })) {
        Stop-WithMessage 'The client did not close (it may be translating or showing a dialog). Close it, then run this again.'
    }
}
if (-not (Test-Path -LiteralPath $clientPython)) { Stop-WithMessage 'The client runtime is missing. Copy the entire Client folder.' }
$cache = Join-Path $client 'output\cache'
$env:HF_HOME = Join-Path $cache 'huggingface'
$env:TORCH_HOME = Join-Path $cache 'torch'
$env:XDG_CACHE_HOME = $cache + '\'
$env:ULTRALYTICS_CONFIG_DIR = Join-Path $cache 'ultralytics'
$env:MPLCONFIGDIR = Join-Path $cache 'matplotlib'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Push-Location -LiteralPath $client
& $clientPython -B -c 'from PyQt6.QtWidgets import QApplication' *> $null
$runtimeOk = $LASTEXITCODE -eq 0
Pop-Location
if (-not $runtimeOk) { Stop-WithMessage 'The client runtime could not start. Copy the entire Client folder.' }
Write-Host 'Opening the Manga Translator client.'
Start-Process $clientPythonw -WorkingDirectory $client -ArgumentList '-B', '-m', 'native_app'
