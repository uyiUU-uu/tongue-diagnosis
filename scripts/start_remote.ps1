param()

$ErrorActionPreference = 'Stop'
$projectDirectory = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectDirectory
$runtimeDirectory = Join-Path $projectDirectory 'local_data\cloudflare'
$configPath = Join-Path $runtimeDirectory 'config.json'
$binaryPath = Join-Path $projectDirectory '.tools\cloudflared\cloudflared.exe'
$logDirectory = Join-Path $projectDirectory 'logs'

if (-not (Test-Path -LiteralPath $configPath)) {
    throw 'Remote setup is incomplete: local_data\cloudflare\config.json is missing.'
}
if (-not (Test-Path -LiteralPath $binaryPath)) {
    throw 'The official cloudflared executable is missing from .tools\cloudflared\cloudflared.exe.'
}
try {
    $startLock = [IO.File]::Open((Join-Path $runtimeDirectory 'start.lock'), [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
} catch {
    throw 'Another remote startup is in progress. Wait for it to finish.'
}
try {
$config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$runTag = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 6)
$tunnelLog = Join-Path $logDirectory ('cloudflared-' + $runTag + '.log')
$arguments = @('tunnel', '--no-autoupdate', '--logfile', ('"' + $tunnelLog + '"'))
if ($config.mode -eq 'managed') {
    $tokenPath = Join-Path $runtimeDirectory 'tunnel.token'
    if (-not (Test-Path -LiteralPath $tokenPath)) { throw 'The managed Tunnel token file is missing.' }
    if ($config.hostname -notmatch '^[a-zA-Z0-9][a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$') { throw 'A valid public hostname is required.' }
    $arguments += @('run', '--token-file', ('"' + $tokenPath + '"'))
} elseif ($config.mode -eq 'quick') {
    $emails = @($config.allowedEmails)
    if ($emails.Count -eq 0) { throw 'A protected Quick Tunnel requires an explicit email allowlist.' }
    foreach ($email in $emails) {
        if ($email -notmatch '^[A-Za-z0-9.!#$%&\x27+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$') {
            throw 'Use complete email addresses in the allowlist. Wildcard access is not enabled.'
        }
    }
    $arguments += @('--url', 'http://127.0.0.1:8000', '--allowed-mail', ($emails -join ','))
} elseif ($config.mode -eq 'quick-invite') {
    # This mode uses the application's invitation check, not Quick Tunnel email sessions.
    # Publishing is allowed only after verifying the live origin below.
    $arguments += @('--url', 'http://127.0.0.1:8000')
} else {
    throw 'Unsupported Tunnel mode. Use managed, quick, or quick-invite.'
}

New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
$existing = Get-CimInstance Win32_Process -Filter "Name='cloudflared.exe'" |
    Where-Object { $_.ExecutablePath -eq $binaryPath }
if ($existing) { throw 'This project already has a running Tunnel. Stop it before starting another.' }

$listeners = @(Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue)
if ($listeners | Where-Object { $_.LocalAddress -notin @('127.0.0.1', '::1') }) {
    throw 'Port 8000 is listening beyond loopback. Restart the project with the updated start_api.bat before publishing.'
}
$apiProcess = $null
if ($listeners.Count -eq 0) {
    $pythonPath = & (Join-Path $PSScriptRoot 'select_python.ps1')
    if (-not $pythonPath) { throw 'The project Python interpreter was not found.' }
    $apiProcess = Start-Process -FilePath $pythonPath -WorkingDirectory $projectDirectory -WindowStyle Hidden -PassThru `
        -ArgumentList @('-u', '-m', 'uvicorn', 'api.main:app', '--host', '127.0.0.1', '--port', '8000', '--proxy-headers', '--forwarded-allow-ips', '127.0.0.1', '--no-access-log') `
        -RedirectStandardOutput (Join-Path $logDirectory 'remote_api.out.log') `
        -RedirectStandardError (Join-Path $logDirectory 'remote_api.err.log')
    Write-Output ('Starting local model service (PID ' + $apiProcess.Id + ')...')
}

$ready = $false
for ($attempt = 0; $attempt -lt 90; $attempt++) {
    if ($apiProcess) {
        $apiProcess.Refresh()
        if ($apiProcess.HasExited) { throw 'The model service exited. Check logs\remote_api.err.log.' }
    }
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/v1/ready' -TimeoutSec 3
        if ($response.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 2
}
if (-not $ready) { throw 'The model service did not become ready. Check logs\remote_api.err.log.' }
$authStatus = 0
try {
    $authResponse = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/v1/members' -TimeoutSec 5
    $authStatus = [int]$authResponse.StatusCode
} catch {
    if ($_.Exception.Response) { $authStatus = [int]$_.Exception.Response.StatusCode } else { throw }
}
if ($authStatus -ne 401) { throw 'The origin did not require authentication. Publishing was refused.' }
if ($config.mode -eq 'quick-invite') {
    $policy = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/v1/auth/registration-policy' -TimeoutSec 5
    if ($policy.code -ne 0 -or $policy.data.invite_required -ne $true) {
        throw 'Invitation-only registration is not enabled on the live origin. Publishing was refused. Restart the API after configuring the invitation hash.'
    }
}

$tunnelProcess = Start-Process -FilePath $binaryPath -WorkingDirectory $projectDirectory -WindowStyle Hidden -PassThru `
    -ArgumentList $arguments `
    -RedirectStandardOutput (Join-Path $logDirectory ('cloudflared-' + $runTag + '.out.log')) `
    -RedirectStandardError (Join-Path $logDirectory ('cloudflared-' + $runTag + '.err.log'))
$runtime = @{ pid = $tunnelProcess.Id; startedUtc = $tunnelProcess.StartTime.ToUniversalTime().ToString('o'); mode = $config.mode; logPath = $tunnelLog }
$runtime |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtimeDirectory 'runtime.json') -Encoding UTF8
Write-Output ('Waiting for the Tunnel connection (PID ' + $tunnelProcess.Id + ')...')
$connected = $false
$deadline = [DateTime]::UtcNow.AddSeconds(45)
while ([DateTime]::UtcNow -lt $deadline) {
    $tunnelProcess.Refresh()
    if ($tunnelProcess.HasExited) { throw ('The Tunnel exited. Check ' + $tunnelLog) }
    $tunnelText = Get-Content -LiteralPath $tunnelLog -Raw -ErrorAction SilentlyContinue
    if ($tunnelText -match 'Registered tunnel connection') {
        if ($config.mode -eq 'managed') {
            $runtime.url = 'https://' + $config.hostname
        } else {
            $urlMatch = [regex]::Match($tunnelText, 'https://[a-z0-9-]+\.trycloudflare\.com')
            if ($urlMatch.Success) { $runtime.url = $urlMatch.Value }
        }
        if ($runtime.url) { $connected = $true; break }
    }
    Start-Sleep -Milliseconds 500
}
if (-not $connected) { throw ('The Tunnel process is running but its connection is not confirmed yet. Check ' + $tunnelLog) }
$runtime | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtimeDirectory 'runtime.json') -Encoding UTF8
($runtime.url + '/mobile') | Set-Content -LiteralPath (Join-Path $runtimeDirectory 'mobile_url.txt') -Encoding UTF8
Write-Output ('Tunnel connected. Mobile page: ' + $runtime.url + '/mobile')
} finally {
    $startLock.Dispose()
}
