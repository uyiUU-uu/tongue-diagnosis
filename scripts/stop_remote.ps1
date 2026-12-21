[CmdletBinding(SupportsShouldProcess = $true)]
param()

$ErrorActionPreference = 'Stop'
$projectDirectory = Split-Path -Parent $PSScriptRoot
$runtimePath = Join-Path $projectDirectory 'local_data\cloudflare\runtime.json'
if (-not (Test-Path -LiteralPath $runtimePath)) { Write-Output 'No project Tunnel has been recorded.'; exit 0 }
$runtime = Get-Content -LiteralPath $runtimePath -Raw | ConvertFrom-Json
$process = Get-Process -Id $runtime.pid -ErrorAction SilentlyContinue
if (-not $process) { Write-Output 'The Tunnel has already stopped.'; exit 0 }
$expectedPath = Join-Path $projectDirectory '.tools\cloudflared\cloudflared.exe'
# Windows PowerShell 5.1 leaves JSON timestamps as strings; newer PowerShell
# versions parse ISO timestamps as DateTime. Compare UTC ticks without a lossy
# culture-dependent string conversion in either version.
if ($runtime.startedUtc -is [datetime]) {
    $recordedStartUtc = $runtime.startedUtc.ToUniversalTime()
} elseif ($runtime.startedUtc -is [datetimeoffset]) {
    $recordedStartUtc = $runtime.startedUtc.UtcDateTime
} else {
    $recordedStartUtc = [datetime]::Parse(
        [string]$runtime.startedUtc,
        [Globalization.CultureInfo]::InvariantCulture,
        [Globalization.DateTimeStyles]::RoundtripKind
    ).ToUniversalTime()
}
if ($process.Path -ne $expectedPath -or $process.StartTime.ToUniversalTime().Ticks -ne $recordedStartUtc.Ticks) {
    throw 'The recorded PID no longer identifies this Tunnel. No process was stopped.'
}
if ($PSCmdlet.ShouldProcess(('Cloudflare Tunnel PID ' + $process.Id), 'Stop this project Tunnel')) {
    Stop-Process -InputObject $process
    if (-not $process.WaitForExit(10000)) { throw 'The Tunnel did not exit within ten seconds.' }
    Write-Output 'The project Tunnel has stopped. The local model service remains available on this computer.'
}
