# Return one interpreter path; no dependency installation or environment changes.
$projectDirectory = Split-Path -Parent $PSScriptRoot
$pythonCandidates = @()
if ($env:TONGUE_PYTHON) { $pythonCandidates += $env:TONGUE_PYTHON }
$pythonCandidates += Join-Path $projectDirectory '.venv\Scripts\python.exe'
$pathPython = Get-Command python -ErrorAction SilentlyContinue
if ($env:CONDA_PREFIX) {
    $pythonCandidates += Join-Path $env:CONDA_PREFIX 'envs\p3139\python.exe'
    $pythonCandidates += Join-Path $env:CONDA_PREFIX 'python.exe'
}
if ($pathPython) {
    $pythonDirectory = Split-Path -Parent $pathPython.Source
    $pythonCandidates += Join-Path $pythonDirectory 'envs\p3139\python.exe'
    $pythonCandidates += $pathPython.Source
}
foreach ($pythonCandidate in $pythonCandidates) {
    if (Test-Path -LiteralPath $pythonCandidate -PathType Leaf) {
        Write-Output $pythonCandidate
        exit 0
    }
}
Write-Error 'No Python interpreter found. Set TONGUE_PYTHON or create .venv.'
exit 1
