# Authorized Gemini 3.6 recovery only; run in the owner terminal holding the dedicated key.
# No retries, credential persistence, or changes to the original authorization.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '../../..')
if ([string]::IsNullOrWhiteSpace($env:POOLADAPT_GEMINI_API_KEY)) {
    throw 'POOLADAPT_GEMINI_API_KEY is unavailable in this terminal (value suppressed).'
}
$previousPythonPath = $env:PYTHONPATH
$previousNoBytecode = $env:PYTHONDONTWRITEBYTECODE
try {
    $env:PYTHONPATH = 'results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:POOLADAPT_GEMINI_ENABLED = '1'
    $env:POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED = '1'
    & .\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.tests.gemini_36_smoke --execute --approved
    $smokeExitCode = $LASTEXITCODE
} finally {
    $env:POOLADAPT_GEMINI_ENABLED = '0'
    $env:POOLADAPT_GEMINI_LIMITS_ACKNOWLEDGED = '0'
    $env:PYTHONPATH = $previousPythonPath
    $env:PYTHONDONTWRITEBYTECODE = $previousNoBytecode
}
exit $smokeExitCode
