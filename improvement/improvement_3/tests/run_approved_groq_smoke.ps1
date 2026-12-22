# Authorized groq_1 only; run in the owner terminal holding the dedicated key.
# The runner refuses an existing ledger/result and never retries a dispatch.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '../../..')
if ([string]::IsNullOrWhiteSpace($env:POOLADAPT_GROQ_API_KEY)) {
    throw 'POOLADAPT_GROQ_API_KEY is unavailable in this terminal (value suppressed).'
}
$previousPythonPath = $env:PYTHONPATH
$previousNoBytecode = $env:PYTHONDONTWRITEBYTECODE
$smokeExitCode = 1
try {
    $env:PYTHONPATH = 'results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:POOLADAPT_GROQ_ENABLED = '1'
    $env:POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED = '1'
    & .\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.tests.groq_smoke --execute --approved-scope-sha256 'c871035543fc29d186e01bb9deb021a3cbf792d123230619fd1c1e2cdeba4441'
    $smokeExitCode = $LASTEXITCODE
} finally {
    $env:POOLADAPT_GROQ_ENABLED = '0'
    $env:POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED = '0'
    $env:PYTHONPATH = $previousPythonPath
    $env:PYTHONDONTWRITEBYTECODE = $previousNoBytecode
}
exit $smokeExitCode
