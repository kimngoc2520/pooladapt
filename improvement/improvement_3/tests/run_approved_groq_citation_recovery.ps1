# groq_citation_recovery_1 only. Requires fresh owner approval before execution.
# Run once in the owner terminal holding the dedicated key; never retries.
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
    & .\.task-report-env\Scripts\python.exe -B -m improvement.improvement_3.tests.groq_citation_recovery_smoke --execute --approved-scope-sha256 '98aa1e2d30464e03dfd0c2d81791b68c9e9518213222b3a49ac2059f5d9f0b1e'
    $smokeExitCode = $LASTEXITCODE
} finally {
    $env:POOLADAPT_GROQ_ENABLED = '0'
    $env:POOLADAPT_GROQ_LIMITS_ACKNOWLEDGED = '0'
    $env:PYTHONPATH = $previousPythonPath
    $env:PYTHONDONTWRITEBYTECODE = $previousNoBytecode
}
exit $smokeExitCode
