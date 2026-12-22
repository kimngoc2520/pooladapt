<# Starts only the local Next.js Studio; no local Python backend or model load. #>
[CmdletBinding()]
param([ValidateRange(1024,65535)][int]$Port=3000)
$ErrorActionPreference='Stop'
if (-not $env:POOLADAPT_BACKEND_URL) {
    $connection=Join-Path $PSScriptRoot '../../results/improvement_3/ag5/ag5_3b_modal/private/connection.json'
    if (Test-Path -LiteralPath $connection) {
        $settings=Get-Content -LiteralPath $connection -Raw | ConvertFrom-Json
        $env:POOLADAPT_BACKEND_URL=$settings.POOLADAPT_BACKEND_URL
        $env:POOLADAPT_MODAL_KEY=$settings.POOLADAPT_MODAL_KEY
        $env:POOLADAPT_MODAL_SECRET=$settings.POOLADAPT_MODAL_SECRET
    }
}
if (-not $env:POOLADAPT_BACKEND_URL -or -not $env:POOLADAPT_MODAL_KEY -or -not $env:POOLADAPT_MODAL_SECRET) {
    throw 'Set POOLADAPT_BACKEND_URL, POOLADAPT_MODAL_KEY and POOLADAPT_MODAL_SECRET in this terminal. Do not use NEXT_PUBLIC_* for credentials.'
}
$target=[Uri]$env:POOLADAPT_BACKEND_URL
if ($target.Scheme -ne 'https' -or -not $target.Host.EndsWith('.modal.run')) { throw 'An actual deployed HTTPS Modal endpoint is required.' }
$env:POOLADAPT_BACKEND_MODE='modal'
$env:POOLADAPT_PROXY_TIMEOUT_MS='180000'
Push-Location (Join-Path $PSScriptRoot 'ui')
try { & npm.cmd run dev -- --port $Port } finally { Pop-Location }
