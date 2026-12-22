<# Compatibility entry point; shared provider lifecycle fixture checks both keys. #>
param([string]$OutputPath)
& (Join-Path $PSScriptRoot 'test_provider_lifecycle.ps1') @PSBoundParameters
