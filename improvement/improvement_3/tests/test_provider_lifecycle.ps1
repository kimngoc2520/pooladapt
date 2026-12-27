<# Focused environment inheritance check. Starts no backend, browser or process. #>
param([string]$OutputPath)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$errorsFound = $null
$tokens = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $root 'improvement/improvement_3/start_local.ps1'), [ref]$tokens, [ref]$errorsFound)
if ($errorsFound.Count) { throw 'Startup script parse failed' }
$target = $ast.FindAll({ param($node)
    $node -is [System.Management.Automation.Language.TryStatementAst] -and
    $node.Extent.Text -match "SetEnvironmentVariable\('POOLADAPT_GEMINI_API_KEY', \`$null"
}, $true) | Sort-Object { $_.Extent.EndOffset - $_.Extent.StartOffset } | Select-Object -First 1
if ($null -eq $target) { throw 'Credential isolation block missing' }
function Start-Process {
    param($FilePath, $ArgumentList, $WorkingDirectory, $WindowStyle, [switch]$PassThru, $RedirectStandardOutput, $RedirectStandardError)
    $script:KeyAbsent = [string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', 'Process'))
    $script:GroqAbsent = [string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable('POOLADAPT_GROQ_API_KEY', 'Process'))
    if ($script:FailFrontend) { throw 'OFFLINE_FIXTURE_STARTUP_FAILURE' }
    return [pscustomobject]@{ Id = 1234 }
}
$previousGroq = [Environment]::GetEnvironmentVariable('POOLADAPT_GROQ_API_KEY', 'Process')
$previousKey = [Environment]::GetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', 'Process')
$shell = 'OFFLINE-NO-PROCESS'
$encoded = 'OFFLINE-NO-COMMAND'
$ui = $root
$script:StudioRun = $root
$results = @()
try {
    foreach ($fail in @($false, $true)) {
        [Environment]::SetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', 'OFFLINE_ENVIRONMENT_FIXTURE', 'Process')
        $groqKey = 'OFFLINE_GROQ_FIXTURE'
        [Environment]::SetEnvironmentVariable('POOLADAPT_GROQ_API_KEY', $groqKey, 'Process')
        $geminiKey = [Environment]::GetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', 'Process')
        $script:FailFrontend = $fail
        $script:KeyAbsent = $false
        try { & ([scriptblock]::Create($target.Extent.Text)) } catch {
            if (-not $fail -or $_.Exception.Message -ne 'OFFLINE_FIXTURE_STARTUP_FAILURE') { throw }
        }
        $restored = [Environment]::GetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', 'Process') -eq 'OFFLINE_ENVIRONMENT_FIXTURE'
        if (-not $script:KeyAbsent -or -not $script:GroqAbsent -or -not $restored -or [Environment]::GetEnvironmentVariable('POOLADAPT_GROQ_API_KEY', 'Process') -ne 'OFFLINE_GROQ_FIXTURE') { throw 'Credential environment isolation failed' }
        $results += [pscustomobject]@{ injected_startup_failure = $fail; frontend_key_absent = $script:KeyAbsent; caller_key_restored = $restored }
    }
} finally {
    [Environment]::SetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', $previousKey, 'Process')
    [Environment]::SetEnvironmentVariable('POOLADAPT_GROQ_API_KEY', $previousGroq, 'Process')
}
if ($OutputPath) {
    [pscustomobject]@{ status = 'PASS'; real_processes_started = 0; parser_errors = 0; cases = $results } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $OutputPath -Encoding UTF8
}
Write-Output 'PASS: frontend credential isolation and parent restoration on success/failure; no processes started.'
