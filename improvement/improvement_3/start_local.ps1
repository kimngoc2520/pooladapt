<# Starts only the authorized AG4 fictional demo, using installed dependencies. #>
[CmdletBinding()]
param([ValidateRange(10, 1800)][int]$TimeoutSeconds = 300, [switch]$NoBrowser, [switch]$FixtureDemo, [switch]$Production)

. (Join-Path $PSScriptRoot 'stop_local.ps1') -AsLibrary

function Assert-StudioPortOwnership($State, [int]$Port) {
    # Observe listeners first, then discover children. Next can spawn its server
    # between a process snapshot and the listener query during normal startup.
    $listeners = @(Get-StudioListeners $Port)
    Update-StudioChildren $State
    foreach ($listener in $listeners) {
        if (-not @($State.processes | Where-Object { $_.pid -eq $listener.OwningProcess -and (Test-StudioIdentity $_) }).Count) {
            throw "Port $Port was acquired by an unrelated PID $($listener.OwningProcess)."
        }
    }
}

function Wait-StudioEndpoint([string]$Url, [scriptblock]$Accept, $State, [int]$Port) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    do {
        Assert-StudioPortOwnership $State $Port
        if (-not @($State.processes | Where-Object { Test-StudioIdentity $_ }).Count) {
            throw "Managed processes exited while waiting for $Url. See logs in $script:StudioRun."
        }
        $accepted = $false
        try {
            $response = Invoke-RestMethod -Uri $Url -TimeoutSec 3 -ErrorAction Stop
            $accepted = & $Accept $response
        } catch { Write-Verbose $_ }
        # Check ownership again after a successful response, including a listener
        # created while the request was pending. Keep ownership errors fatal.
        if ($accepted) { Assert-StudioPortOwnership $State $Port; return }
        Start-Sleep -Milliseconds 500
    } while ((Get-Date) -lt $deadline)
    throw "Timed out waiting for $Url. See logs in $script:StudioRun."
}

$lock = Get-StudioLock
$created = $false
$state = $null
try {
    $state = Read-StudioState
    if ($null -ne $state) {
        Update-StudioChildren $state
        if (@($state.processes | Where-Object { Test-StudioIdentity $_ }).Count) {
            Write-Host 'PoolAdapt is already managed by these scripts. No duplicate processes started.'
            Write-Host 'Use stop_local.ps1 before restarting. Website: http://127.0.0.1:3000/'
            return
        }
        Remove-Item -LiteralPath $script:StudioState -Force
    }
    foreach ($port in @(8000, 3000)) {
        $listeners = @(Get-StudioListeners $port)
        if ($listeners.Count) {
            throw "Port $port is already in use (PID $($listeners.OwningProcess -join ', ')). Stop that server manually; unmanaged processes will not be adopted or killed."
        }
    }
    # Verify process-tree inspection is permitted before launching anything.
    Get-CimInstance Win32_Process -Filter "ProcessId = $PID" -ErrorAction Stop | Out-Null
    $python = Join-Path $script:StudioRoot '.task-report-env/Scripts/python.exe'
    $ui = Join-Path $PSScriptRoot 'ui'
    if (-not (Test-Path -LiteralPath $python)) { throw "Existing Python environment missing: $python" }
    if (-not (Test-Path -LiteralPath (Join-Path $ui 'node_modules/next/package.json'))) {
        throw 'Existing Next.js dependencies missing. This script does not install dependencies.'
    }
    $npm = (Get-Command npm.cmd -ErrorAction Stop).Source
    $shell = (Get-Process -Id $PID).Path
    $state = [pscustomobject]@{ version = 1; root = $script:StudioRoot; processes = @() }
    Save-StudioState $state
    $created = $true

    # Same environment and module as the documented AG4 opt-in demo command.
    $variables = @{
        PYTHONPATH = 'results/improvement_3/ag3/runtime_deps;.venv/Lib/site-packages'
        PYTHONDONTWRITEBYTECODE = '1'; HF_HUB_OFFLINE = '1'; TRANSFORMERS_OFFLINE = '1'; HF_DATASETS_OFFLINE = '1'
        POOLADAPT_STUDIO_SMOKE_STORAGE = 'results/improvement_3/ag4/local_demo/traces.sqlite3'
        POOLADAPT_BACKEND_URL = 'http://127.0.0.1:8000'; POOLADAPT_PROXY_TIMEOUT_MS = '125000'
        NEXT_TELEMETRY_DISABLED = '1'; PORT = '3000'
        npm_config_cache = (Join-Path $script:StudioRoot 'results/improvement_3/ag4/npm-cache')
    }
    $previous = @{}
    try {
        foreach ($name in $variables.Keys) {
            $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $variables[$name], 'Process')
        }
        $backendArguments = @('-B', '-m', 'improvement.improvement_3.tests.studio_local_models')
        if ($FixtureDemo) {
            $backendArguments = @('-B', '-m', 'improvement.improvement_3.api.serve', '--resource-factory', 'improvement.improvement_3.tests.fixtures:studio_registry', '--storage', 'results/improvement_3/ag4/local_demo/traces.sqlite3')
        }
        $backend = Start-Process -FilePath $python -ArgumentList $backendArguments -WorkingDirectory $script:StudioRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $script:StudioRun 'backend.stdout.log') -RedirectStandardError (Join-Path $script:StudioRun 'backend.stderr.log')
        $state.processes = @((Get-StudioIdentity $backend.Id))
        Save-StudioState $state
        Write-Host 'Waiting for FastAPI readiness and registered local demo resources...'
        Wait-StudioEndpoint 'http://127.0.0.1:8000/health' {
            param($response)
            $response.liveness -eq $true -and $response.readiness -eq $true -and (@($response.registered_corpora | Where-Object { $_ -in @('local','demo') }).Count -gt 0)
        } $state 8000

        # A persistent PowerShell parent keeps npm.cmd and its Node children in one owned tree.
        $frontendMode = if ($Production) { 'start' } else { 'dev' }
        $command = "& '" + $npm.Replace("'", "''") + "' run " + $frontendMode + "; exit `$LASTEXITCODE"
        $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
        # Only the backend inherits dedicated provider credentials. Never forward
        # it even to the frontend's Node server; restore the caller environment.
        $geminiKey = [Environment]::GetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', 'Process')
        $groqKey = [Environment]::GetEnvironmentVariable('POOLADAPT_GROQ_API_KEY', 'Process')
        try {
            [Environment]::SetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', $null, 'Process')
            [Environment]::SetEnvironmentVariable('POOLADAPT_GROQ_API_KEY', $null, 'Process')
            $frontend = Start-Process -FilePath $shell -ArgumentList '-NoProfile', '-NonInteractive', '-EncodedCommand', $encoded -WorkingDirectory $ui -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $script:StudioRun 'frontend.stdout.log') -RedirectStandardError (Join-Path $script:StudioRun 'frontend.stderr.log')
        } finally {
            [Environment]::SetEnvironmentVariable('POOLADAPT_GEMINI_API_KEY', $geminiKey, 'Process')
            [Environment]::SetEnvironmentVariable('POOLADAPT_GROQ_API_KEY', $groqKey, 'Process')
        }
        $state.processes = @($state.processes) + (Get-StudioIdentity $frontend.Id)
        Save-StudioState $state
        Write-Host 'Waiting for the Next.js proxy to reach the ready backend...'
        Wait-StudioEndpoint 'http://127.0.0.1:3000/api/pooladapt/health' {
            param($response)
            $response.readiness -eq $true -and (@($response.registered_corpora | Where-Object { $_ -in @('local','demo') }).Count -gt 0)
        } $state 3000
        Update-StudioChildren $state
    } finally {
        foreach ($name in $previous.Keys) { [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process') }
    }
    Write-Host "PoolAdapt Studio ready: http://127.0.0.1:3000/"
    Write-Host "Owned process state and logs: $script:StudioRun"
    if (-not $NoBrowser) { Start-Process 'http://127.0.0.1:3000/' }
} catch {
    $failure = $_
    if ($created -and $null -ne $state) {
        try { Stop-StudioOwned $state } catch { Write-Warning "Cleanup incomplete: $_. Run stop_local.ps1 to retry." }
    }
    throw $failure
} finally { $lock.Dispose() }
