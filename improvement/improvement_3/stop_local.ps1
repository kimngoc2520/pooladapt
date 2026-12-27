# Shared lifecycle helpers are also loaded by start_local.ps1.
[CmdletBinding()]
param([switch]$AsLibrary)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:StudioRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$script:StudioRun = Join-Path $script:StudioRoot 'results/improvement_3/ag4/local_dev'
$script:StudioState = Join-Path $script:StudioRun 'processes.json'

function Get-StudioLock {
    New-Item -ItemType Directory -Force -Path $script:StudioRun | Out-Null
    try {
        return [IO.File]::Open((Join-Path $script:StudioRun 'lifecycle.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    } catch { throw 'Another PoolAdapt start/stop operation is in progress. Try again when it finishes.' }
}

function Get-StudioIdentity([int]$ProcessId) {
    # Immediately after Start-Process, Windows can expose the PID before its
    # executable path. Never persist that incomplete identity as an owned PID.
    $deadline = (Get-Date).AddSeconds(3)
    do {
        $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
        if ($null -eq $process) { return $null }
        try {
            $executable = $process.Path
            if (-not [string]::IsNullOrWhiteSpace($executable)) {
                return [pscustomobject]@{ pid = $ProcessId; started = $process.StartTime.ToUniversalTime().Ticks.ToString(); executable = $executable }
            }
        } catch { throw "Cannot verify process identity for PID $ProcessId; refusing to manage it." }
        Start-Sleep -Milliseconds 50
    } while ((Get-Date) -lt $deadline)
    throw "Executable identity unavailable for PID $ProcessId; refusing to manage it."
}

function Test-StudioIdentity($Identity) {
    $current = Get-StudioIdentity ([int]$Identity.pid)
    return ($null -ne $current -and $current.started -eq $Identity.started -and
        $current.executable -eq $Identity.executable)
}

function Read-StudioState {
    if (-not (Test-Path -LiteralPath $script:StudioState)) { return $null }
    $state = Get-Content -LiteralPath $script:StudioState -Raw | ConvertFrom-Json
    if ($state.version -ne 1 -or $state.root -ne $script:StudioRoot) {
        throw "Unrecognized process state: $script:StudioState. No processes were stopped."
    }
    return $state
}

function Save-StudioState($State) {
    $temporary = "$script:StudioState.tmp"
    $State | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $temporary -Encoding UTF8
    Move-Item -LiteralPath $temporary -Destination $script:StudioState -Force
}

function Update-StudioChildren($State) {
    # CIM supplies parent relationships; identities prevent following a reused PID.
    $all = @(Get-CimInstance Win32_Process -ErrorAction Stop)
    $known = @($State.processes | Where-Object { Test-StudioIdentity $_ })
    do {
        $added = @()
        foreach ($child in $all) {
            if (@($known | Where-Object { $_.pid -eq $child.ProcessId }).Count) { continue }
            $parent = @($known | Where-Object { $_.pid -eq $child.ParentProcessId })
            if ($parent.Count -eq 0) { continue }
            $identity = Get-StudioIdentity ([int]$child.ProcessId)
            # Match the CIM snapshot to the live process too: a child PID may
            # have been recycled between enumeration and identity lookup.
            $snapshotTicks = $child.CreationDate.ToUniversalTime().Ticks
            if ($null -ne $identity -and [Math]::Abs([long]$identity.started - $snapshotTicks) -lt 10 -and
                [long]$identity.started -ge [long]$parent[0].started) {
                $added += $identity
            }
        }
        $known += $added
    } while ($added.Count -gt 0)
    # Retain earlier identities too, including children whose parent has exited.
    foreach ($identity in $known) {
        if (-not @($State.processes | Where-Object { $_.pid -eq $identity.pid -and $_.started -eq $identity.started }).Count) {
            $State.processes = @($State.processes) + $identity
        }
    }
    Save-StudioState $State
}

function Get-StudioListeners([int]$Port) {
    # Do not silently interpret inability to inspect ports as an unused port.
    return @(Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object { $_.LocalPort -eq $Port })
}

function Stop-StudioOwned($State) {
    Update-StudioChildren $State
    foreach ($identity in @($State.processes)) {
        if (Test-StudioIdentity $identity) {
            # /T handles descendants created since the last snapshot. Never kill by image name or port.
            # Parent shutdown can race with a child's identity check. In Windows
            # PowerShell, native stderr would otherwise abort on "not found".
            # The verified remaining-process check below determines success.
            $savedPreference = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                & "$env:SystemRoot/System32/taskkill.exe" /PID $identity.pid /T /F 2>&1 | Out-Null
            } finally { $ErrorActionPreference = $savedPreference }
        }
    }
    $deadline = (Get-Date).AddSeconds(15)
    do {
        $remaining = @($State.processes | Where-Object { Test-StudioIdentity $_ })
        if ($remaining.Count -eq 0) { break }
        Start-Sleep -Milliseconds 250
    } while ((Get-Date) -lt $deadline)
    if ($remaining.Count) { throw 'Some owned processes could not be stopped; process state retained for retry.' }
    Remove-Item -LiteralPath $script:StudioState -Force
    foreach ($port in @(3000, 8000)) {
        $listeners = @(Get-StudioListeners $port)
        if ($listeners.Count) {
            Write-Warning "Port $port is held by an unrelated process (PID $($listeners.OwningProcess -join ', ')); it was left running."
        } else { Write-Host "Port $port is free." }
    }
}

if (-not $AsLibrary) {
    $lock = Get-StudioLock
    try {
        $state = Read-StudioState
        if ($null -eq $state) { Write-Host 'No script-managed PoolAdapt processes. Nothing was stopped.' }
        else { Stop-StudioOwned $state; Write-Host 'Stopped script-managed PoolAdapt Studio processes.' }
    } finally { $lock.Dispose() }
}
