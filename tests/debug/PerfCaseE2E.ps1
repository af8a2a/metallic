param(
    [Parameter(Mandatory = $true)][int]$EnginePid,
    [Parameter(Mandatory = $true)][string]$CaptureDirectory,
    [string]$CtlPath = "$PSScriptRoot\..\..\build\Source\metallicctl.exe"
)

# Target an already running, frozen, pre-binned stream raster pass.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$CtlPath = (Resolve-Path -LiteralPath $CtlPath).Path
$directory = (New-Item -Path $CaptureDirectory -ItemType Directory).FullName

function Invoke-PerfCli([string[]]$Arguments, [string]$ExpectedError) {
    $text = & $CtlPath --json @Arguments
    $exitCode = $LASTEXITCODE
    $response = $text | ConvertFrom-Json -AsHashtable -Depth 100
    if ($ExpectedError) {
        if ($exitCode -ne 1 -or $response.status -ne 'error' -or $response.error.code -ne $ExpectedError) {
            throw "Expected $ExpectedError, got $text"
        }
    } elseif ($exitCode -ne 0 -or $response.status -ne 'ok') { throw "metallicctl failed $text" }
    return $response
}

$hello = Invoke-PerfCli @('--pid', "$EnginePid", 'hello')
$connection = @('--pid', "$EnginePid", '--session', $hello.result.session)
$perf = $connection + 'perf'
$cap = Invoke-PerfCli ($perf + 'capabilities')
if ($cap.result.capabilities.engine_case_registry.status -ne 'supported-unverified') {
    throw 'Missing live case registry'
}
$cap | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath "$directory/capabilities.json"
$records = @{}
foreach ($phase in 'Early', 'Late') {
    $file = "$directory/$phase.json"
    $create = $perf + @('case', 'create', '--workload', "GPUDriven.Raster.$phase.Software", '--state', 'frozen', '--out', $file)
    $case = (Invoke-PerfCli $create).result
    $saved = Get-Content -Raw -LiteralPath $file | ConvertFrom-Json -AsHashtable -Depth 100
    $id = $case.id
    if ($id -cnotmatch '^[0-9a-f]{64}$' -or $saved.id -ne $id -or $saved.session -ne $hello.result.session -or
        $saved.checkpoint -ne "AfterStream$($phase)Bins" -or !$saved.shader.snapshotFrozen -or
        [uint64]$saved.shader.freezeEpoch.value -eq 0 -or !$saved.shader.spirvFnv1a64) {
        throw "Invalid $phase case manifest"
    }
    $hash = (Get-FileHash -LiteralPath $file).Hash
    $null = Invoke-PerfCli $create 'InvalidArgument'
    if ((Get-FileHash -LiteralPath $file).Hash -ne $hash) { throw 'Existing manifest was modified' }
    $cases = (Invoke-PerfCli ($perf + @('case', 'list'))).result.cases
    if (@($cases | Where-Object { $_.id -eq $id }).Count -ne 1) { throw 'Case ID is missing or duplicated' }
    $collect = $perf + @('collect', '--case', $id)
    $null = Invoke-PerfCli ($collect + @('--count', '2')) 'BudgetExceeded'
    $null = Invoke-PerfCli ($collect + @('--backend', 'nsight')) 'Unsupported'
    $completed = (Invoke-PerfCli ($collect + '--wait')).result
    if ($completed.state -ne 'Ready' -or [int]$completed.artifactCount.value -ne 2) { throw 'Incomplete collection' }
    $job = $completed.job
    $result = (Invoke-PerfCli ($perf + @('analyze', '--case', $id, '--job', $job))).result
    if ($result.normalTiming -ne $false -or $result.candidateAccepted -ne $false -or $result.case -ne $id -or
        $result.evidence.checkpoint -ne $saved.checkpoint -or $result.evidence.session -ne $saved.session) {
        throw 'Wrong collection attribution'
    }
    $path = "$directory/$phase"
    $null = Invoke-PerfCli ($connection + @('capture', 'export', $job, '--out', $path))
    $header = [IO.File]::ReadAllBytes("$path/0.bin")
    $dispatch = [IO.File]::ReadAllBytes("$path/1.bin")
    if ($header.Length -ne 64 -or $dispatch.Length -ne 12) { throw 'Wrong artifact sizes' }
    $fields = @{softwareBinCount = 4; capacity = 5; width = 6; height = 7; candidates = 12; candidateOverflow = 14; activeGroups = 15}
    foreach ($field in $fields.Keys) {
        if ([uint64]$result[$field].value -ne [BitConverter]::ToUInt32($header, 4 * $fields[$field])) {
            throw "$field differs from the GPU header"
        }
    }
    $hardware = 0L
    for ($i = 0; $i -lt 4; ++$i) { $hardware += [BitConverter]::ToUInt32($header, 4 * $i) }
    if ($hardware -ne [uint64]$result.hardwareBinCount.value) { throw 'Wrong hardware bin total' }
    for ($i = 0; $i -lt 3; ++$i) {
        if ([uint64]$result.softwareDispatch[$i].value -ne [BitConverter]::ToUInt32($dispatch, 4 * $i)) {
            throw 'Wrong indirect dispatch arguments'
        }
    }
    $records[$phase] = $result
}
$null = Invoke-PerfCli ($perf + @('analyze', '--case', $records.Early.case, '--job', $records.Late.job)) 'StaleHandle'
$null = Invoke-PerfCli ($perf + @('collect', '--case', 'missing')) 'StaleHandle'
@{status = 'passed'; phases = $records} | ConvertTo-Json -Depth 100
