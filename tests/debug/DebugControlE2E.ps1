param(
    [Parameter(Mandatory = $true)][int]$EnginePid,
    [Parameter(Mandatory = $true)][string]$CaptureDirectory,
    [string]$CtlPath = "$PSScriptRoot\..\..\build\Source\metallicctl.exe"
)

# Run against a stable GPUDriven streaming instance. This script never launches
# or terminates the user's engine, changes settings, or overwrites an export.
$ErrorActionPreference = 'Stop'
$CtlPath = (Resolve-Path -LiteralPath $CtlPath).Path

function Invoke-DebugCli([string[]]$Arguments) {
    $text = & $CtlPath --json @Arguments
    if ($LASTEXITCODE -ne 0) { throw "metallicctl failed: $text" }
    $response = $text | ConvertFrom-Json -AsHashtable
    if ($response.status -ne 'ok') { throw "Debug request failed: $text" }
    return $response
}

$hello = Invoke-DebugCli @('--pid', "$EnginePid", 'hello')
$session = $hello.result.session
$connection = @('--pid', "$EnginePid", '--session', $session)
$deadline = [DateTime]::UtcNow.AddSeconds(30)
do {
    $graph = (Invoke-DebugCli ($connection + @('rg', 'graph'))).result
    if ($graph.checkpointEvidence.completion -ceq 'Ready') { break }
    if ([DateTime]::UtcNow -ge $deadline) { throw 'No completed graph with checkpoint evidence' }
    Start-Sleep -Milliseconds 100
} while ($true)
$gpuDriven = @($graph.passes | Where-Object { $_.name -ceq 'GPUDriven' })
if ($gpuDriven.Count -ne 1 -or -not $gpuDriven[0].active -or
    $gpuDriven[0].checkpointAvailability.status -cne 'declared' -or
    $gpuDriven[0].checkpointAvailability.capture -cne 'available' -or
    $gpuDriven[0].checkpointAvailability.probe -cne 'available') {
    throw 'rg graph did not describe GPUDriven capture and probe bindings'
}
$final = @($graph.passes | Where-Object { $_.name -ceq 'FinalBlit' })
if ($final.Count -ne 1 -or -not $final[0].active -or $final[0].checkpoints -cnotcontains 'PostprocessParameters') {
    throw 'The GPUDriven graph needs a FinalBlit pass with PostprocessParameters'
}
$color = @($final[0].checkpointResources.PostprocessParameters | Where-Object { $_.id -ceq 'FinalBlit.color' })
if ($color.Count -ne 1 -or -not $color[0].capture -or $color[0].probe -or $color[0].kind -cne 'texture') {
    throw 'FinalBlit.color must support ROI capture at PostprocessParameters'
}
$width = [int]$color[0].width.value
$height = [int]$color[0].height.value
if ($width -lt 8 -or $height -lt 8) { throw 'The display is smaller than the 8x8 test region' }
$center = @{ x = ($width -shr 1) - 4; y = ($height -shr 1) - 4; width = 8; height = 8 }
$hello = Invoke-DebugCli ($connection + @('hello'))
$helloFinal = @($hello.result.graph.passes | Where-Object { $_.name -ceq 'FinalBlit' })
if ($helloFinal.Count -ne 1 -or
    $helloFinal[0].checkpointResources.PostprocessParameters.id -cnotcontains 'FinalBlit.color') {
    throw 'hello did not list FinalBlit.color at PostprocessParameters'
}
$helloPass = @($hello.result.graph.passes | Where-Object { $_.name -ceq 'GPUDriven' })
if ($helloPass.Count -ne 1 -or $helloPass[0].checkpointAvailability.status -cne 'declared') {
    throw 'hello did not describe the active GPUDriven checkpoint declaration'
}
$before = Invoke-DebugCli ($connection + @('eval', 'streaming.instances[0].stats.pendingPageCount'))
$batches = foreach ($point in @('AfterEarlyCull', 'AfterLateCull', 'AfterPass')) {
    if ($gpuDriven[0].checkpoints -cnotcontains $point) { throw "rg graph did not list GPUDriven/$point" }
    $resources = @(@{ id = 'gpuScene.GPUDriven.visibleInstanceCounter'; count = 1 })
    if ($point -eq 'AfterPass') {
        $resources += @(
            @{ id = 'gpuScene.GPUDriven.visibleInstanceIds'; count = 1 },
            @{ id = 'streaming.GPUDriven.activeHeader'; count = 1 },
            @{ id = 'streaming.GPUDriven.activeGroups'; count = 1 },
            @{ id = 'streaming.GPUDriven.pageTable'; count = 1 },
            @{ id = 'streaming.GPUDriven.requestHeader'; count = 1 },
            @{ id = 'streaming.GPUDriven.visibleClusters'; count = 1 },
            @{ id = 'GPUDriven.visibility'; roi = @{ x = 0; y = 0; width = 8; height = 8 } }
        )
    }
    foreach ($resource in $resources) {
        $available = @($gpuDriven[0].checkpointResources[$point] | Where-Object { $_.id -ceq $resource.id -and $_.capture })
        if ($available.Count -ne 1) { throw "Undiscoverable capture resource $($resource.id) at $point" }
    }
    @{ pass = 'GPUDriven'; checkpoint = $point; resources = $resources }
}
$batches += @{
    pass = 'FinalBlit'
    checkpoint = 'PostprocessParameters'
    resources = @(@{ id = 'FinalBlit.color'; roi = $center })
}
$spec = [System.IO.Path]::GetTempFileName()
try {
    @{ batches = @($batches) } | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $spec -Encoding utf8
    $captured = Invoke-DebugCli ($connection + @('capture', 'batch', '--spec', $spec, '--wait'))
} finally {
    Remove-Item -LiteralPath $spec -Force
}
$executions = @($captured.result.jobs | ForEach-Object {
    if ($_.status -ne 'ok' -or $_.result.state -ne 'Ready') { throw 'Capture did not become Ready' }
    $_.result.evidence.execution.value
} | Select-Object -Unique)
if ($executions.Count -ne 1) { throw 'Checkpoint group was split across executions' }
$job = $captured.result.jobs[2].result.job
$expressions = @(
    'buffers["streaming.GPUDriven.activeHeader"][0]',
    'buffers["streaming.GPUDriven.pageTable"]',
    'links["streaming.GPUDriven.activeGroups"].items[0]',
    'count(buffers["gpuScene.GPUDriven.visibleInstanceIds"], x => x >= gpuScene.stats.instanceCount)'
)
$online = foreach ($expression in $expressions) {
    Invoke-DebugCli ($connection + @('eval', $expression, '--job', $job))
}
$onlineStats = Invoke-DebugCli ($connection + @('jobs', 'get', $job, '--stats'))
$export = Invoke-DebugCli ($connection + @('capture', 'export', $job, '--out', $CaptureDirectory))
for ($index = 0; $index -lt $expressions.Count; ++$index) {
    $offline = Invoke-DebugCli @('--capture', $CaptureDirectory, 'eval', $expressions[$index])
    $expected = $online[$index].result.value | ConvertTo-Json -Depth 100 -Compress
    $actual = $offline.result.value | ConvertTo-Json -Depth 100 -Compress
    if ($expected -cne $actual) { throw "Online/offline mismatch: $($expressions[$index])" }
}
$offlineStats = Invoke-DebugCli @('--capture', $CaptureDirectory, 'stats')
if (($onlineStats.result.statistics | ConvertTo-Json -Depth 100 -Compress) -cne
    ($offlineStats.result | ConvertTo-Json -Depth 100 -Compress)) { throw 'Online/offline statistics differ' }
$colorJob = $captured.result.jobs[3].result.job
$colorQuery = 'buffers["FinalBlit.color"]'
$onlineColor = (Invoke-DebugCli ($connection + @('eval', $colorQuery, '--job', $colorJob))).result.value
if ($onlineColor.items.Count -ne 64 -or $onlineColor.truncated) { throw 'FinalBlit ROI did not return 64 pixels' }
$colorDirectory = Join-Path $CaptureDirectory 'FinalBlit'
$colorExport = Invoke-DebugCli ($connection + @('capture', 'export', $colorJob, '--out', $colorDirectory))
$offlineColor = (Invoke-DebugCli @('--capture', $colorDirectory, 'eval', $colorQuery)).result.value
if (($onlineColor | ConvertTo-Json -Depth 100 -Compress) -cne ($offlineColor | ConvertTo-Json -Depth 100 -Compress)) {
    throw 'Online and offline FinalBlit pixels differ'
}
@{
    status = 'passed'
    execution = $executions[0]
    checkpointCount = $captured.result.jobs.Count
    expressionsCompared = $expressions.Count + 1
    statisticsMatch = $true
    pendingPageCountBeforeCapture = $before.result.value
    capture = $export.result.directory
    postprocessCapture = $colorExport.result.directory
    postprocessPixels = $onlineColor.items.Count
    postprocessRegion = $center
} | ConvertTo-Json -Depth 5
