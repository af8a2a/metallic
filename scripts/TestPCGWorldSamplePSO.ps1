param(
    [string]$BuildDirectory = 'build-ci'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$buildPath = (Resolve-Path -LiteralPath $BuildDirectory).Path
$test = Join-Path $buildPath 'tests/MetallicRHITests.exe'
if (-not (Test-Path -LiteralPath $test -PathType Leaf)) { throw "Build MetallicRHITests in $buildPath first" }

$runPath = Join-Path $buildPath ('pcg-sample-pso-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $runPath | Out-Null
$variables = @('METALLIC_ANCIENT_RIFT_VALLEY_DAYLIGHT', 'METALLIC_SAMPLE_PSO_DIRECTORY',
    'METALLIC_SLANG_CACHE_DIRECTORY', 'METALLIC_PSO_CACHE_DIRECTORY')
$previous = @{}
foreach ($variable in $variables) { $previous[$variable] = [Environment]::GetEnvironmentVariable($variable, 'Process') }

function Read-CameraTurn([string]$LogPath, [int]$Turn) {
    $log = Get-Content -LiteralPath $LogPath -Raw
    $marker = [regex]::Escape("[Sample PSO Check] Begin turn=$Turn ")
    $end = [regex]::Escape("[Sample PSO Check] End turn=$Turn ")
    $match = [regex]::Match($log, "(?s)$marker(.*?)$end[^\r\n]*")
    if (-not $match.Success) { throw "Missing render markers for turn $Turn in $LogPath" }
    [ordered]@{
        slangCompiles = [regex]::Matches($match.Value, '\[Slang\] Begin compile ').Count
        pipelineCreates = [regex]::Matches($match.Value, '\[PipelineCreate\] Begin kind=').Count
    }
}

try {
    $env:METALLIC_ANCIENT_RIFT_VALLEY_DAYLIGHT = '1'
    $env:METALLIC_SAMPLE_PSO_DIRECTORY = Join-Path $runPath 'manifest'
    $result = [ordered]@{}
    foreach ($phase in @('record', 'replay')) {
        $env:METALLIC_SLANG_CACHE_DIRECTORY = Join-Path $runPath "$phase-slang"
        $env:METALLIC_PSO_CACHE_DIRECTORY = Join-Path $runPath "$phase-vulkan"
        $logPath = Join-Path $runPath "$phase.log"
        Write-Output "Running $phase with empty Metallic shader and Vulkan cache directories. Log $logPath"
        & $test --rhi-realtime '--gtest_filter=*ancient_rift_valley_daylight' *> $logPath
        if ($LASTEXITCODE -ne 0) { throw "$phase failed. See $logPath" }
        $log = Get-Content -LiteralPath $logPath -Raw
        if ($log -notmatch '\[ +PASSED +\] 1 test') { throw "$phase did not execute the GPU regression. See $logPath" }
        if ($phase -eq 'record' -and $log -notmatch '\[Sample PSO\] Saved .*pipelines=[1-9][0-9]*') {
            throw "Recording produced no pipeline recipes. See $logPath"
        }
        if ($phase -eq 'replay' -and $log -notmatch '\[Sample PSO\] End warmup .*compute=[1-9][0-9]*') {
            throw "No compute pipelines were replayed. See $logPath"
        }
        $result[$phase] = [ordered]@{
            openingView = Read-CameraTurn $logPath 0
            firstSkyTurn = Read-CameraTurn $logPath 1
        }
    }
    $result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $runPath 'Summary.json')
    $result | ConvertTo-Json -Depth 5
    if ($result.replay.openingView.slangCompiles -ge $result.record.openingView.slangCompiles -or
        $result.replay.openingView.pipelineCreates -ge $result.record.openingView.pipelineCreates) {
        throw "Manifest replay did not reduce opening-view compilation and pipeline creation. See $runPath"
    }
    if ($result.replay.firstSkyTurn.slangCompiles -or $result.replay.firstSkyTurn.pipelineCreates) {
        throw "First sky turn still compiled shaders or created pipelines. See $runPath"
    }
} finally {
    foreach ($variable in $variables) { [Environment]::SetEnvironmentVariable($variable, $previous[$variable], 'Process') }
}
