[CmdletBinding(DefaultParameterSetName = 'BuildAndRun')]
param(
    [ValidatePattern('^[A-Za-z][A-Za-z0-9_]*$')]
    [string]$Target = 'Metallic',

    [ValidateSet('metallic-dev', 'metallic-release', 'metallic-relwithdebinfo', 'metallic-ci', 'metallic-full')]
    [string]$Preset = 'metallic-relwithdebinfo',

    [Parameter(Mandatory, ParameterSetName = 'BuildOnly')]
    [switch]$BuildOnly,

    [Parameter(Mandatory, ParameterSetName = 'RunOnly')]
    [switch]$RunOnly,

    [Parameter(ParameterSetName = 'BuildAndRun')]
    [Parameter(ParameterSetName = 'RunOnly')]
    [string[]]$ProgramArguments = @(),

    [string]$ExecutablePath
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$buildDirectory = 'build-' + $Preset.Substring('metallic-'.Length)

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if (-not $RunOnly) {
        $cachePath = Join-Path $buildDirectory 'CMakeCache.txt'
        $hasCache = Test-Path -LiteralPath $cachePath -PathType Leaf
        $toolsetArgument = ''
        if ($hasCache) {
            $compilerEntry = Select-String -LiteralPath $cachePath -Pattern '^CMAKE_CXX_COMPILER:[^=]+=' | Select-Object -First 1
            if ($compilerEntry.Line -notmatch '^CMAKE_CXX_COMPILER:[^=]+=(.+)/VC/Tools/MSVC/([^/]+)/bin/Hostx64/x64/cl\.exe$') {
                throw "Expected a configured x64 MSVC toolchain in $cachePath."
            }
            $installation = $Matches[1]
            $toolsetArgument = "-vcvars_ver=$($Matches[2])"
        } else {
            $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
            $installation = & $vswhere -latest -prerelease -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            if ($LASTEXITCODE -ne 0 -or -not $installation) {
                throw 'No Visual Studio installation with x64 C++ build tools was found.'
            }
        }

        $vcvars = Join-Path $installation 'VC/Auxiliary/Build/vcvars64.bat'
        if (-not (Test-Path -LiteralPath $vcvars -PathType Leaf)) {
            throw "Missing Visual Studio environment script: $vcvars"
        }
        $configureCommand = if (-not $hasCache) { "cmake --preset $Preset" }
        if ($Target -eq 'MetallicPCGWorld') {
            $pythonEntry = if ($hasCache) {
                Select-String -LiteralPath $cachePath -Pattern '^_?Python3_EXECUTABLE:[^=]+=(.+)$' | Select-Object -First 1
            }
            $pythonExecutable = if ($pythonEntry) { $pythonEntry.Matches[0].Groups[1].Value }
            if (-not $pythonExecutable -or -not (Test-Path -LiteralPath $pythonExecutable -PathType Leaf)) {
                $workspacePython = Join-Path (Get-Location).Path '.venv/Scripts/python.exe'
                $pythonExecutable = if (Test-Path -LiteralPath $workspacePython -PathType Leaf) {
                    $workspacePython
                } else {
                    (Get-Command python.exe -CommandType Application -All -ErrorAction SilentlyContinue |
                        Where-Object { $_.Source -notlike '*\Microsoft\WindowsApps\*' } |
                        Select-Object -First 1).Source
                }
                if (-not $pythonExecutable -and (Get-Command uv.exe -ErrorAction SilentlyContinue)) {
                    $pythonExecutable = & uv.exe --no-config python find --no-python-downloads
                    if ($LASTEXITCODE -ne 0) { $pythonExecutable = $null }
                }
                if (-not $pythonExecutable) {
                    throw 'MetallicPCGWorld requires Python 3 to bake the terrain. Use a workspace .venv or put Python on PATH.'
                }

                # CMake omits the terrain targets if the build was configured without Python.
                if ($hasCache) { $configureCommand = "cmake -S . -B $buildDirectory" }
                $configureCommand += " `"-DPython3_EXECUTABLE=$pythonExecutable`""
            }

            & $pythonExecutable -B -c 'import numpy, OpenEXR, PIL'
            if ($LASTEXITCODE -ne 0) {
                throw "Install Tools/requirements-terrain.txt using $pythonExecutable to build MetallicPCGWorld."
            }
        }

        $buildCommand = "cmake --build $buildDirectory --target $Target --parallel 4"
        if ($configureCommand) {
            $buildCommand = "$configureCommand && $buildCommand"
        }
        & $env:ComSpec /d /s /c "call `"$vcvars`" $toolsetArgument && $buildCommand"
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }

    if (-not $BuildOnly) {
        if (-not $ExecutablePath) {
            $ExecutablePath = switch ($Target) {
                'MetallicCtl' { 'Source/metallicctl.exe' }
                'MetallicTracy' { 'Tools/MetallicTracy.exe' }
                default { "Source/$Target.exe" }
            }
        }
        $executable = Join-Path $buildDirectory $ExecutablePath
        if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
            throw "Executable not found: $executable"
        }
        & (Resolve-Path -LiteralPath $executable).Path @ProgramArguments
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
