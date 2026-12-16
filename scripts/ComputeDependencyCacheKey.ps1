[CmdletBinding()]
param(
    [ValidateSet('Debug', 'RelWithDebInfo', 'Release')]
    [string]$BuildType = 'Debug',
    [switch]$EnableOpenUSD,
    [bool]$EnableOpenRigLogic = $true,
    [bool]$EnableOzzAnimation = $true
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$repositoryRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repositoryRoot

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vswhereExitCode = $LASTEXITCODE
if ($vswhereExitCode -ne 0) {
    exit $vswhereExitCode
}
if (-not $installation) {
    $installation = & $vswhere -prerelease -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $vswherePrereleaseExitCode = $LASTEXITCODE
    if ($vswherePrereleaseExitCode -ne 0) {
        exit $vswherePrereleaseExitCode
    }
}
if (-not $installation) {
    throw 'No Visual Studio installation with the x64 C++ tools was found.'
}
$devCmd = Join-Path $installation 'Common7/Tools/VsDevCmd.bat'
# Capture, never print, the environment. The && preserves a failing VsDevCmd status.
$environment = & $env:ComSpec /d /s /c "call `"$devCmd`" -no_logo -arch=x64 -host_arch=x64 >nul && set"
$devCmdExitCode = $LASTEXITCODE
if ($devCmdExitCode -ne 0) {
    exit $devCmdExitCode
}
foreach ($line in $environment) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}
Remove-Variable environment

$compiler = Get-Command cl.exe -ErrorAction Stop
$compilerVersion = (Get-Item -LiteralPath $compiler.Source).VersionInfo.ProductVersion
$cmakeVersion = (& cmake --version | Select-Object -First 1)
$cmakeExitCode = $LASTEXITCODE
if ($cmakeExitCode -ne 0) {
    exit $cmakeExitCode
}
$ninjaVersion = (& ninja --version | Select-Object -First 1)
$ninjaExitCode = $LASTEXITCODE
if ($ninjaExitCode -ne 0) {
    exit $ninjaExitCode
}

$inputs = [System.Collections.Generic.List[string]]::new()
$inputs.Add('Metallic dependency cache key v2')
$inputs.Add("os=win64")
$inputs.Add("build_type=$BuildType")
$inputs.Add("openusd=$(if ($EnableOpenUSD) { 'ON' } else { 'OFF' })")
$inputs.Add("openriglogic=$(if ($EnableOpenRigLogic) { 'ON' } else { 'OFF' })")
$inputs.Add("ozz=$(if ($EnableOzzAnimation) { 'ON' } else { 'OFF' })")
$inputs.Add("cl=$compilerVersion")
$inputs.Add("vc_tools=$env:VCToolsVersion")
$inputs.Add("windows_sdk=$env:WindowsSDKVersion")
$inputs.Add("cmake=$cmakeVersion")
$inputs.Add("ninja=$ninjaVersion")

$recipeFiles = @(
    'cmake/DependencyOptions.cmake',
    'cmake/DependencyCache.cmake',
    'cmake/CompilerLauncher.cmake',
    'cmake/RunMsvcCompiler.cmake',
    'cmake/GitSubmodules.cmake',
    'cmake/dependencies/CMakeLists.txt',
    'cmake/dependencies/ConfigureDependency.cmake',
    'CMakePresets.json'
)
foreach ($recipe in $recipeFiles) {
    $recipePath = Join-Path $repositoryRoot $recipe
    $recipeHash = (Get-FileHash -LiteralPath $recipePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $inputs.Add("$recipe=$recipeHash")
}

$dependencies = [System.Collections.Generic.List[string]]::new()
$dependencies.Add('SDL3')
$dependencies.Add('spdlog')
if ($EnableOpenRigLogic) {
    $dependencies.Add('OpenRigLogic')
}
if ($EnableOzzAnimation) {
    $dependencies.Add('ozz-animation')
}
if ($EnableOpenUSD) {
    $dependencies.Add('oneTBB')
    $dependencies.Add('OpenUSD')
}
foreach ($dependency in $dependencies) {
    $treeEntry = (& git ls-tree HEAD "External/$dependency" | Select-Object -First 1)
    $gitExitCode = $LASTEXITCODE
    if ($gitExitCode -ne 0 -or $treeEntry -notmatch '^160000 commit ([0-9a-f]+)') {
        throw "Cannot determine locked revision for External/$dependency"
    }
    $inputs.Add("External/$dependency=$($matches[1])")
}

$canonical = ($inputs -join "`n") + "`n"
$sha256 = [System.Security.Cryptography.SHA256]::Create()
try {
    $digestBytes = $sha256.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($canonical))
} finally {
    $sha256.Dispose()
}
$digest = ([System.BitConverter]::ToString($digestBytes) -replace '-', '').ToLowerInvariant()
$cacheKey = "metallic-deps-v2-win64-$($BuildType.ToLowerInvariant())-$($digest.Substring(0, 32))"

if ($env:GITHUB_OUTPUT) {
    Add-Content -LiteralPath $env:GITHUB_OUTPUT -Value "key=$cacheKey" -Encoding utf8
}
Write-Output $cacheKey
