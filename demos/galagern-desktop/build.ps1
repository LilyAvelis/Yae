param(
    [string] $Unity = 'C:\Program Files\Unity\Hub\Editor\6000.3.29f1\Editor\Unity.exe',
    [string] $OutputDirectory = 'target/galagern-desktop',
    [switch] $GpuBridge,
    [string] $GpuPlugin
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
. (Join-Path $repo 'scripts/demo-staging.ps1')
$stageRoot = [IO.Path]::GetFullPath($OutputDirectory, $repo)
New-Item -ItemType Directory -Path $stageRoot -Force | Out-Null
$output = New-DemoStage $stageRoot
$project = Join-Path $output 'Unity'
$log = Join-Path $output 'build.log'
$player = Join-Path $output 'Player/Galagern.exe'
$editorPath = (Resolve-Path -LiteralPath $Unity).Path
$editorVersion = (Get-Item -LiteralPath $editorPath).VersionInfo.ProductVersion
if ($editorVersion -notmatch '^6000\.3\.29f1(?:\D|$)') {
    throw "Unity 6000.3.29f1 is required. Found $editorVersion"
}
New-Item -ItemType Directory -Path $project -Force | Out-Null
foreach ($directory in 'Assets', 'Packages', 'ProjectSettings') {
    Copy-Item -Path (Join-Path $PSScriptRoot "Unity/$directory") -Destination $project -Recurse -Force
}
$artifacts = @('Player')
$buildProfile = 'unity-cpu-atlas'
$toolVersions = @{ unity = $editorVersion }
if ($GpuBridge -or $GpuPlugin) {
    $buildProfile = 'unity-cuda-d3d12'
    $dll = if ($GpuPlugin) {
        $source = (Resolve-Path -LiteralPath $GpuPlugin).Path
        $copy = Join-Path $output 'GalagernGpuBridge.dll'
        Copy-Item -LiteralPath $source -Destination $copy
        $copy
    } else {
        & (Join-Path $PSScriptRoot 'interop/build-live.ps1') -Output $output -Unity $editorPath
    }
    $artifacts += 'GalagernGpuBridge.dll'
    $toolVersions.gpu_plugin = if ($GpuPlugin) { 'supplied' } else { 'built from source' }
    $plugins = Join-Path $project 'Assets/Plugins/x86_64'
    New-Item -ItemType Directory -Path $plugins -Force | Out-Null
    Copy-Item -LiteralPath $dll -Destination $plugins -Force
}
$arguments = @('-batchmode', '-quit', '-projectPath', "`"$project`"",
    '-executeMethod', 'DesktopBuild.Build', '-logFile', "`"$log`"")
$previousPlayer = $env:GALAGERN_PLAYER_PATH
try {
    $env:GALAGERN_PLAYER_PATH = $player
    $editor = Start-Process -FilePath $editorPath -ArgumentList $arguments -WindowStyle Hidden -Wait -PassThru
} finally {
    $env:GALAGERN_PLAYER_PATH = $previousPlayer
}
if ($editor.ExitCode -ne 0) {
    Get-Content -LiteralPath $log -Tail 50
    throw "Unity build failed ($($editor.ExitCode)). See $log"
}
if (!(Test-Path -LiteralPath $player -PathType Leaf)) {
    throw "Unity did not produce a Player. See $log"
}
Write-DemoManifest $output $buildProfile $artifacts $toolVersions
$player
