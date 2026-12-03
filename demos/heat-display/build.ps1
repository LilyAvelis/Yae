param([string] $OutputDirectory = 'target/heat-display')

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
. (Join-Path $repo 'scripts/demo-staging.ps1')
$stageRoot = [IO.Path]::GetFullPath($OutputDirectory, $repo)
New-Item -ItemType Directory -Path $stageRoot -Force | Out-Null
$outputDir = New-DemoStage $stageRoot
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$studio = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $studio) { throw 'Install Visual Studio C++ Build Tools and a Windows SDK.' }
if (-not $env:CUDA_PATH) { throw 'Set CUDA_PATH to the CUDA Toolkit.' }
$vcvars = Join-Path $studio 'VC/Auxiliary/Build/vcvars64.bat'
$compiler = Join-Path $env:CUDA_PATH 'bin/nvcc.exe'
$nvccVersion = & $compiler --version | Select-String 'Cuda compilation tools'
if ($LASTEXITCODE -ne 0) { throw 'nvcc version check failed' }
$source = Join-Path $PSScriptRoot 'native.cu'
Push-Location -LiteralPath $outputDir
try {
    $command = 'call "{0}" >nul && "{1}" -arch=sm_120 -std=c++17 -O3 -shared --cudart=static -Xcompiler=/EHsc "{2}" -o heat_display.dll d3d11.lib dxgi.lib d3dcompiler.lib dwmapi.lib user32.lib' -f $vcvars, $compiler, $source
    & cmd.exe /d /c $command | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "heat_display build failed ($LASTEXITCODE)" }
    Write-DemoManifest $outputDir 'heat-cuda-d3d11' @('heat_display.dll') @{ nvcc = $nvccVersion.Line }
    Write-Output (Join-Path $outputDir 'heat_display.dll')
} finally {
    Pop-Location
}
