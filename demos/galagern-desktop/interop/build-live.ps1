param(
    [Parameter(Mandatory)][string] $Output,
    [Parameter(Mandatory)][string] $Unity
)

$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio C++ x64 build tools are required' }
if (!$env:CUDA_PATH) { throw 'CUDA_PATH is required' }

$outputPath = [IO.Path]::GetFullPath($Output)
New-Item -Path $outputPath -ItemType Directory -Force | Out-Null
$vcvars = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
$pluginApi = Join-Path (Split-Path -Parent $Unity) 'Data/PluginAPI'
$source = Join-Path $PSScriptRoot 'live_bridge.cpp'
$dll = Join-Path $outputPath 'GalagernGpuBridge.dll'
$commands = Join-Path $outputPath 'build-gpu-bridge.cmd'
$cuda = $env:CUDA_PATH
@"
@echo off
call "$vcvars"
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /LD /I"$pluginApi" /I"$cuda\include" "$source" /link /OUT:"$dll" /LIBPATH:"$cuda\lib\x64" cuda.lib d3d12.lib dxgi.lib
exit /b %errorlevel%
"@ | Set-Content -LiteralPath $commands -Encoding ASCII
Push-Location -LiteralPath $outputPath
try {
    & cmd.exe /d /c $commands | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "GPU bridge compilation failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
if (!(Test-Path -LiteralPath $dll)) { throw 'GPU bridge DLL was not created' }
$dll
