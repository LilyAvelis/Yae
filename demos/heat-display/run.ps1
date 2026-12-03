param(
    [ValidateSet('compare', 'yae', 'numpy')]
    [string] $Mode = 'compare',
    [ValidateSet('numpy-first', 'yae-first')]
    [string] $Order = 'numpy-first',
    [int] $Size = 1024,
    [int] $Steps = 16,
    [double] $Fps = 20,
    [int] $Frames = 90,
    [int] $Warmup = 12,
    [int] $Window = 720,
    [string] $Json,
    [string] $Preview,
    [string] $Dll
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$dll = if ($Dll) { (Resolve-Path -LiteralPath $Dll).Path } else {
    & (Join-Path $PSScriptRoot 'build.ps1')
}

$venv = Join-Path $repo 'target/heat-show-python'
$python = Join-Path $venv 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed.' }
}
& $python -c "import numpy; raise SystemExit(numpy.__version__ != '2.2.6')" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $python -m pip install 'numpy==2.2.6'
    if ($LASTEXITCODE -ne 0) { throw 'NumPy installation failed.' }
}
$launchArgs = @(
    '-u', (Join-Path $PSScriptRoot 'demo.py'), '--dll', $dll,
    '--mode', $Mode, '--order', $Order, '--size', $Size, '--steps', $Steps,
    '--fps', $Fps.ToString([cultureinfo]::InvariantCulture), '--frames', $Frames,
    '--window', $Window, '--warmup', $Warmup
)
if ($Json) { $launchArgs += @('--json', $Json) }
if ($Preview) { $launchArgs += @('--preview', $Preview) }
& $python @launchArgs
exit $LASTEXITCODE
