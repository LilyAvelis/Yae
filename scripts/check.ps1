param(
    [ValidateSet('Host', 'LinuxCross', 'WindowsCuda', 'WindowsBrowser')]
    [string] $BuildProfile = 'Host',
    [ValidateSet('ptx', 'cubin')]
    [string] $Artifact = 'cubin',
    [string] $TargetDirectory,
    [switch] $Offline
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (!$TargetDirectory) {
    $TargetDirectory = "target/check-$($BuildProfile.ToLowerInvariant())"
}
$target = [IO.Path]::GetFullPath($TargetDirectory, $repo)
$previousArtifact = $env:YAE_GALAGERN_GPU_ARTIFACT
$previousToolchain = $env:YAE_GALAGERN_GPU_TOOLCHAIN
$previousPtxas = $env:YAE_GALAGERN_PTXAS
$previousTestExe = $env:YAE_TEST_EXE
$previousMediaCuda = $env:YAE_TEST_MEDIA_CUDA
$common = @('--locked', '--release', '--target-dir', $target)
$portableTargets = @('--bin', 'yae', '--test', 'galagern_device_host', '--test', 'yae1_matrix',
    '--example', 'dao_file_types', '--example', 'galagern_packages', '--example', 'galagern_spiral_program')
if ($Offline) { $common += '--offline' }

function Invoke-VerifiedCargo {
    & cargo @args
    if ($LASTEXITCODE -ne 0) { throw "Cargo failed ($LASTEXITCODE): $args" }
}

Push-Location -LiteralPath $repo
try {
    $env:YAE_GALAGERN_GPU_TOOLCHAIN = 'nightly-2026-02-11'
    $env:YAE_GALAGERN_GPU_ARTIFACT = if ($BuildProfile -like 'Windows*') { $Artifact } else { 'off' }
    if ($IsWindows -and $env:YAE_GALAGERN_GPU_ARTIFACT -eq 'cubin' -and !$env:YAE_GALAGERN_PTXAS) {
        $env:YAE_GALAGERN_PTXAS = (Get-Command ptxas.exe -CommandType Application).Source
    }
    $env:YAE_TEST_EXE = Join-Path $target 'release/yae.exe'
    switch ($BuildProfile) {
        'Host' {
            Invoke-VerifiedCargo fmt --all -- --check
            if ($IsWindows) {
                Invoke-VerifiedCargo clippy @common --all-targets -- -D warnings
                Invoke-VerifiedCargo test @common
                Invoke-VerifiedCargo build @common --bin yae
                $env:YAE_TEST_MEDIA_CUDA = $null
                & python -B -X utf8 tests/test_dao_host.py -v
                if ($LASTEXITCODE -ne 0) { throw 'Windows DAO host tests failed.' }
            } else {
                Invoke-VerifiedCargo clippy @common @portableTargets -- -D warnings
                Invoke-VerifiedCargo test @common --test galagern_device_host --test yae1_matrix
            }
        }
        'LinuxCross' {
            Invoke-VerifiedCargo check @common @portableTargets --target x86_64-unknown-linux-musl
        }
        'WindowsCuda' {
            if (!$IsWindows) { throw 'WindowsCuda requires Windows.' }
            Invoke-VerifiedCargo test @common --test galagern --test galagern_os --test gpu_parity --test yae1_matrix -- --include-ignored --test-threads=1
            Invoke-VerifiedCargo test @common --bin yae -- --ignored --test-threads=1 --skip native::galagern::html
            $env:YAE_TEST_MEDIA_CUDA = '1'
            & python -B -X utf8 tests/test_dao_host.py DaoHostTests.test_media_gpu_matches_catalog_order_filters_and_limit -v
            if ($LASTEXITCODE -ne 0) { throw 'CUDA media parity failed.' }
        }
        'WindowsBrowser' {
            if (!$IsWindows) { throw 'WindowsBrowser requires Windows.' }
            Invoke-VerifiedCargo test @common --bin yae native::galagern::html -- --include-ignored --test-threads=1
            Invoke-VerifiedCargo test @common --bin yae native::galagern::browser_sandbox
        }
    }
} finally {
    $env:YAE_GALAGERN_GPU_ARTIFACT = $previousArtifact
    $env:YAE_GALAGERN_GPU_TOOLCHAIN = $previousToolchain
    $env:YAE_GALAGERN_PTXAS = $previousPtxas
    $env:YAE_TEST_EXE = $previousTestExe
    $env:YAE_TEST_MEDIA_CUDA = $previousMediaCuda
    Pop-Location
}
