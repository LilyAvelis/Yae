function New-DemoStage([string] $Root) {
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $stage = Join-Path $Root "$stamp-$([IO.Path]::GetRandomFileName())"
    New-Item -ItemType Directory -Path $stage | Out-Null
    $stage
}

function Write-DemoManifest(
    [string] $Stage,
    [string] $BuildProfile,
    [string[]] $Paths,
    [hashtable] $Tools
) {
    $files = foreach ($path in $Paths) {
        $item = Get-Item -LiteralPath (Join-Path $Stage $path)
        if ($item.PSIsContainer) {
            Get-ChildItem -LiteralPath $item.FullName -Recurse -File
        } else {
            $item
        }
    }
    $artifacts = foreach ($file in ($files | Sort-Object FullName)) {
        [ordered]@{
            path = [IO.Path]::GetRelativePath($Stage, $file.FullName).Replace('\', '/')
            bytes = $file.Length
            sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
    [ordered]@{
        profile = $BuildProfile
        built_utc = [DateTime]::UtcNow.ToString('o')
        tools = $Tools
        artifacts = @($artifacts)
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $Stage 'artifacts.json') -Encoding utf8
}
