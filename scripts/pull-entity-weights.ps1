# Run from the repository: .\scripts\pull-entity-weights.ps1 -Password
[CmdletBinding(SupportsShouldProcess)]
param(
    [switch]$Password,
    [switch]$IncludeControls,
    [string]$Server,
    [ValidateRange(0,65535)][int]$Port = 0,
    [string]$IdentityFile,
    [string]$RemoteUser
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$base = 'data/runs/ppo-picker-6h-20261129'
$local = Join-Path $repo $base
$connection = & (Join-Path $PSScriptRoot 'resolve-entity-ssh.ps1') -Server $Server -RemoteUser $RemoteUser -Port $Port -IdentityFile $IdentityFile -Preview:$WhatIfPreference
$remote = "$($connection.Target):/home/$($connection.RemoteUser)/Desktop/sts2-rl/$base"
$options = @('-P', "$($connection.Port)", '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15',
             '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3')
if ($Password) {
    $options += @('-o', 'BatchMode=no', '-o', 'PubkeyAuthentication=no',
                  '-o', 'PreferredAuthentications=keyboard-interactive,password')
} else {
    $options += @('-i', $connection.IdentityFile, '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes')
}

# Exported policy files only. Keep the original v0.114.0 experiment layout.
$files = [ordered]@{
    'entity-project-ar13-v1/run/G2.pt' = 'f416735edb29b776af3943d1b40250bff2919df3aab9c660086e55a25dfdd4ce'
}
if ($IncludeControls) {
    $files['entity-fixed-ar15-v1/run/F3.pt'] = 'c4a9351ac66daf12e362580d8061a4f5a011377b3e2cdd26b34835508a77ee04'
    $files['entity-balance-ar15-v1/run/N3.pt'] = 'ce8a3b16a2842f7fe346681c498aa5c11f18f020a7ffc2418a62f3253bdeef26'
    $files['entity-act2-distill-ar20-v1/run/Old.pt'] = 'd32b142ab8a484b56170e7c9c6c7a4dac5c0e3adbe353675353a6ea3d1ba19bf'
    $files['entity-act2-distill-ar20-v1/run/Fresh.pt'] = '50c916ea33a35f14845991bcdb8ba388015a6e55d0042b6193186c3984b74864'
}

foreach ($rel in $files.Keys) {
    $dest = Join-Path $local $rel
    $sha = $files[$rel]
    if (Test-Path -LiteralPath $dest) {
        if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ne $sha) {
            throw "Existing file has a different SHA256. Preserved: $dest"
        }
        Write-Host "Already verified: $dest"
        continue
    }
    if (!$PSCmdlet.ShouldProcess($dest, "Download $remote/$rel and verify SHA256")) { continue }
    $dir = Split-Path -Parent $dest
    [void][IO.Directory]::CreateDirectory($dir)
    $tmp = Join-Path $dir ('.' + [guid]::NewGuid().ToString('N') + '.part')
    try {
        & scp.exe @options "$remote/$rel" $tmp
        if ($LASTEXITCODE -ne 0) { throw "SCP failed ($LASTEXITCODE): $rel" }
        if ((Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $sha) {
            throw "Downloaded SHA256 mismatch: $rel"
        }
        [IO.File]::Move($tmp, $dest)
        Write-Host "Verified: $dest"
    } finally {
        if (Test-Path -LiteralPath $tmp -PathType Leaf) { Remove-Item -LiteralPath $tmp }
    }
}
