param(
    [ValidateSet('Launch','Status')][string]$Mode = 'Launch',
    [switch]$Password
)
$ErrorActionPreference = 'Stop'
$target = 'user@server.example'
$options = @('-T', '-p', '22', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=12')
if ($Password) {
    $options += @('-o', 'BatchMode=no', '-o', 'PubkeyAuthentication=no',
                  '-o', 'PreferredAuthentications=keyboard-interactive,password')
} else {
    $options += @('-i', (Join-Path $env:USERPROFILE '.ssh/id_ed25519'),
                  '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes')
}
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'resume_reseed_engine_diagnostic.py') -Raw -Encoding UTF8
$source | & ssh @options $target "~/Desktop/sts2-rl/.venv-ppo/bin/python -u - $Mode"
if ($LASTEXITCODE -ne 0) { throw "Engine diagnostic resume $Mode failed ($LASTEXITCODE)." }
