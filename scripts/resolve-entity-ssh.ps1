param(
    [string]$Server,
    [string]$RemoteUser,
    [int]$Port = 0,
    [string]$IdentityFile,
    [switch]$Preview
)
$ErrorActionPreference = 'Stop'
$config = Join-Path (Split-Path -Parent $PSScriptRoot) 'data/runs/entity-ssh.json'
$local = $null
if (Test-Path -LiteralPath $config) {
    $local = Get-Content -LiteralPath $config -Raw -Encoding UTF8 | ConvertFrom-Json
    if (!$Server -and $local.Server) { $Server = $local.Server }
    if (!$RemoteUser -and $local.RemoteUser) { $RemoteUser = $local.RemoteUser }
    if ($Port -le 0 -and $local.Port) { $Port = [int]$local.Port }
    if (!$IdentityFile -and $local.IdentityFile) { $IdentityFile = [string]$local.IdentityFile }
}
if (!$Server -or !$RemoteUser) {
    if (!$Preview) { throw 'Set -Server and -RemoteUser or configure data/runs/entity-ssh.json. See docs/entity-weights.md.' }
    if (!$Server) { $Server = 'server.example' }
    if (!$RemoteUser) { $RemoteUser = 'user' }
}
if ($Port -le 0) { $Port = 22 }
if (!$IdentityFile) { $IdentityFile = (Join-Path $HOME '.ssh/id_ed25519') }
elseif ($IdentityFile.StartsWith('~/')) { $IdentityFile = Join-Path $HOME $IdentityFile.Substring(2) }
if ($Server -notmatch '\A[a-zA-Z0-9_][a-zA-Z0-9._-]*\z' -or $RemoteUser -notmatch '\A[a-zA-Z0-9_][a-zA-Z0-9._-]*\z') {
    throw 'Invalid SSH host or username.'
}
[pscustomobject]@{Target = "$RemoteUser@$Server"; RemoteUser = $RemoteUser; Port = $Port; IdentityFile = $IdentityFile}
