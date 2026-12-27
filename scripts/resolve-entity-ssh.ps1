param(
    [string]$Server,
    [string]$RemoteUser,
    [switch]$Preview
)
$ErrorActionPreference = 'Stop'
$config = Join-Path (Split-Path -Parent $PSScriptRoot) 'data/runs/entity-ssh.json'
if ((!$Server -or !$RemoteUser) -and (Test-Path -LiteralPath $config)) {
    $local = Get-Content -LiteralPath $config -Raw -Encoding UTF8 | ConvertFrom-Json
    if (!$Server) { $Server = $local.Server }
    if (!$RemoteUser) { $RemoteUser = $local.RemoteUser }
}
if (!$Server -or !$RemoteUser) {
    if (!$Preview) { throw 'Set -Server and -RemoteUser or configure data/runs/entity-ssh.json. See docs/entity-weights.md.' }
    if (!$Server) { $Server = 'server.example' }
    if (!$RemoteUser) { $RemoteUser = 'user' }
}
if ($Server -notmatch '\A[a-zA-Z0-9_][a-zA-Z0-9._-]*\z' -or $RemoteUser -notmatch '\A[a-zA-Z0-9_][a-zA-Z0-9._-]*\z') {
    throw 'Invalid SSH host or username.'
}
[pscustomobject]@{Target = "$RemoteUser@$Server"; RemoteUser = $RemoteUser}
