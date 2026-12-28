<#
.SYNOPSIS
    将本机已校验的 v0.115.0 无头运行时、教师权重与冻结 Unified-128x4.pt（共约 196 MB）同步到远程 Linux 服务器，
    拉取最新 Git 代码并完成 GPU + .NET 9 + v0.115.0 一键自检。
.EXAMPLE
    .\scripts\sync_v115_to_server.ps1
    .\scripts\sync_v115_to_server.ps1 -Password
#>
param(
    [switch]$Password,
    [string]$Server,
    [string]$RemoteUser,
    [int]$Port = 22,
    [string]$RemoteRepo = "~/Desktop/sts2-rl",
    [switch]$SkipUpload
)
$ErrorActionPreference = "Stop"

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Target = (& (Join-Path $PSScriptRoot "resolve-entity-ssh.ps1") -Server $Server -RemoteUser $RemoteUser).Target

$SshOpts = @("-p", "$Port", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=25", "-o", "ServerAliveCountMax=4")
$ScpOpts = @("-P", "$Port", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15")
if ($Password) {
    $Auth = @("-o", "BatchMode=no", "-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=keyboard-interactive,password")
} else {
    $Key = Join-Path $env:USERPROFILE ".ssh\id_ed25519"
    $Auth = @("-i", $Key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes")
}
$SshOpts += $Auth
$ScpOpts += $Auth

function Step($n, $msg, $color = "Cyan") { Write-Host "[$n] $msg" -ForegroundColor $color }

# ---- 1. 核对本地 4 项必备文件 ----
$RelPaths = @(
    "data/runs/local-runtime/game-bin",
    "data/runs/local-runtime/upstream/game-v0.115.0",
    "data/runs/ppo-picker-6h-20261129/local-entity-architecture-payload-v1/ironclad_ema_v24782.pt",
    "data/runs/local-unified-v115-v1/training-128x4/Unified-128x4.pt"
)
foreach ($rel in $RelPaths) {
    $full = Join-Path $Repo $rel
    if (-not (Test-Path $full)) { throw "本地缺少必备文件：$full" }
}
Step "1/4" "本地 v0.115.0 运行时、教师与 Unified-128x4.pt 齐全" "Green"

# ---- 2. 打包并上传（跳过服务器上已校验一致的文件） ----
if (-not $SkipUpload) {
    $CheckCmd = @"
set -e
cd $RemoteRepo
ok=1
check() { [ -f "`$1" ] && [ "`$(sha256sum "`$1" | awk '{print `$1}')" = "`$2" ] || ok=0; }
check data/runs/local-runtime/game-bin/sts2.dll 395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0
check data/runs/local-runtime/upstream/game-v0.115.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll 61c6db95c03d5e450fd48f7f4e10439372e22d9450b1602f69dfce57df031535
check data/runs/ppo-picker-6h-20261129/local-entity-architecture-payload-v1/ironclad_ema_v24782.pt 78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20
check data/runs/local-unified-v115-v1/training-128x4/Unified-128x4.pt 8237a1649dbc85c62625db7bfa0d93bddfc09c281a10fe9583ecb12d5c347155
echo "SYNC_STATUS=`$ok"
"@
    $CheckOut = ($CheckCmd -replace "`r`n", "`n") | & ssh @SshOpts $Target "bash -s"
    if ($LASTEXITCODE -ne 0) { throw "SSH 连接失败（$LASTEXITCODE）" }
    if ($CheckOut -match "SYNC_STATUS=1") {
        Step "2/4" "服务器已有全部 4 项且 SHA-256 一致，跳过上传" "Green"
    } else {
        $TarPath = Join-Path $env:TEMP "sts2_v115_bundle.tar.gz"
        Step "2/4" "打包 v0.115.0 运行时 + 教师 + Unified-128x4.pt（约 196 MB 原始 / ~85 MB 压缩）..."
        Push-Location $Repo
        try {
            & tar -czf $TarPath `
                "data/runs/local-runtime/game-bin" `
                "data/runs/local-runtime/upstream/game-v0.115.0" `
                "data/runs/ppo-picker-6h-20261129/local-entity-architecture-payload-v1/ironclad_ema_v24782.pt" `
                "data/runs/local-unified-v115-v1/training-128x4/Unified-128x4.pt"
            if ($LASTEXITCODE -ne 0) { throw "tar 打包失败" }
        } finally { Pop-Location }
        $Mb = [Math]::Round((Get-Item $TarPath).Length / 1MB, 1)
        Step "2/4" "上传 $TarPath ($Mb MB) 到 ${Target}:/tmp/sts2_v115_bundle.tar.gz ..."
        & scp @ScpOpts $TarPath "${Target}:/tmp/sts2_v115_bundle.tar.gz"
        if ($LASTEXITCODE -ne 0) { throw "scp 上传失败" }
        Remove-Item $TarPath -Force -ErrorAction SilentlyContinue
        $UnpackCmd = "set -e; mkdir -p $RemoteRepo; tar -xzf /tmp/sts2_v115_bundle.tar.gz -C $RemoteRepo; rm -f /tmp/sts2_v115_bundle.tar.gz"
        & ssh @SshOpts $Target $UnpackCmd
        if ($LASTEXITCODE -ne 0) { throw "服务器解压失败" }
        Step "2/4" "上传并解压完成" "Green"
    }
}

# ---- 3. 拉取最新 Git 代码 ----
Step "3/4" "在服务器执行 git pull --ff-only ..."
& ssh @SshOpts $Target "set -e; cd $RemoteRepo; git fetch origin; git pull --ff-only origin master; chmod +x scripts/run_server_a10_migration.sh"
if ($LASTEXITCODE -ne 0) { throw "服务器 git pull 失败（如服务器有未提交改动请先处理）" }

# ---- 4. 远端 GPU + .NET 9 + v0.115.0 引擎自检 ----
Step "4/4" "执行远端 GPU / .NET 9 / v0.115.0 引擎自检..."
$VerifyCmd = @"
set -e
cd $RemoteRepo
PY=`$( [ -x .venv-ppo/bin/python ] && echo .venv-ppo/bin/python || echo .venv/bin/python )
"`$PY" -X utf8 -u -c "
import sys
from sts2_rl.local_core import setup_v115_runtime, UNIFIED_MODEL_PATH, UNIFIED_MODEL_SHA, load_entity_checkpoint
args, info = setup_v115_runtime('cuda', envs=4)
m, ck = load_entity_checkpoint(UNIFIED_MODEL_PATH, expected_sha=UNIFIED_MODEL_SHA, vocab_sha=info['vocab_sha256'], expected_arm='Unified128x4')
from sts2env.env import Sts2Env
env = Sts2Env(engine='csharp', log=sys.stderr)
obs = env.reset_run('IRONCLAD', 10, 'LZMT000000', obs_format=28)
env.close()
print('SERVER_READY', info['gpu_info'], 'dotnet=', args.dotnet, 'A10_actions=', obs.num_actions, 'params=', sum(p.numel() for p in m.parameters()))
"
"@
($VerifyCmd -replace "`r`n", "`n") | & ssh @SshOpts $Target "bash -s"
if ($LASTEXITCODE -ne 0) { throw "远端自检失败，请查看上方报错" }

Write-Host "`n=== 服务器已就绪！下一步登录服务器启动即可 ===" -ForegroundColor Green
Write-Host "  ssh -p $Port $Target" -ForegroundColor Yellow
Write-Host "  cd $RemoteRepo" -ForegroundColor Yellow
Write-Host "  ./scripts/run_server_a10_migration.sh smoke    # 先跑 ~1 分钟冒烟验证" -ForegroundColor Yellow
Write-Host "  ./scripts/run_server_a10_migration.sh start    # 后台启动完整 3 阶段（采数 -> 训练 -> A10/A0 1024 配对评测 + 反序复跑）" -ForegroundColor Yellow
Write-Host "  ./scripts/run_server_a10_migration.sh status   # 随时查看进度与日志" -ForegroundColor Yellow
