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
    [int]$Port = 0,
    [string]$IdentityFile,
    [string]$RemoteRepo = "~/Desktop/sts2-rl",
    [switch]$SkipUpload
)
$ErrorActionPreference = "Stop"

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Conn = & (Join-Path $PSScriptRoot "resolve-entity-ssh.ps1") -Server $Server -RemoteUser $RemoteUser -Port $Port -IdentityFile $IdentityFile
$Target = $Conn.Target

$SshOpts = @("-p", "$($Conn.Port)", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=25", "-o", "ServerAliveCountMax=4")
$ScpOpts = @("-P", "$($Conn.Port)", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15")
if ($Password) {
    $Auth = @("-o", "BatchMode=no", "-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=keyboard-interactive,password")
} else {
    $Auth = @("-i", $Conn.IdentityFile, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes")
}
$SshOpts += $Auth
$ScpOpts += $Auth

function Step($n, $msg, $color = "Cyan") { Write-Host "[$n] $msg" -ForegroundColor $color }

# ---- 1. 核对本地必备文件（含最新 R2 强权重 Unified-A0A10-R2-128x4.pt） ----
$R2Rel = "data/runs/local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt"
$R2Sha = "f171c944c842d2c50e359e642b3abea53370ccef377d7d5c5857335773edac1b"
$RelPaths = @(
    "data/runs/local-runtime/game-bin",
    "data/runs/local-runtime/upstream/game-v0.115.0",
    "data/runs/ppo-picker-6h-20261129/local-entity-architecture-payload-v1/ironclad_ema_v24782.pt",
    "data/runs/local-unified-v115-v1/training-128x4/Unified-128x4.pt",
    $R2Rel
)
foreach ($rel in $RelPaths) {
    $full = Join-Path $Repo $rel
    if (-not (Test-Path $full)) { throw "本地缺少必备文件：$full" }
}
Step "1/4" "本地 v0.115.0 运行时、教师、Unified-128x4.pt 与 Unified-A0A10-R2-128x4.pt 齐全" "Green"

# ---- 2. 打包并上传（跳过服务器上已校验一致的文件） ----
if (-not $SkipUpload) {
    $CheckCmd = @"
set -e
cd $RemoteRepo
base_ok=1
r2_ok=1
check() { [ -f "`$1" ] && [ "`$(sha256sum "`$1" | awk '{print `$1}')" = "`$2" ] || return 1; }
check data/runs/local-runtime/game-bin/sts2.dll 395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0 || base_ok=0
check data/runs/local-runtime/upstream/game-v0.115.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll 61c6db95c03d5e450fd48f7f4e10439372e22d9450b1602f69dfce57df031535 || base_ok=0
check data/runs/ppo-picker-6h-20261129/local-entity-architecture-payload-v1/ironclad_ema_v24782.pt 78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20 || base_ok=0
check data/runs/local-unified-v115-v1/training-128x4/Unified-128x4.pt 8237a1649dbc85c62625db7bfa0d93bddfc09c281a10fe9583ecb12d5c347155 || base_ok=0
check $R2Rel $R2Sha || r2_ok=0
echo "BASE_STATUS=`$base_ok R2_STATUS=`$r2_ok"
"@
    $CheckOut = ($CheckCmd -replace "`r`n", "`n") | & ssh @SshOpts $Target "bash -s"
    if ($LASTEXITCODE -ne 0) { throw "SSH 连接失败（$LASTEXITCODE）" }
    $BaseOk = ($CheckOut -match "BASE_STATUS=1")
    $R2Ok = ($CheckOut -match "R2_STATUS=1")
    if ($BaseOk -and $R2Ok) {
        Step "2/4" "服务器已有全部运行时与 R2 权重且 SHA-256 一致，跳过上传" "Green"
    } elseif ($BaseOk -and -not $R2Ok) {
        Step "2/4" "基础运行时已就绪，仅增量上传 Unified-A0A10-R2-128x4.pt（5.9 MB）..."
        & ssh @SshOpts $Target "mkdir -p $RemoteRepo/data/runs/local-a10-unified-r2-v1/training"
        if ($LASTEXITCODE -ne 0) { throw "远端建目录失败" }
        & scp @ScpOpts (Join-Path $Repo $R2Rel) "${Target}:${RemoteRepo}/${R2Rel}"
        if ($LASTEXITCODE -ne 0) { throw "scp 上传 R2 权重失败" }
        Step "2/4" "R2 权重增量上传完成" "Green"
    } else {
        $TarPath = Join-Path $env:TEMP "sts2_v115_bundle.tar.gz"
        Step "2/4" "打包 v0.115.0 运行时 + 教师 + Unified-128x4.pt + Unified-A0A10-R2-128x4.pt ..."
        Push-Location $Repo
        try {
            & tar -czf $TarPath `
                "data/runs/local-runtime/game-bin" `
                "data/runs/local-runtime/upstream/game-v0.115.0" `
                "data/runs/ppo-picker-6h-20261129/local-entity-architecture-payload-v1/ironclad_ema_v24782.pt" `
                "data/runs/local-unified-v115-v1/training-128x4/Unified-128x4.pt" `
                $R2Rel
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
& ssh @SshOpts $Target "set -e; cd $RemoteRepo; git fetch origin; git pull --ff-only origin master; chmod +x scripts/run_server_a10_migration.sh scripts/run_server_teacher_free_ppo.sh scripts/run_server_teacher_free_rest.sh"
if ($LASTEXITCODE -ne 0) { throw "服务器 git pull 失败（如服务器有未提交改动请先处理）" }

# ---- 4. 远端 GPU + .NET 9 + v0.115.0 引擎与 R2 权重自检 ----
Step "4/4" "执行远端 GPU / .NET 9 / v0.115.0 引擎与 R2 权重自检..."
$VerifyCmd = @"
set -e
cd $RemoteRepo
PY=`$( [ -x .venv-ppo/bin/python ] && echo .venv-ppo/bin/python || echo .venv/bin/python )
"`$PY" -X utf8 -u -c "
import sys
from scripts.train_a10_teacher_free_ppo import INIT_MODEL_PATH, INIT_MODEL_SHA, INIT_MODEL_ARM
from sts2_rl.local_core import setup_v115_runtime, load_entity_checkpoint
args, info = setup_v115_runtime('cuda', envs=4)
m, ck = load_entity_checkpoint(INIT_MODEL_PATH, expected_sha=INIT_MODEL_SHA, vocab_sha=info['vocab_sha256'], expected_arm=INIT_MODEL_ARM)
from sts2env.env import Sts2Env
env = Sts2Env(engine='csharp', log=sys.stderr)
obs = env.reset_run('IRONCLAD', 10, 'RLPT000000', obs_format=28)
env.close()
print('SERVER_READY', info['gpu_info'], 'dotnet=', args.dotnet, 'A10_actions=', obs.num_actions, 'init=', ck['arm'], 'params=', sum(p.numel() for p in m.parameters()))
"
"@
($VerifyCmd -replace "`r`n", "`n") | & ssh @SshOpts $Target "bash -s"
if ($LASTEXITCODE -ne 0) { throw "远端自检失败，请查看上方报错" }

Write-Host "`n=== 服务器已就绪！登录服务器启动纯无教师在线 RL v2 即可 ===" -ForegroundColor Green
Write-Host "  ssh -p $Port $Target" -ForegroundColor Yellow
Write-Host "  cd $RemoteRepo" -ForegroundColor Yellow
Write-Host "  ./scripts/run_server_teacher_free_rest.sh smoke    # 先跑 ~1-2 分钟冒烟验证" -ForegroundColor Yellow
Write-Host "  ./scripts/run_server_teacher_free_rest.sh start    # 后台启动完整 2 阶段（16 轮 ReST-EM + Exact-Fork DPO + 1024 A10/A0 盲测）" -ForegroundColor Yellow
Write-Host "  ./scripts/run_server_teacher_free_rest.sh status   # 随时查看每轮贪心验证曲线与进度" -ForegroundColor Yellow
