<#
.SYNOPSIS
    构建并安装 STS2-RL 实机连接 Mod（Sts2RlBridge，适配 StS2 v0.115.0 + Unified-128x4）。
.PARAMETER GameDir
    Steam 游戏根目录（含 data_sts2_windows_x86_64\sts2.dll）。不传则自动探测。
.PARAMETER NoInstall
    仅构建 Release DLL，不复制到游戏 mods\ 目录。
.EXAMPLE
    .\scripts\install_live_mod.ps1
    .\scripts\install_live_mod.ps1 -GameDir "D:\SteamLibrary\steamapps\common\Slay the Spire 2"
#>
param(
    [string]$GameDir,
    [switch]$NoInstall
)
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Csproj = Join-Path $RepoRoot "mod\Sts2RlBridge\Sts2RlBridge.csproj"
$ExpectedDllSha = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"

function Step($n, $msg, $color = "Green") { Write-Host "[$n] $msg" -ForegroundColor $color }

# ---- 1. 检查 .NET 9 SDK ----
if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
    Write-Host "未检测到 dotnet，请安装 .NET 9 SDK。" -ForegroundColor Red
    exit 1
}
$sdks = dotnet --list-sdks
if (-not ($sdks -match "^9\.")) {
    Write-Host "未检测到 .NET 9 SDK：$sdks" -ForegroundColor Red
    exit 1
}
Step "1/4" ".NET 9 SDK OK"

# ---- 2. 探测 Steam 游戏目录 ----
if (-not $GameDir) {
    $candidates = New-Object System.Collections.Generic.List[string]
    try {
        $steam = (Get-ItemProperty "HKCU:\Software\Valve\Steam" -ErrorAction Stop).SteamPath
        if ($steam) { $candidates.Add("$steam\steamapps\common\Slay the Spire 2") }
        $vdf = Join-Path $steam "steamapps\libraryfolders.vdf"
        if (Test-Path $vdf) {
            (Get-Content $vdf) | Select-String '"path"\s+"([^"]+)"' | ForEach-Object {
                $p = $_.Matches.Groups[1].Value -replace '\\\\', '\'
                $candidates.Add("$p\steamapps\common\Slay the Spire 2")
            }
        }
    } catch {}
    @("C:\Program Files (x86)\Steam", "C:\SteamLibrary", "D:\SteamLibrary", "E:\SteamLibrary", "F:\SteamLibrary", "D:\Steam", "E:\Steam", "F:\Steam", "G:\SteamLibrary") | ForEach-Object {
        $candidates.Add("$_\steamapps\common\Slay the Spire 2")
    }
    foreach ($c in ($candidates | Select-Object -Unique)) {
        try {
            $probe = [System.IO.Path]::Combine($c, "data_sts2_windows_x86_64\sts2.dll")
            if (Test-Path -LiteralPath $probe) { $GameDir = $c; break }
        } catch {}
    }
}

$GameBinDir = if ($GameDir) { Join-Path $GameDir "data_sts2_windows_x86_64" } else { Join-Path $RepoRoot "data\runs\local-runtime\game-bin" }
$Sts2Dll = Join-Path $GameBinDir "sts2.dll"
if (-not (Test-Path $Sts2Dll)) {
    Write-Host "未找到 sts2.dll：$Sts2Dll（请用 -GameDir 指定游戏根目录）" -ForegroundColor Red
    exit 1
}
$sha = [System.Security.Cryptography.SHA256]::Create()
$fs = [System.IO.File]::OpenRead($Sts2Dll)
try { $actualSha = ([System.BitConverter]::ToString($sha.ComputeHash($fs)) -replace '-', '').ToLowerInvariant() } finally { $fs.Dispose(); $sha.Dispose() }
if ($actualSha -eq $ExpectedDllSha) {
    Step "2/4" "sts2.dll 校验通过（确认为 v0.115.0）：$GameBinDir"
} else {
    Step "2/4" "注意：sts2.dll 哈希与 v0.115.0 不同 ($actualSha)，仍继续尝试编译" "Yellow"
}

# ---- 3. 构建 Release DLL ----
Step "3/4" "构建 Sts2RlBridge.dll (Release)..." "Cyan"
& dotnet build $Csproj -c Release -p:Sts2GameDir="$GameBinDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$OutDir = Join-Path $RepoRoot "mod\Sts2RlBridge\bin\Release\net9.0"
foreach ($req in @("Sts2RlBridge.dll", "Sts2RlBridge.json", "vocab.txt")) {
    if (-not (Test-Path (Join-Path $OutDir $req))) {
        Write-Host "缺少构建产物：$req" -ForegroundColor Red
        exit 1
    }
}
Step "3/4" "构建成功：$OutDir"

# ---- 4. 安装到游戏 mods\Sts2RlBridge\ ----
if ($NoInstall -or -not $GameDir) {
    Step "4/4" "未指定或跳过安装（-NoInstall）。产物目录：$OutDir" "Yellow"
    exit 0
}
$ModInstallDir = Join-Path $GameDir "mods\Sts2RlBridge"
New-Item -ItemType Directory -Path $ModInstallDir -Force | Out-Null
Copy-Item (Join-Path $OutDir "Sts2RlBridge.dll") $ModInstallDir -Force
Copy-Item (Join-Path $OutDir "Sts2RlBridge.json") $ModInstallDir -Force
Copy-Item (Join-Path $OutDir "vocab.txt") $ModInstallDir -Force
if (Test-Path (Join-Path $OutDir "no_downside_relics.txt")) {
    Copy-Item (Join-Path $OutDir "no_downside_relics.txt") $ModInstallDir -Force
}
if (Test-Path (Join-Path $OutDir "aliases.txt")) {
    Copy-Item (Join-Path $OutDir "aliases.txt") $ModInstallDir -Force
}
Step "4/4" "已安装 Mod 到：$ModInstallDir"

Write-Host "`n=== 使用步骤 ===" -ForegroundColor Cyan
Write-Host "1. 在仓库根目录启动推理服务："
Write-Host "   & .\.venv\Scripts\python.exe -X utf8 -u -m scripts.serve_live_mod" -ForegroundColor Yellow
Write-Host "2. 启动 Steam 版《杀戮尖塔 2》(v0.115.0)，在设置/模组里确认启用 STS2-RL Live Bridge。"
Write-Host "3. 开一局铁甲战士，右上角即显示 Top-3 动作建议与概率："
Write-Host "   [F8] 开启/关闭自动代打  |  [F9] 单步执行  |  [F6] 切换速度  |  [F7] 隐藏/显示浮窗" -ForegroundColor Green
