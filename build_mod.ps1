<#
.SYNOPSIS
    一键构建并安装适配 StS2 v0.107.1 的 STS2MCP mod（来自 PR #116 修复分支）。
    官方 release/main 只适配 v0.103.2，进战斗会 500。本脚本从 TanO2003 的修复 fork 构建。
.PARAMETER GameDir
    游戏安装目录（含 data_sts2_windows_x86_64\ 的那一层）。不传则自动探测。
.PARAMETER NoInstall
    只构建不安装（不拷到 mods/）。
.EXAMPLE
    .\build_mod.ps1
    .\build_mod.ps1 -GameDir "D:\SteamLibrary\steamapps\common\Slay the Spire 2"
#>
param(
    [string]$GameDir,
    [switch]$NoInstall
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # 加速 Invoke-WebRequest

function Step($n,$msg,$color="Green"){ Write-Host "[$n] $msg" -ForegroundColor $color }

# ---- 1. 检查 .NET 9 SDK ----
if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
    Write-Host "未检测到 dotnet。请先安装 .NET 9 SDK：" -ForegroundColor Red
    Write-Host "  https://dotnet.microsoft.com/download/dotnet/9.0" -ForegroundColor Yellow
    Write-Host "装完重开 PowerShell 再跑本脚本。"
    exit 1
}
$sdks = dotnet --list-sdks
if (-not ($sdks -match "^9\.")) {
    Write-Host "检测到 .NET SDK 但没有 9.x：" -ForegroundColor Red
    Write-Host $sdks
    Write-Host "请安装 .NET 9 SDK：https://dotnet.microsoft.com/download/dotnet/9.0" -ForegroundColor Yellow
    exit 1
}
Step "1/5" ".NET 9 SDK OK"

# ---- 2. 探测游戏目录 ----
if (-not $GameDir) {
    $candidates = New-Object System.Collections.Generic.List[string]
    try {
        $steam = (Get-ItemProperty "HKCU:\Software\Valve\Steam" -ErrorAction Stop).SteamPath
        if ($steam) { $candidates.Add("$steam\steamapps\common\Slay the Spire 2") }
        $vdf = Join-Path $steam "steamapps\libraryfolders.vdf"
        if (Test-Path $vdf) {
            (Get-Content $vdf) | Select-String '"path"\s+"([^"]+)"' | ForEach-Object {
                $candidates.Add("$($_.Matches.Groups[1].Value)\steamapps\common\Slay the Spire 2")
            }
        }
    } catch {}
    @("C:\Program Files (x86)\Steam","C:\SteamLibrary","D:\SteamLibrary","E:\SteamLibrary","F:\SteamLibrary","D:\Steam","E:\Steam","F:\Steam","G:\SteamLibrary") | ForEach-Object {
        $candidates.Add("$_\steamapps\common\Slay the Spire 2")
    }
    foreach ($c in ($candidates | Select-Object -Unique)) {
        if (Test-Path (Join-Path $c "data_sts2_windows_x86_64\sts2.dll")) { $GameDir = $c; break }
    }
}
if (-not $GameDir -or -not (Test-Path (Join-Path $GameDir "data_sts2_windows_x86_64\sts2.dll"))) {
    Write-Host "未找到游戏目录（需含 data_sts2_windows_x86_64\sts2.dll）。" -ForegroundColor Red
    Write-Host "请用 -GameDir 指定：" -ForegroundColor Yellow
    Write-Host "  .\build_mod.ps1 -GameDir 'D:\SteamLibrary\steamapps\common\Slay the Spire 2'" -ForegroundColor Yellow
    exit 1
}
Step "2/5" "游戏目录: $GameDir"

# ---- 3. 下载 PR #116 修复分支源码 ----
$work = Join-Path $env:TEMP "sts2mcp_build"
if (Test-Path $work) { Remove-Item $work -Recurse -Force }
New-Item -ItemType Directory -Path $work -Force | Out-Null
$zip = Join-Path $work "sts2mcp.zip"
Step "3/5" "下载 PR #116 修复版源码..." "Cyan"
try {
    Invoke-WebRequest "https://github.com/TanO2003/STS2MCP/archive/refs/heads/main.zip" -OutFile $zip -UseBasicParsing
} catch {
    Write-Host "下载失败（网络？）：$_" -ForegroundColor Red
    Write-Host "可手动下载 https://github.com/TanO2003/STS2MCP/archive/refs/heads/main.zip 解压后跑 dotnet build" -ForegroundColor Yellow
    exit 1
}
Expand-Archive $zip -DestinationPath $work -Force
$src = Join-Path $work "STS2MCP-main"
if (-not (Test-Path (Join-Path $src "STS2_MCP.csproj"))) {
    Write-Host "解压后找不到 csproj，检查 $src" -ForegroundColor Red; exit 1
}
Step "3/5" "源码就绪: $src"

# ---- 4. 构建 ----
$out = Join-Path $src "out\STS2_MCP"
Step "4/5" "构建（Release）..." "Cyan"
& dotnet build (Join-Path $src "STS2_MCP.csproj") -c Release -o $out -p:STS2GameDir="$GameDir"
if ($LASTEXITCODE -ne 0) { Write-Host "构建失败" -ForegroundColor Red; exit $LASTEXITCODE }
$dll = Join-Path $out "STS2_MCP.dll"
if (-not (Test-Path $dll)) { Write-Host "构建后找不到 $dll" -ForegroundColor Red; exit 1 }
Step "4/5" "构建成功: $dll"

# ---- 5. 安装到 mods/ ----
if ($NoInstall) { Step "5/5" "跳过安装（-NoInstall）" "Yellow"; exit 0 }
$mods = Join-Path $GameDir "mods"
New-Item -ItemType Directory -Path $mods -Force | Out-Null
$oldDll = Join-Path $mods "STS2_MCP.dll"
if (Test-Path $oldDll) {
    Copy-Item $oldDll "$oldDll.bak" -Force
    Write-Host "  旧 mod 已备份为 STS2_MCP.dll.bak" -ForegroundColor Yellow
}
Copy-Item $dll $mods -Force
Copy-Item (Join-Path $src "mod_manifest.json") (Join-Path $mods "STS2_MCP.json") -Force
Step "5/5" "已安装到 $mods"

Write-Host "`n=== 完成 ===" -ForegroundColor Cyan
Write-Host "1. 重启游戏，设置里启用 mod（首次弹许可）" 
Write-Host "2. 浏览器/curl 确认 http://localhost:15526/ 返回 status:ok"
Write-Host "3. 进战斗后跑 uv run sts2-state 应能正常返回（不再 500）"
Write-Host "4. 然后跑: uv run sts2-play --character ironclad --max-tokens 4096 --debug-settle"
