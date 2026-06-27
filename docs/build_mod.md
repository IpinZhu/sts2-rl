# 构建适配 StS2 v0.107.1 的 STS2MCP mod

## 背景

官方 STS2MCP（v0.4.0 release / main 分支）只适配 StS2 **v0.103.2**。游戏更新到
v0.107.1 后改了 4 个 mod 依赖的内部 API，导致进战斗/商店时 `GET /api/v1/singleplayer`
抛 `MissingMethodException` 返回 500（见 [issue #114](https://github.com/Gennadiyev/STS2MCP/issues/114)）。

PR [#116](https://github.com/Gennadiyev/STS2MCP/pull/116)（TanO2003 的 fork）已修复
v0.107.1 适配，但尚未合并到上游。本指南从该 fork 构建 mod。

## 前置

- **.NET 9 SDK**：https://dotnet.microsoft.com/download/dotnet/9.0
  装完重开 PowerShell，`dotnet --list-sdks` 能看到 `9.x`。
- 游戏已装（v0.107.1），不需要装旧版 release 的 mod。

## 一键构建安装

在项目根目录（`E:\Agent\slaythespire`）的 PowerShell 里：

```powershell
.\build_mod.ps1
```

脚本会自动：检测 .NET 9 SDK → 探测游戏目录（从 Steam 注册表 + 常见路径）→
下载 PR #116 fork 源码 → 构建 Release DLL → 备份旧 mod → 装到 `<游戏>/mods/`。

若自动探测不到游戏目录，手动指定：

```powershell
.\build_mod.ps1 -GameDir "D:\SteamLibrary\steamapps\common\Slay the Spire 2"
```

只构建不安装（先验证能编出来）：

```powershell
.\build_mod.ps1 -NoInstall
```

## 构建后

1. 重启游戏，设置里启用 mod（首次弹许可）。
2. 确认 `http://localhost:15526/` 返回 `{"status":"ok"}`。
3. 进战斗后跑 `uv run sts2-state` 应正常返回 JSON（不再 500）。
4. 然后跑 `uv run sts2-play --character ironclad --max-tokens 4096 --debug-settle`。

## 常见问题

- **`dotnet build` 报找不到 sts2.dll**：`-GameDir` 指错了，要指向含
  `data_sts2_windows_x86_64\` 的游戏根目录。
- **下载源码失败**：网络问题，可手动下
  https://github.com/TanO2003/STS2MCP/archive/refs/heads/main.zip 解压后跑
  `dotnet build STS2_MCP.csproj -c Release -o out -p:STS2GameDir="游戏路径"`。
- **构建成功但游戏里仍 500**：确认游戏版本确实是 v0.107.1（菜单看版本号）；
  若是其它版本可能需要别的修复，把 `uv run sts2-state` 的 500 错误贴出来。
