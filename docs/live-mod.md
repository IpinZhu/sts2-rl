# Steam 实机连接 Mod（`Sts2RlBridge`）

[项目首页](../README.md) · [本机实验索引](local-experiments.md) · [统一单模型 `Unified-128x4`](local-unified-128x4.md)

`Sts2RlBridge` 是面向 **Steam 正式版《杀戮尖塔 2》v0.115.0** 的实机桥接 Mod，将冻结的自研 NoSL 策略网络（默认 `Unified-128x4.pt`）直接接入真实游戏界面，支持游戏内右上角实时展示中文 Top-3 建议与概率条，并可一键切换单步执行或自动代打。

## 结构与信息边界

- **严格公开观测与无头语义对齐（NoSL / Format-28）**：Mod 项目 [Sts2RlBridge.csproj](../mod/Sts2RlBridge/Sts2RlBridge.csproj) 直接原样编译无头引擎的 Format-28 编码器（`Observation.cs`、`Obs/**/*.cs`、`Vocab.cs`、`Decision.cs`，零改动上游源码），启用 `Observation.DrawTop`、`Observation.RawPreview`、`CardSelectCmd` 元数据及升级预览 `b = Observation.UpgradedCopy(card)` 等只读钩子，并随包附带 `no_downside_relics.txt`，与无头引擎 `RewardsFlow.cs` 保持一致（自动拾取金币、独立无负面遗物与宝箱单件无负面遗物，标记 `AutoImmediate`），确保实机交互与训练口径一致且不读取任何隐藏随机种子或牌序。
- **纯 C# 驱动与原生 HUD**：由于独立类库不经过 `Godot.NET.Sdk` 源生成器，自定义 `Node` 子类不会收到 Godot 生命周期回调；因此 [ModEntry.cs](../mod/Sts2RlBridge/ModEntry.cs) 通过 Harmony 后置钩子挂接 `NRun._Ready`/`_Process` 与 `NGame._Input`，并在 [LiveHud.cs](../mod/Sts2RlBridge/LiveHud.cs) 中组合原生 `GodotSharp` 控件渲染半透明鼠标穿透浮窗，标题栏动态显示当前服务端加载的权重名。
- **本地 TCP 推理服务**：[LiveClient.cs](../mod/Sts2RlBridge/LiveClient.cs) 在后台线程通过 `127.0.0.1:18528` 将长度前缀二进制 Format-28 帧发给 [serve_live_mod.py](../scripts/serve_live_mod.py)，默认在 CPU 上单步推理约 `2–7 ms`（不争抢游戏 GPU），并默认开启公开历史防循环护栏 `CombatStallGuard`。

## 安装与使用

1. **构建并安装 Mod 到 Steam 游戏目录**（自动校验 `sts2.dll` v0.115.0 哈希并复制 DLL、清单与 `no_downside_relics.txt` 到 `<GameDir>\mods\Sts2RlBridge\`）：

~~~powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_live_mod.ps1
~~~

2. **启动本地推理服务**（默认加载冻结 `Unified-128x4.pt`，推荐用 `--model` 加载最新跨进阶强模型 `Unified-A0A10-R2-128x4.pt`）：

~~~powershell
# 默认冻结 A0 基线（Unified-128x4）
& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.serve_live_mod

# 推荐：加载 A0/A10 双强模型 Unified-A0A10-R2-128x4（A0 95.8% / A10 56.3%）
& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.serve_live_mod --model data\runs\local-a10-unified-r2-v1\training\Unified-A0A10-R2-128x4.pt
~~~

3. **启动 Steam 游戏 v0.115.0**，在模组列表中确认启用 `STS2-RL Live Bridge`，开一局铁甲战士即可在右上角看到浮窗建议。

## 游戏内热键

| 热键 | 功能 |
|---|---|
| `F8` | 开启 / 关闭自动代打（进局默认关闭，即「仅建议」模式） |
| `F9` | 单步执行当前 Top-1 推荐动作 |
| `F6` | 切换自动代打节奏（`0.35s` 默认 / `0.15s` 快速 / `0.80s` 慢速观战） |
| `F7` | 显示 / 隐藏右上角浮窗 |

## 关键文件

- Mod 源码：[Sts2RlBridge.csproj](../mod/Sts2RlBridge/Sts2RlBridge.csproj)、[Sts2RlBridge.json](../mod/Sts2RlBridge/Sts2RlBridge.json)、[ModEntry.cs](../mod/Sts2RlBridge/ModEntry.cs)、[LiveDecisionBuilder.cs](../mod/Sts2RlBridge/LiveDecisionBuilder.cs)、[HeadlessStubs.cs](../mod/Sts2RlBridge/HeadlessStubs.cs)、[LiveClient.cs](../mod/Sts2RlBridge/LiveClient.cs)、[LiveHud.cs](../mod/Sts2RlBridge/LiveHud.cs)
- 服务端与安装脚本：[serve_live_mod.py](../scripts/serve_live_mod.py)、[install_live_mod.ps1](../scripts/install_live_mod.ps1)、[test_live_mod_server.py](../tests/test_live_mod_server.py)
