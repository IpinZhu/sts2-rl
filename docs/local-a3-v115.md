# 本机 A3 蒸馏（Windows，v0.115.0）

本机任务用教师的动作概率训练一个新的 A3 学生。准备好运行时和两份输入权重后，全程可以离线运行。若只想下载服务器 G2 或其他对照模型，请看[权重下载与校验](entity-weights.md)。

## 启动前检查

在仓库根目录打开 PowerShell。输入目录为 `data/runs/ppo-picker-6h-20261129/local-entity-architecture-payload-v1/`。

| 文件 | 用途 |
|---|---|
| `ironclad_ema_v24782.pt` | 冻结教师，为教师和旧学生走出的公开局面提供软标签 |
| `student-00000016.pt` | 冻结旧学生，负责采集部分对局并作为 `initial` 评测对照 |

两份文件均需单独保留，`pull-entity-weights.ps1` 不下载它们。启动时会检查 SHA-256。缺少运行时时，按文末步骤重建。

~~~powershell
$payload = 'data\runs\ppo-picker-6h-20261129\local-entity-architecture-payload-v1'
Get-Command dotnet
Get-Item .\.venv\Scripts\python.exe, "$payload\ironclad_ema_v24782.pt", "$payload\student-00000016.pt"
Get-Item .\data\runs\local-runtime\game-bin\sts2.dll
Get-Item .\data\runs\local-runtime\upstream\game-v0.115.0\engine\Sts2Headless\bin\Release\net9.0\Sts2Headless.dll
~~~

### ROCm 自检

RX 7900 XT 在 PyTorch 中使用 `cuda` 设备名。以下命令每次都在新进程里分配显存、做矩阵乘法并核对梯度。它不读取旧短测结果，也不写训练目录。

~~~powershell
& .\.venv\Scripts\python.exe -X utf8 -u -c "import os, torch, rocm_sdk; print(torch.__file__, rocm_sdk.__file__, torch.version.hip, os.getenv('TEMP'), sep='\n'); from scripts.train_entity_local import check_gpu; check_gpu()"
if ($LASTEXITCODE) { throw 'GPU check failed' }
~~~

本机使用 Python 3.12、PyTorch `2.9.1+rocm7.2.1` 和 ROCm `7.2.1`。两条包路径都应位于本项目的 `.venv\rocm-7.2.1` 下，最后应看到 `GPU verified: AMD Radeon RX 7900 XT`。若只看到 `torch.cuda.is_available()` 返回真，仍需做实际分配测试。

在本机 Windows 受限会话中，默认临时路径含 `#!sandbox.` 时曾在首次显存分配触发 `0xC0000005`。项目的 `.venv\Lib\site-packages\sts2_local_rocm.pth` 加载本地包和 `_sts2_rocm_env.py`，后者仅在检测到这种路径时将当前进程的 `TMP`、`TEMP`、`TMPDIR` 指向 `.venv\rocm-tmp`。普通 PowerShell 保留原临时目录。A3 训练入口另行指定 `data/runs/local-runtime/tmp`。若再次出现访问冲突，检查相应目录的写权限和最新的 `.err` 文件。

手工安装的 GPU 包及上述设置不在 `uv.lock` 中。重建环境时保留这套配置和 `.venv\Scripts\offload-arch.exe`。若需要重新安装，见[原生 ROCm 包清单](legacy-readme.md#gpu-准备amd-7900-xtwindows-原生-rocm)，避免将其他项目的整个 `site-packages` 加入本项目。

## 启动与续跑

首次使用建议先做小规模验证。它独立采集、更新 4 次并评测 2 个种子，检查训练流程能否走完。结果只用于排障。已完成的任务再次执行 `Launch` 会显示已有结果。

~~~powershell
& .\scripts\start-entity-local.ps1 -Mode Launch -Smoke
& .\scripts\start-entity-local.ps1 -Mode Status -Smoke
~~~

确认小规模验证的 `status` 为 `complete`、`audit` 为 `passed`，两组评测的 `unknown` 均为 0 后，再查看或启动正式任务。默认使用 GPU 和 4 个游戏环境。6 小时是每次启动的软预算，可能在当前批次结束后才暂停。

~~~powershell
& .\scripts\start-entity-local.ps1 -Mode Status
& .\scripts\start-entity-local.ps1 -Mode Launch -MaxHours 6
~~~

持续查看 GPU 正式任务时，在另一个 PowerShell 窗口运行以下命令。按 Ctrl+C 只会结束这个窗口的监控。

~~~powershell
while ($true) {
    Clear-Host
    Get-Date
    & .\scripts\start-entity-local.ps1 -Mode Status
    Start-Sleep -Seconds 10
}
~~~

Windows 下请用 `Status` 轮询。它读取进度时允许训练进程替换文件。其他程序直接打开 `progress.json` 可能暂时阻止替换，引发 `WinError 5`。写入端遇到 Windows 错误 5、32 或 33 会保留原文件，最多重试 7 次，共等待约 1.27 秒。若仍失败，检查是否有程序长时间占用文件，以及目录是否可写。

查询与启动要使用相同的 `-Smoke` 和 `-Device` 参数。要继续 CPU 任务，使用以下命令。GPU 任务不会继承 CPU 采集进度。

~~~powershell
& .\scripts\start-entity-local.ps1 -Mode Status -Device cpu
& .\scripts\start-entity-local.ps1 -Mode Launch -Device cpu -MaxHours 6
~~~

要在前台运行，可用以下命令，按 Ctrl+C 后用同一命令继续。训练每 128 次更新保存一次，手动中断可能需要重做最近一批。

~~~powershell
& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.train_entity_local --max-hours 6
~~~

## 读懂进度

先看 `Status` 首行，再看 `progress.json`。`completed / planned` 只表示当前阶段进度。例如 `train-teacher 88/128` 表示教师轨迹已采集 88 局，A3 参数更新还未开始。

| 阶段 | 正式任务的完成条件 |
|---|---|
| `gpu-check`、`audit` | GPU 自检通过，4 个种子共 8 个地图和战斗锚点通过抽样检查 |
| `train-teacher`、`validate-teacher` | 教师走完 128 局采集和 32 局验证 |
| `train-student`、`validate-student` | 旧学生走完另外 128 局采集和 32 局验证 |
| `fit-A3` | 完成 4,096 次参数更新，写出最终权重 |
| `eval-initial`、`eval-A3` | 两个策略各完成 256 个配对种子的评测，异常终局单列 |

- `running` 或 `training lock held` 表示有启动进程或训练锁，等待下一批完成即可。
- `inactive` 且有 `summary.json`、`status=complete` 表示已结束。`inactive` 单独出现只说明未检测到活动任务。
- `inactive` 且进度仍为 `running` 时，显示的是最后一次写盘记录。检查最新的 `.log` 和 `.err` 文件，确认任务停止后用原来的 `Launch` 命令续跑。`paused` 同样可以续跑。
- `failed` 时先查错误日志。若提示运行时或配置变化，核对 `manifest.json` 中的源码、引擎、词表、权重哈希以及设备设置。保留原目录和清单，切勿删除清单来混用不同配置。

若在评测中断，修复问题后沿用原命令续跑。程序先重新读取采集分片、校验数据和检查点，所以进度会短暂回到采集阶段。已有完整的 `A3-fit.json`、`A3.pt` 和 `A3-latest.pt` 且校验通过时，会跳过训练更新，按种子复用已保存的评测批次。本次写入重试修复兼容已知旧版本，迁移时会把旧清单保存到 `manifest.local-v2.json` 或 `manifest.cpu-v1.json`。

## 实验与结果

- 使用本机已冻结的教师和旧学生分别走 128 局，由教师提供软标签。另取各 32 局做验证。策略决策全部采样，多选战斗决策每 3 次采一次。教师须先通过 4 个种子的地图和战斗抽样审计。
- A3 从随机初始化开始，每次更新从两类轨迹各抽 32 条，共 4,096 次更新。旧学生只用于采集及对照。新词表仅在末尾追加一个 ID，旧学生该行嵌入归零。
- 在 256 个独立游戏种子上分别评测旧学生和 A3，贪心决策，评测时无教师。主指标为整局通关率，未知结果单列。与服务器 v0.114.0 的 G2 分开报告。
- GPU 正式输出位于 `data/runs/local-a3-v115-train-gpu`，小规模验证位于 `data/runs/local-a3-v115-smoke-gpu`。CPU 目录去掉末尾的 `-gpu`。两种设备使用相同种子计划，独立采集和评测。
- `A3-latest.pt` 含优化器和训练进度，用于续跑。`A3.pt` 为最终策略权重。`summary.json` 在评测完成后写入。

以下命令读取 GPU 正式结果并核对最终权重。`gained` 表示只有 A3 通关的配对数，`lost` 表示只有旧学生通关的配对数。`delta_pp` 是完整配对上的通关率差，单位为百分点。检查 `unknown_pairs` 后再解读差值。

~~~powershell
$run = 'data\runs\local-a3-v115-train-gpu'
$result = Get-Content "$run\summary.json" -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
if ((Get-FileHash "$run\A3.pt" -Algorithm SHA256).Hash -ne $result.training.checkpoint_sha256) {
    throw 'A3 checkpoint mismatch'
}
$result.evaluation | ConvertTo-Json -Depth 5
$result.comparisons.A3_minus_initial.wins
~~~

## 仅在重建本机环境时使用

保留 .venv 的 PyTorch 和项目依赖，以及 data/runs/ppo-picker-6h-20261129/local-entity-architecture-payload-v1 中的 ironclad_ema_v24782.pt、student-00000016.pt。代码会校验两份权重的 SHA-256。以下步骤需要 .NET 9 SDK、Git、对应版本的本机游戏。运行时包含游戏文件，留在已忽略的 data/runs 下。不要在任务运行时替换运行时目录。

~~~powershell
$ErrorActionPreference = 'Stop'
$rt = Join-Path (Get-Location).Path 'data\runs\local-runtime'
$game = 'D:\Games\Steam\steamapps\common\Slay the Spire 2'
if (Test-Path $rt) { throw 'Runtime already exists' }
if ((Get-Content "$game\release_info.json" -Raw | ConvertFrom-Json).version -ne 'v0.115.0') { throw 'Wrong game version' }
$src = "$rt\upstream\game-v0.115.0"
git init "$rt\upstream"
git -C "$rt\upstream" fetch --depth=1 https://github.com/hmty-CHEN/AlphaDefect-Public.git e7b9e721301563f6058285f637e0052b7708c17e
if ($LASTEXITCODE) { throw 'Fetch failed' }
git -C "$rt\upstream" -c core.autocrlf=false checkout FETCH_HEAD -- game-v0.115.0/engine game-v0.115.0/python game-v0.115.0/tools game-v0.114.0/engine/catalog/vocab.txt
if ($LASTEXITCODE) { throw 'Checkout failed' }
git -C "$rt\upstream" -c core.autocrlf=false apply --ignore-space-change (Resolve-Path patches\alphadefect-v0.115.0-local.patch).Path
if ($LASTEXITCODE) { throw 'Patch failed' }
Copy-Item -LiteralPath "$game\data_sts2_windows_x86_64" -Destination "$rt\game-bin" -Recurse
& .\.venv\Scripts\python.exe -I "$src\tools\extract_pck.py" "$game\SlayTheSpire2.pck" "$rt\game-bin\res" localization/eng/ localization/zhs/ localization/completion.json
if ($LASTEXITCODE) { throw 'Extraction failed' }
$env:DOTNET_CLI_HOME = "$rt\dotnet-home"
$env:STS2_GAME_DIR = "$rt\game-bin"
$env:ALPHADEFECT_USER_DIR = "$rt\selfcheck-user"
dotnet build "$src\engine\Sts2Headless" -c Release "-p:Sts2GameDir=$rt\game-bin" -p:Sts2GameVersion=v0.115.0 -p:RestoreIgnoreFailedSources=true -p:NuGetAudit=false
if ($LASTEXITCODE) { throw 'Build failed' }
dotnet "$src\engine\Sts2Headless\bin\Release\net9.0\Sts2Headless.dll" selfcheck 1
~~~

本机补丁包含 Windows 适配、标准新局重置战斗胜场和格式 28 的 Trial 装饰编号归零。若更换版本或重建后哈希变化，保留之前的结果并使用独立目录重新验证。
