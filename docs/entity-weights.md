# 权重清单与服务器下载

**要在本机保留服务器基线，下载 G2 即可。** 如果还需要复查 AR18 和 AR20 的模型差异，下载全部五份。仅运行 [v0.115.0 本机 A3 蒸馏](local-a3-v115.md)时可以跳过这一步。

## 本机 v0.115.0 的冻结基线与历史专项权重

当前冻结基线为单一等参实体注意力网络 **`Unified-128x4`**（`width=128, layers=4`，1,526,657 参数，见[统一单模型报告](local-unified-128x4.md)）。原四权重三幕 Boss 组合（G2 + 三份 387K Boss 学生，合计 1,550,084 参数）与精英候选保留作对照。下表相对 `data/runs/`，本机权重由各自训练脚本生成，服务器下载脚本不包含它们。使用历史组合还需要相应运行清单和前序报告，见[本机实验索引](local-experiments.md)。

| 用途 | 规格 | 文件 | SHA-256 |
|---|---|---|---|
| **严格 NoSL 公开价值网络 `PublicValue-128x4`（零教师）** | `128×4`（1.48M） | `local-value-mpc-v1/training-v2/PublicValue-128x4.pt` | `bf36b1954c88a2dc8aa63e175c55a156a17839d4e529c7604b635cb62db63899` |
| **跨进阶 R2 强候选 `Unified-A0A10-R2-128x4`** | `128×4`（1.53M） | `local-a10-unified-r2-v1/training/Unified-A0A10-R2-128x4.pt` | `f171c944c842d2c50e359e642b3abea53370ccef377d7d5c5857335773edac1b` |
| **跨进阶 R1 候选 `Unified-A0A10-128x4`** | `128×4`（1.53M） | `local-a10-unified-v1/training/Unified-A0A10-128x4.pt` | `f0e63e16222df30e5d84067a3781812ae057dad674de328004074901186b0c6d` |
| **整局统一基线（冻结）** | `128×4`（1.53M） | `local-unified-v115-v1/training-128x4/Unified-128x4.pt` | `8237a1649dbc85c62625db7bfa0d93bddfc09c281a10fe9583ecb12d5c347155` |
| 第一幕 Boss（前序对照） | `64×2`（387K） | `local-g2-v115-act1-boss-distill-v1/training/Act1Boss.pt` | `dd825d4bc8194913d20946c26236edab3d3706cc9a72765372f82e714c1fe280` |
| 第二幕 Boss（前序对照） | `64×2`（387K） | `local-g2-v115-act2-boss-distill-v1/training/Act2Boss.pt` | `14b8c4494fe795464a60c26dae493a484b55040892e819136e22df1e11b74d60` |
| 第三幕 Boss（前序对照） | `64×2`（387K） | `local-g2-v115-boss-distill-v1/training/Boss.pt` | `93f014bc76032788e01cfc4cdab7a82c563278b52120bcfd61dc0a2c1a37e478` |
| 前两幕精英战候选 | `64×2`（387K） | `local-g2-v115-elite-distill-v1/training/Elite.pt` | `937fbe74287a9676631a74a909fa30e79c60b76f651974fee7aa07c1bce32eb2` |

## 1. 选取服务器权重

以下路径均相对仓库内的 `data/runs/ppo-picker-6h-20261129/`。脚本保留服务器上的实验目录层级。

| 权重 | 用途 | 相对路径 |
|---|---|---|
| G2 | AR13 梯度投影联合训练，AR18 冻结基线 | `entity-project-ar13-v1/run/G2.pt` |
| F3 | AR15 固定教师损失系数对照 | `entity-fixed-ar15-v1/run/F3.pt` |
| N3 | AR15 按梯度范数调整教师权重 | `entity-balance-ar15-v1/run/N3.pt` |
| Old | AR20 从 G2 出发，补充旧第二幕样本 | `entity-act2-distill-ar20-v1/run/Old.pt` |
| Fresh | AR20 从 G2 出发，补充 G2 走出的新第二幕样本 | `entity-act2-distill-ar20-v1/run/Fresh.pt` |

五份文件均为 `alphadefect-public-entity-v1` 策略导出，使用两层、宽度 64 的实体注意力网络，各有 387,521 个参数。下载范围不含优化器状态、训练语料、评测档案、教师模型或游戏文件。要从原优化步骤断点续训，还需找回相应实验的训练检查点和数据。

## 2. 在 Windows 上下载

在仓库根目录打开 PowerShell。先用 `Get-Command scp.exe` 确认 Windows OpenSSH 客户端可用。首次连接需通过可信渠道核对服务器主机指纹，并让 OpenSSH 保存该主机与端口的记录。脚本启用了严格主机密钥检查。

权重下载和 AR16、AR20–22 启动脚本接受 `-Server` 和 `-RemoteUser`。也可以把主机名和用户名保存在本机的 `data/runs/entity-ssh.json`。命令行参数优先，离线预览和离线打包无需连接信息。示例中的域名和账号请换成自己的配置。

~~~json
{"Server":"server.example","RemoteUser":"user","Port":22,"IdentityFile":"~/.ssh/id_ed25519"}
~~~

```powershell
# 仅检查本地文件并预览缺失项，不连接服务器
& .\scripts\pull-entity-weights.ps1 -IncludeControls -WhatIf

# 以下两条按需选一条
& .\scripts\pull-entity-weights.ps1 -Password
& .\scripts\pull-entity-weights.ps1 -Password -IncludeControls
```

默认端口为 `22`（可在 `-Port` 或 `data/runs/entity-ssh.json` 中覆盖）。每个缺失文件单独调用一次 `scp.exe`，密码模式下可能需要多次输入密码。配置文件只存主机名、用户名、端口与私钥路径，密码由 SSH 交互读取。

| 参数 | 行为 |
|---|---|
| `-Password` | 交互式认证。省略时使用密钥和批处理模式。 |
| `-IdentityFile` | 指定私钥文件，默认读取 `entity-ssh.json` 或 `$HOME\.ssh\id_ed25519`。仅在密钥模式下生效。 |
| `-Server`、`-RemoteUser`、`-Port` | 指定主机、用户名和下载端口。[下载脚本](../scripts/pull-entity-weights.ps1)按 `/home/<用户>/Desktop/sts2-rl/` 查找项目。 |
| `-IncludeControls` | 在 G2 之外增加其余四份权重。省略时只处理 G2。 |
| `-WhatIf` | 对已有文件执行哈希检查，列出拟下载的缺失项。预览完成不代表所有文件都在本机。 |

使用已配置的密钥时，直接运行以下命令。

```powershell
& .\scripts\pull-entity-weights.ps1 -IncludeControls
```

## 3. 确认结果与处理异常

脚本按每个实验预先记录的完整 SHA-256 校验文件。新文件先写入目标目录内的随机 `.part` 文件，核对成功后改为正式文件名。已验证文件可在离线时复查。

| 输出 | 含义与下一步 |
|---|---|
| `Verified` | 新文件已下载并通过校验。 |
| `Already verified` | 已有文件符合预期，跳过传输。五份文件都显示此消息时，整套权重已就绪。 |
| `What if` / `WhatIf` | 对应文件缺失。去掉 `-WhatIf` 后执行下载。 |
| `Existing file has a different SHA256` | 本机同名文件已保留。确认来源后将其另行备份，再重试。 |
| `Downloaded SHA256 mismatch` | 下载内容与冻结版本不符。核对服务器实验目录和权重来源，保留原校验值。 |
| `SCP failed (255)` | 查看前面的 SSH 错误，核对主机、端口、主机密钥和认证方式。恢复连接后重跑原命令，已经验证的文件将跳过。 |

脚本遇到首个错误就停止。再次执行会重新传输未完成的文件，已完成的文件无需重传。

## 4. 离线确认 G2 可加载

在已配置 PyTorch 的项目环境中执行。此检查在 CPU 上读取导出权重，依次核对文件哈希、词表标识、网络结构和参数形状，不启动游戏。

```powershell
@'
from pathlib import Path
from scripts.study_entity_followup import load_entity

base = Path("data/runs/ppo-picker-6h-20261129")
model, ck = load_entity(
    base / "entity-project-ar13-v1/run/G2.pt", "G2",
    "f11d26d6589a369ecf52f00d69521f3cc302df152afb0f18588322ad6ce1161a",
    "f416735edb29b776af3943d1b40250bff2919df3aab9c660086e55a25dfdd4ce",
)
print(ck["arm"], ck["architecture"], sum(p.numel() for p in model.parameters()))
'@ | & .\.venv\Scripts\python.exe -X utf8 -
if ($LASTEXITCODE -ne 0) { throw 'G2 verification failed' }
```

预期最后一行为 `G2 attention 387521`。

## 5. 版本边界

服务器五份权重对应 v0.114.0 的 2,559 项词表。本机 v0.115.0 在末尾新增 `POWER.MOCK_AFTER_CARD_DRAWN_POWER`，共有 2,560 项。上面的加载命令只验证旧模型与旧词表标识一致。它没有验证新引擎的输入语义或整局表现。

`start-entity-local.ps1` 仍从随机初始化训练 A3，旧学生只用于采集和对照。要使用已下载的 G2，请运行[本机 G2 配对评测和 PPO 热启动](local-g2-v115.md)。独立入口会核对 G2 和旧词表，确认所有旧 ID 保持原位，仅将新增 ID 对应的嵌入行清零。原始导出文件保持不变。
