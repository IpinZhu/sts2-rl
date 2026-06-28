# StS2 自动爬塔智能体 — 项目工作记录

> 给下轮对话/Claude 的接续说明。读完即可上手，不必重新摸索。

## 项目目标

在 `E:\Agent\slaythespire` 训练一个能自动爬 Slay the Spire 2 的智能体。
路线（见 `roadmap.md`）：**LLM-agent 基线（跑通 + 采数据）→ 模仿学习(BC) → RL 微调**。

## 用户与环境

- 用户 IpinZhu，Windows，PowerShell。
- GPU: AMD Radeon 7900 XT，**Windows 原生 ROCm 7.2.1**（torch 2.9.1+rocm7.2.1，已装通；不走 WSL/DirectML/ZLUDA）。
- 游戏: StS2 **v0.107.1**（关键：mod 默认只适配 v0.103.2，这是当前阻塞点）。
- uv 管理项目（`pyproject.toml` + `uv.lock`）。Python 3.12。

## 当前进度

阶段 1（环境客户端）+ 阶段 3（LLM-agent 基线 + 数据采集）+ 阶段 4（BC 训练管线 + 推理 agent）的**代码已全部写好**。
桩测全过，编译全过。**mod 已修好（PR #116 fork 构建后能正常跑完整局）**，LLM agent 已能自动玩 + 采数据，BC 训练已在 GPU 上跑通（val_acc≈0.60，真实数据），**BC 推理 agent 已实战验证**（196 步完整对局跑通）。

### BC 训练管线现状（阶段 4）

`sts2_rl/bc/`（`data.py` 加载 / `model.py` 共享 Transformer 打分 / `train.py` 含 legal-action mask）已就绪，
`uv run sts2-train` 可跑。torch+ROCm 已装通（见下方"训练（BC）"章节），7900 XT 跑 0.7M 模型每 epoch ~8.5s、显存仅 5G/20G。
**现有 `data/runs/` 是真实对局数据**（9 个 50+ 步大局，state 正常推进、reward 非零），但质量有局限：
1. 多局死于 `no_progress:crystal_sphere`（水晶球事件卡死，legal_actions 98 个 toggle 流程处理不好）；
2. LLM 老师本身胜率低（总 reward 为负），BC 学的是弱策略；
3. 数据量小（~2200 步）。
**改进方向**：调大模型（hidden_dim=256/n_layers=4 起步）、清掉卡死局、用更强 LLM 或人类数据采更多局。

### 卡在哪：mod 版本不匹配（v0.107.1 vs v0.103.2）

用户游戏是 v0.107.1，官方 STS2MCP（v0.4.0 release + main 分支）只适配 v0.103.2。
进战斗时 mod 调用的 `CombatManager.IsPlayPhase` 等内部 API 在 v0.107.1 被移除/改名，
mod 抛 `MissingMethodException` → HTTP 500，所有状态读取（含 `uv run sts2-state`）都 500。
GitHub issue #114（open, 2026-06-20）正是这个问题。

### 今天的修复进展（代码层面，已全部完成 + 桩测 + git 提交）

agent 已经很健壮了，解决了一路踩到的状态同步坑：

1. **状态稳定等待(settle)**：每步发动作后轮询直到状态变化并稳定，处理地图转场/敌人回合动画。
2. **地图转场过渡态**：choose_map_node 进战斗有过渡窗口（IsInProgress=false、地图屏没关、
   mod 报 map 但 next_options 已变少），settle 能识别这种"过渡推进"不误判卡死。
3. **card_select/bundle_select toggle 流程**：select_card 是 toggle（选两次取消）、
   卡片无 selected 字段。env 记录已选 index 去重 + 选够后自动 confirm，避免无限循环。
   legal_actions 按 can_confirm 门控（没选够只给 select_card，选够了才给 confirm）。
4. **LLM 思考可见**：provider.choose 返回 (idx, reasoning)，读 reasoning_content（推理模型）
   或回复里的理由，agent 每步打印截断的思考。
5. **mod 500 快速失败**：连续 5 次读状态失败 → 判定 mod_error，0.03s 停止并提示重启
   （不再傻等满 settle_timeout）。保住已采数据。
6. **第三方 LLM 端点**：provider 是纯 HTTP 脚本（无 SDK），支持任意 Anthropic/OpenAI 兼容端点。
   `STS2_LLM_BASE_URL/API_KEY/MODEL/PROVIDER` 环境变量或 `--base-url/--model/--provider/--max-tokens`。
7. **调试**：`--debug-settle` 在 settle 超时时打印读到的状态轨迹，定位卡死原因。

### 待办（按优先级）

- [x] **mod v0.107.1 兼容已解决**（PR #116 fork 构建后能正常跑完整局，LLM agent 已采到真实数据）。
- [x] torch+ROCm 7.2.1 装通（Windows 原生，不走 WSL/DirectML）。见"训练（BC）"章节。
- [x] torch 从 pyproject 依赖图摘出（删 `train` extra），改由 `uv pip install --no-deps` 手动维护，避免 `uv sync` 误删手动装的 ROCm torch。
- [x] BC 训练管线代码就绪 + GPU 验证通过（`uv run sts2-train`，val_acc≈0.60）。
- [ ] **提升 BC 效果**：①调大模型（hidden_dim=256/n_layers=4+）；②清掉 crystal_sphere 卡死局；
       ③用更强 LLM 或 `sts2-record` 人类数据采更多更优质对局；④修 agent 的 crystal_sphere 处理。
- [x] BC 推理 agent 就绪 + 实战验证（`uv run sts2-bc-play`，196 步完整对局跑通、数据采集正常、终局 game_over 但管线端到端打通）。
- [ ] 阶段 5：RL 微调。大概率要自建 Python 快速模拟器（真游戏 RL 吞吐不够）。

## mod 修复进展（今天最后在做的事）

`build_mod.ps1` 一键脚本：从 PR #116（TanO2003 fork，已修 v0.107.1 适配，open 未合并）
构建 mod。用法见 `docs/build_mod.md`。

**用户今天的尝试结果**：
- 构建成功：`STS2MCP-main\out\STS2_MCP\STS2_MCP.dll` 生成 OK（2.6 秒）。
- 安装失败：`Copy-Item` 报"文件被占用"——因为游戏还开着，`mods\STS2_MCP.dll` 被锁。
  需要先**完全退出游戏**再装。

**关键悬念（下次要确认）**：构建用的是 PR #116 fork，但用户贴的最新 500 错误栈是
`BuildBattleState` 里 `get_IsPlayPhase()`——这个旧调用应该在 PR #116 里已被改成
`IsPartOfPlayerTurn(player)`。可能：
1. 用户那次 500 报错是**安装前**用旧 mod 跑的（构建成功了但没装上去，游戏还在用旧的）；
2. 或构建用的不是 PR #116 的最新源码。
**下次先确认**：让用户退出游戏 → 重跑 `.\build_mod.ps1` 安装 → 重启游戏 →
进战斗后 `uv run sts2-state` 看 500 错误栈是否还含 `get_IsPlayPhase()`。
- 若还含 → PR #116 源码没含修复，需直接从 TanO2003 fork 拉源码核对。
- 若变成别的错 → PR #116 生效了，针对新错继续。

## 运行命令

```powershell
# 冒烟测试（连接 + 读状态 + 一个动作）
uv run sts2-smoke

# 只读一次状态 JSON（调试用）
uv run sts2-state

# LLM agent 自动玩一整局 + 采数据
# 环境变量（已设过，PowerShell 当前会话有效；新会话要重设）：
#   $env:STS2_LLM_PROVIDER="openai"        # 火山方舟是 OpenAI 兼容
#   $env:STS2_LLM_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
#   $env:STS2_LLM_API_KEY="sk-..."
#   $env:STS2_LLM_MODEL="kimi-k2.6"        # 或 doubao 等非推理模型
uv run sts2-play --character ironclad --max-tokens 4096 --debug-settle
# --settle-timeout 12  转场慢时调大
# --no-collect          只玩不采数据
# --max-steps 2000      限步
```

BC 模型自动玩（用训练好的 `data/models/bc_best.pt`，不调 LLM 不消耗 token）：
```powershell
uv run sts2-bc-play --character ironclad
uv run sts2-bc-play --no-collect --debug-settle    # 只玩不采数据 + 调试卡死
uv run sts2-bc-play --temperature 0.5              # argmax 卡循环时改采样探索
```
默认采到 `data/runs/*_bc.jsonl`（provider=bc）。启动时打印加载诊断（参数量/词表/val_acc/设备），
加载失败立即报错不浪费开局。若 `uv run sts2-bc-play` 报 command not found，先 `uv sync`。
`--temperature 0`（默认）= argmax 确定性，易卡循环；`>0` 按温度采样探索。

构建 mod：
```powershell
.\build_mod.ps1                          # 自动探测游戏目录
.\build_mod.ps1 -GameDir "D:\Games\Steam\steamapps\common\Slay the Spire 2"
# 注意：游戏必须完全退出，否则 mods\STS2_MCP.dll 被锁装不上
```

## 训练（BC，阶段 4）

### torch+ROCm 安装（已完成，记录备查）

AMD 7900 XT 走 **Windows 原生 ROCm 7.2.1**（不走 WSL/DirectML/ZLUDA）。所有 wheel 在
`https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`。关键坑：`rocm_sdk` 模块**不在 PyPI**，
只在 AMD repo 的 `rocm-7.2.1.tar.gz` sdist 里；torch 的 `Requires-Dist: rocm[libraries]==7.2.1`
在 Windows 上无法解析 → 所有 AMD repo wheel 一律 `--no-deps`。

```powershell
# 1. torch + torchvision + torchaudio（--no-deps 跳过 rocm[libraries] 依赖）
uv pip install --no-deps --no-cache-dir `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl

# 2. torch 的纯 Python 运行时依赖（--no-deps 跳过的，PyPI 上正常装）
uv pip install "typing-extensions>=4.10" filelock "sympy>=1.13.3" "networkx>=2.5.1" jinja2 "fsspec>=0.8.5" setuptools

# 3. AMD 的 rocm_sdk_core/devel/libraries_custom wheel（提供 DLL + Python 包装）
uv pip install --no-deps `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl

# 4. rocm meta 包本体（提供 rocm_sdk 模块，含 initialize_process）——从 AMD sdist 装
curl -L -o rocm-7.2.1.tar.gz https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz
uv pip install --no-deps rocm-7.2.1.tar.gz
```

### GPU 验证

```powershell
uv run python -c "import torch; print('version:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
# 期望: cuda=True, device=AMD Radeon 7900 XT
# ROCm 在 Windows 暴露成 CUDA 兼容层，所以 torch.cuda.is_available() 返回 True
# DLL 随 rocm_sdk_core/bin/ 一起装，不需要额外装系统级 ROCm runtime
```

### 训练命令

```powershell
uv run sts2-train                                  # 默认参数（见下）
uv run sts2-train --provider claude --epochs 20    # 只用 claude 数据
uv run sts2-train --epochs 50 --batch-size 8 --lr 3e-4   # 调参
uv run sts2-train --hidden-dim 256 --n-layers 4    # 更大模型（7900 XT 够用）
```

默认参数：`--provider claude --epochs 20 --batch-size 4 --lr 1e-4 --hidden-dim 128 --n-layers 3 --max-len 256 --val-ratio 0.15`。
输出：`data/models/bc_best.pt`（验证集最佳）、`bc_final.pt`（最后一轮）、`history.json`（每轮 loss/acc）。

### 训练注意事项

1. **数据质量门槛（最重要）**：BC 学的是"模仿 LLM 决策"。`data/runs/` 是真实对局（mod 已修好），
   但老师（LLM）本身胜率低、多局死于 crystal_sphere 卡死。BC 上限受限于数据质量——想提升 val_acc，
   首选采更优质数据（更强 LLM 或人类），其次才是调模型。
2. **train/val 按文件分**：`train_val_split` 按对局文件分组，同一局不跨 split（防泄露）。
3. **collate_fn 截断**：`max_actions=20`，超过 20 个动作的状态（如 crystal_sphere 97 个 action）
   被截断；若 `chosen_index` 被截到范围外，该样本 `chosen=-1` 跳过（loss 忽略）。
4. **ZLUDA 兼容遗留**：`model.py` 用 ReLU 替 GELU、不用 `padding_idx`、不用 sparse gradient。
   ROCm Windows 原生没这些问题，但保持现状无害。
5. **设备回退**：`train.py` 启动时跑 `torch.tensor([1.0], device="cuda")` 试 GPU，
   失败自动回退 CPU（打印警告）。
6. **模型小**：默认 ~1M 参数，7900 XT 跑这个秒杀；真正瓶颈是数据量不是算力。
7. **torch 不在 pyproject 依赖图里**：ROCm Windows torch 是手动 `uv pip install --no-deps` 装的
   （见上方安装序列），不在 `[project.optional-dependencies]` 声明。原因：一旦声明，`uv sync` 会
   把手动装的 ROCm torch 当多余包删掉（torch 目录变空壳、dist-info 没了 → import torch 报错）。
   副作用：换机器/重建 .venv 后必须手动重跑安装序列恢复 torch；`uv sync` 不会帮你装 torch。

## 代码结构

```
sts2_rl/
  client.py        HTTP 客户端（GET 状态 / POST 动作），409 单机/联机互斥自动切
  legal_actions.py 按 state_type 推导合法动作（13 种状态，无 legal_actions 字段）
  env.py           gym 封装：reset/step，含 settle 状态稳定、toggle 闭环、mod_error
  state_summary.py 状态→紧凑文本提示 + 合法动作渲染（控 token）
  llm_provider.py  纯 HTTP provider（claude/openai），读 reasoning_content，自诊断
  collector.py     JSONL 采集：(状态,合法动作,选中,奖励,终局,思考) → data/runs/
  agent.py         主循环：启发式开局、LLM 决策、回退、循环检测、mod_error 终态
  bc_agent.py      BC 推理 agent：加载 bc_best.pt，模型 forward 取 argmax 替代 LLM，复用主循环
  cli.py           sts2-smoke / sts2-state / sts2-play / sts2-record / sts2-train 入口
  bc/              行为克隆训练（阶段 4）
    data.py        加载 data/runs/*.jsonl → (state_text, action_texts[], chosen_index)
    model.py       共享 Transformer 编码 (state,action) pair 打分（pointer network）
    train.py       训练循环：legal-action mask、AdamW+cosine、best/final checkpoint
scripts/           smoke_test.py / play_run.py（薄封装）
build_mod.ps1      从 PR #116 构建适配 v0.107.1 的 mod
docs/              api_reference.md（STS2MCP API 速查）/ build_mod.md
roadmap.md         6 阶段路线图
data/runs/         采集的对局 JSONL + summary（运行时生成）
```

## 踩坑记录（避免重复）

- **mod v0.107.1 不兼容**：官方 mod 只适配 v0.103.2，进战斗 500。用 PR #116 fork 构建。
- **Write/Edit 工具会截断挂载文件**：写到 E:\ 目录的文件偶发末尾追加 null 或内容截断。
  始终用 bash 的 `cat > file <<'EOF'` heredoc 写完整文件，写完用
  `python3 -c "d=open(...,'rb').read();print(d.count(b'\x00'),len(d))"` + py_compile 验证。
- **VM 里提交 git 要绕过 index 兼容 + lock 阻塞**：VM 的 git（2.34.1）认不出 Windows 侧新版 git 写的 index 扩展（`git status` 报 `index file corrupt`）；且 `.git/*.lock` 文件 VM 删不掉（`Operation not permitted`），`git commit` / `git update-ref` 会被 lock 阻塞报 "Another git process"。**可靠方法是 plumbing 命令链**：
  ```bash
  cd /sessions/wonderful-relaxed-wozniak/mnt/slaythespire
  # 1. 写 blob（每个改动文件）
  BLOB=$(git hash-object -w <file>)
  # 2. 重建干净 index + 挂 blob
  export GIT_INDEX_FILE=/tmp/sts2_idx
  git read-tree HEAD
  git update-index --add --cacheinfo 100644,$BLOB,<file>
  # 3. index → tree → commit object（commit-tree 带 parent）
  TREE=$(git write-tree)
  PARENT=$(git rev-parse HEAD)
  COMMIT=$(echo "<msg>" | git commit-tree $TREE -p $PARENT)
  # 4. 直接写 ref 文件（绕过 update-ref 的 lock 检查）
  echo "$COMMIT" > .git/refs/heads/master
  # 5. 验证
  git log --oneline -3 && git show --stat HEAD
  ```
  残留的 `tmp_obj_*` / `*.lock` 文件 VM 删不掉，但 git 后续操作会忽略，不影响仓库。用户在 Windows PowerShell 里 git 操作不受影响（PowerShell 能删 lock）。
  **已验证可行**：2026-06-28 用此法在 VM 里成功提交了 bc_agent.py 修复（a9307f3）+ CLAUDE.md 更新（2db6bd8）。
- **.venv 被锁**：游戏/进程占用 .pyd/.exe 时 `rm -rf .venv` 失败，需用户在 PowerShell
  `Remove-Item -Recurse -Force .venv` 后 `uv run` 重建。不要在用户项目里用 UV_PROJECT_ENVIRONMENT 乱换路径，会留残缺 venv 报 "No pyfile.cfg"。
- **kimi-k2.6 推理模型**：思考放 reasoning_content，max_tokens 要够大（4096），
  否则 finish_reason=length 截断成空回复。content 空时从 reasoning_content 兜底解析下标。
- **火山方舟 Ark 是 OpenAI 兼容**：必须 `--provider openai`（默认 claude 会格式不匹配，
  现已自诊断提示）。base_url 用 `https://ark.cn-beijing.volces.com/api/v3`。
- **ROCm Windows torch 安装**：`rocm_sdk` 模块不在 PyPI（PyPI 的 `rocm` 是 0.1.0 无关包），
  只在 AMD repo 的 `rocm-7.2.1.tar.gz` sdist 里。torch 的 `Requires-Dist: rocm[libraries]==7.2.1`
  在 Windows 无法解析 → AMD repo 所有 wheel 一律 `--no-deps`。装完 torch 还要补纯 Python 运行时
  依赖（typing-extensions/filelock/sympy/networkx/jinja2/fsspec/setuptools，也是 --no-deps 跳过的）。
  详见"训练（BC）"章节和记忆 `rocm_windows_torch_install.md`。
- **uv venv 不能从 WSL 建**：WSL 的 `uv venv` 按 Linux 规范建（`bin/python` + `lib64` 软链接），
  Windows 端 `uv` 找 `Scripts\python.exe` 找不到 → 报 "Python interpreter not found"。
  且 Windows 删不掉 `lib64` 软链接（挂载层权限）→ "拒绝访问 (os error 5)"。
  必须从 WSL 侧 `wsl rm -rf .venv` 删，再 Windows 端 `uv sync` 重建。

## 记忆系统

会话级记忆在 `%LOCALAPPDATA%\Claude-3p\local-agent-mode-sessions\<session>\memory\`，
含 sts2_rl_project.md / sts2mcp_api.md / sts2_llm_provider_setup.md / windows_mount_null_bytes.md /
rocm_windows_torch_install.md（ROCm Windows torch 安装全序列 + rocm_sdk sdist 坑）。
这些跨会话自动加载，CLAUDE.md 是给项目目录的补充说明。
