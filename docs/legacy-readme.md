# Slay the Spire 2 — 自动爬塔智能体

在 StS2 上训练能自动爬塔的智能体。路线：**LLM-agent 基线（产数据）→ 模仿学习 → RL 微调**。

环境接口依赖第三方 mod [STS2MCP](https://github.com/Gennadiyev/STS2MCP)，它在游戏内启动 localhost REST API（端口 15526），暴露完整游戏状态并接收动作。详见 `docs/api_reference.md`。

## 目录结构

```
slaythespire/
├── pyproject.toml             # uv 项目配置与依赖
├── uv.lock                    # 依赖锁定（首次 uv sync 生成，需提交）
├── README.md
├── CLAUDE.md                  # 给 AI 助手的项目说明
├── roadmap.md                 # 分阶段路线图
├── build_mod.ps1              # 从 PR #116 构建适配 v0.107.1 的 mod
├── docs/
│   ├── api_reference.md       # STS2MCP API 速查（端点/状态/动作/字段）
│   └── build_mod.md           # mod 构建说明
├── sts2_rl/
│   ├── __init__.py
│   ├── client.py              # 底层 HTTP 客户端（GET 状态 / POST 动作）
│   ├── legal_actions.py       # 由 state_type + 状态内容推导合法动作
│   ├── env.py                 # gym 风格封装（reset/step/legal_actions/reward）
│   ├── state_summary.py       # 状态→紧凑文本提示 + 合法动作渲染（控 token）
│   ├── llm_provider.py         # 纯 HTTP provider（claude/openai），读 reasoning_content
│   ├── collector.py            # JSONL 采集：(状态,合法动作,选中,奖励,终局,思考)
│   ├── agent.py               # LLM 主循环：启发式开局、LLM 决策、回退、mod_error 终态
│   ├── bc_agent.py             # BC 推理 agent：加载 bc_best.pt，模型 forward 取 argmax 替代 LLM
│   ├── recorder.py            # 人类采集模式：轮询状态变化，反推动作，记录数据
│   ├── bc/                    # 行为克隆训练（阶段 4）
│   │   ├── data.py            # 加载 jsonl → (state_text, action_texts[], chosen_index)
│   │   ├── model.py           # 共享 Transformer 编码 (state,action) pair 打分
│   │   └── train.py           # 训练循环：legal-action mask、AdamW+cosine、checkpoint
│   └── cli.py                 # 命令行入口（sts2-smoke / sts2-state / sts2-play / sts2-record / sts2-train / sts2-bc-play）
├── scripts/
│   ├── smoke_test.py          # 冒烟测试（薄封装）
│   └── play_run.py            # 对局运行（薄封装）
└── data/runs/                 # 采集的对局 JSONL + summary（运行时生成）
```

## 环境准备（用 uv）

需先安装 [uv](https://docs.astral.sh/uv/)（macOS: `brew install uv`；Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`）。

```bash
# 在项目根目录：解析并安装依赖、生成 uv.lock
uv sync

# 冒烟测试（两种等价写法）
uv run sts2-smoke
# 或
uv run python scripts/smoke_test.py

# 只读一次状态 JSON，便于核对字段
uv run sts2-state
```

## 游戏侧前置

1. 游戏 StS2 **v0.107.1**，mod 默认只适配 v0.103.2，需用 `build_mod.ps1` 从 [PR #116](https://github.com/Gennadiyev/STS2MCP/pull/116)（TanO2003 fork，已修 v0.107.1 适配）构建。
   ```powershell
   .\build_mod.ps1    # 自动探测游戏目录，构建并安装 mod
   # 注意：游戏必须完全退出，否则 mods\STS2_MCP.dll 被锁装不上
   ```
   详见 `docs/build_mod.md`。
2. 启动游戏，设置里启用 mod（首次弹许可）。确认 `http://localhost:15526/` 返回 `{"status":"ok"}`。
3. 跑 `uv run sts2-smoke`，看 state_type 与合法动作是否正常。

## 可选角色

StS2 v0.107 有 5 个角色 + 1 个随机，`--character` 支持英文或中文名：

| 英文 | 中文 | id |
|---|---|---|
| ironclad | 铁甲战士 | IRONCLAD |
| silent | 静默猎手 | SILENT |
| regent | 储君 | REGENT |
| necrobinder | 亡灵契约师 | NECROBINDER |
| defect | 故障机器人 | DEFECT |
| random | 随机 | RANDOM_CHARACTER |

注意：StS2 没有 StS1 的 Watcher（观者），换成 Regent 和 Necrobinder 两个新角色。

## 用 LLM agent 自动玩一整局（阶段 3）

LLM 决策器是纯 HTTP 脚本（用 requests，不依赖 SDK），所以能接任何 Anthropic / OpenAI 兼容的端点，包括各类中转站和自建服务。

### 配置（环境变量）

| 变量 | 说明 | 默认 |
|---|---|---|
| `STS2_LLM_PROVIDER` | `claude` / `openai` | `claude` |
| `STS2_LLM_BASE_URL` | 端点 base url（末尾带不带 `/v1` 都行） | 官方：`https://api.anthropic.com` / `https://api.openai.com` |
| `STS2_LLM_API_KEY` | API key（回退到 `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`） | 必填 |
| `STS2_LLM_MODEL` | 模型名 | `claude-sonnet-4-5` / `gpt-5` |
| `STS2_LLM_TIMEOUT` | 请求超时秒 | `60` |

**接官方 Claude**（PowerShell）：

```powershell
$env:STS2_LLM_API_KEY="sk-ant-..."
# 可选：指定模型
$env:STS2_LLM_MODEL="claude-sonnet-4-5"
```

**接第三方中转站**（base_url 指向中转地址即可）：

```powershell
$env:STS2_LLM_BASE_URL="https://your-relay.com"
$env:STS2_LLM_API_KEY="sk-..."
$env:STS2_LLM_MODEL="claude-sonnet-4-5"   # 用中转站支持的模型名
```

**接 OpenAI 兼容端点**（如火山方舟 Ark）：

```powershell
$env:STS2_LLM_PROVIDER="openai"
$env:STS2_LLM_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
$env:STS2_LLM_API_KEY="sk-..."
$env:STS2_LLM_MODEL="kimi-k2.6"   # 或 doubao 等非推理模型
```

### 运行

确保游戏已进入主菜单（或已在某局中），`uv sync` 后：

```bash
uv run sts2-play --character ironclad            # 自动开局 + 每步决策 + 采数据
uv run sts2-play --character regent               # 换角色（StS2 新角色）
uv run sts2-play --character ironclad --no-collect   # 只玩不采数据
uv run sts2-play --seed 12345 --max-steps 2000       # 固定 seed、限步
uv run sts2-play --base-url https://relay.com --model claude-sonnet-4-5   # 命令行覆盖端点
uv run sts2-play --max-tokens 4096 --character ironclad                # 推理模型(kimi等)调大思考预算
uv run sts2-play --settle-timeout 100 --debug-settle                  # 转场慢时调大 + 打印 settle 轨迹
```

- 菜单开局用启发式（不消耗 token）；其余每个决策点都问 LLM，并打印模型的思考过程（推理模型读 `reasoning_content`，否则读回复里的理由）。
- 每步把 `(状态, 合法动作, 选中动作, 奖励, 是否终局, 思考)` 写到 `data/runs/<时间戳>_claude.jsonl`，局终写 `*_summary.json`，供后续模仿学习。
- 状态稳定等待：每步发动作后轮询读状态直到变化并稳定。签名覆盖所有状态变化来源（rewards/shop/hand_select/treasure/potions/status 等），避免误判 no_progress。
- 动作失败即停：mod 报错或状态未推进时显示原因并停止，不再静默循环空烧 token。
- 成本提醒：一整局约数 M token，先用 `--max-steps` 小步试跑估成本。

## 人类采集模式（阶段 3 补充）

你自己玩游戏，后台自动采集每一步数据，用于 BC 训练。agent 被动轮询状态变化（不发动作），检测到变化后对比前后 `legal_actions` 反推人类做了什么动作（打牌、用药水、结束回合、切屏），记录到 JSONL（`provider="human"`）。检测到明显低效动作（如打攻击牌没造成伤害）会给提示。

```bash
uv run sts2-record                         # 基本采集
uv run sts2-record --poll-interval 0.3     # 更快的轮询
uv run sts2-record --no-collect            # 只看状态变化不写文件
uv run sts2-record --seed 123              # 记 seed 到文件名
```


采集的数据格式跟 LLM 模式完全一样，BC 训练时可以直接混用。

## 训练（阶段 4：行为克隆 BC）

用采集的 LLM 对局数据训练初始策略，让它学会模仿 LLM 的决策。代码在 `sts2_rl/bc/`，入口 `uv run sts2-train`。

### GPU 准备（AMD 7900 XT，Windows 原生 ROCm）

走 **Windows 原生 ROCm 7.2.1**（不走 WSL/DirectML/ZLUDA）。所有 wheel 在 `https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`。

关键坑：torch 的 `Requires-Dist: rocm[libraries]==7.2.1` 在 Windows 上无法解析（`rocm_sdk` 模块不在 PyPI），所以 **AMD repo 的 wheel 一律 `--no-deps`**，缺的依赖手动补。

```powershell
# 1. torch + torchvision + torchaudio（--no-deps）
uv pip install --no-deps --no-cache-dir `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl

# 2. torch 的纯 Python 运行时依赖（被 --no-deps 跳过，PyPI 上正常装）
uv pip install "typing-extensions>=4.10" filelock "sympy>=1.13.3" "networkx>=2.5.1" jinja2 "fsspec>=0.8.5" setuptools

# 3. AMD 的 rocm_sdk_* wheel（提供 DLL + Python 包装）
uv pip install --no-deps `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl

# 4. rocm meta 包本体（提供 rocm_sdk 模块，含 initialize_process）——从 AMD sdist 装
curl -L -o rocm-7.2.1.tar.gz https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz
uv pip install --no-deps rocm-7.2.1.tar.gz

# 验证 GPU
uv run python -c "import torch; print('cuda:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
# 期望: cuda=True, device=AMD Radeon 7900 XT
```

ROCm 在 Windows 暴露成 CUDA 兼容层，所以 `torch.cuda.is_available()` 返回 `True`。DLL 随 `rocm_sdk_core/bin/` 一起装，不需要额外装系统级 ROCm runtime。

### 训练命令

```bash
uv run sts2-train                                  # 默认参数
uv run sts2-train --provider claude --epochs 20    # 只用 claude 数据
uv run sts2-train --epochs 50 --batch-size 8 --lr 3e-4   # 调参
uv run sts2-train --hidden-dim 256 --n-layers 4    # 更大模型（7900 XT 够用）
```

默认参数：`--provider claude --epochs 20 --batch-size 4 --lr 1e-4 --hidden-dim 128 --n-layers 3 --max-len 256 --val-ratio 0.15`。
输出到 `data/models/`：`bc_best.pt`（验证集最佳）、`bc_final.pt`（最后一轮）、`history.json`（每轮 loss/acc）。

### 训练注意事项

- **数据质量门槛（最重要）**：BC 学的是"模仿 LLM 决策"，`data/runs/` 是真实对局（mod 已修好），但 LLM 老师本身胜率低、多局死于 crystal_sphere 卡死。BC 上限受限于数据质量——想提升 val_acc，首选采更优质数据（更强 LLM 或 `sts2-record` 人类数据），其次才是调模型。
- **train/val 按文件分**：同一局的数据不跨 split，防止数据泄露。
- **collate_fn 截断**：`max_actions=20`，超过 20 个动作的状态被截断；若选中动作被截到范围外，该样本跳过。
- **设备回退**：GPU 初始化失败时自动回退 CPU（打印警告），不会卡死。
- **模型小**：默认 ~1M 参数，7900 XT 跑这个秒杀；真正瓶颈是数据量不是算力。
- **torch 不在 pyproject 依赖图里**：ROCm Windows torch 是手动 `uv pip install --no-deps` 装的（见上方安装序列），不在 `[project.optional-dependencies]` 声明。一旦声明，`uv sync` 会把手动装的 ROCm torch 当多余包删掉（torch 目录变空壳、dist-info 没了 → import torch 报错）。副作用：换机器/重建 .venv 后必须手动重跑安装序列恢复 torch，`uv sync` 不会帮你装 torch。

### 真正训练流程（提升效果）

mod 已修好、训练管线已验证，现在重点是提升 BC 效果：

1. **调大模型**：`uv run sts2-train --hidden-dim 256 --n-layers 4 --batch-size 8`（7900 XT 显存富余）。
2. **清掉卡死局**：`data/runs/` 里 `terminal_state=no_progress:crystal_sphere` 的局数据质量差，挪走或删。
3. **采更优质数据**：换更强 LLM（如 claude-sonnet）多跑几十局；或 `uv run sts2-record` 自己玩采人类数据。
4. **修 crystal_sphere 处理**：agent 在水晶球事件（98 个 legal action）卡死，需修 toggle 流程。
5. **评估**：用 `bc_best.pt` 在真游戏跑局看胜率——推理 agent 已就绪（见下方"BC 推理 agent"章节）。

## BC 推理 agent（阶段 4 续）

用训练好的 `bc_best.pt` 自动玩，**不调 LLM、不消耗 token**。代码在 `sts2_rl/bc_agent.py`，入口 `uv run sts2-bc-play`。加载 checkpoint（含 tokenizer + 模型权重），每步对每个合法动作打分取 argmax（或按温度采样），复用 LLM agent 的主循环（settle / mod_error / fallback / 循环检测）。

```bash
uv run sts2-bc-play --character ironclad            # 默认 argmax + 采数据
uv run sts2-bc-play --no-collect --debug-settle     # 只玩不采数据 + 调试卡死
uv run sts2-bc-play --temperature 0.5               # argmax 卡循环时改采样探索
uv run sts2-bc-play --device cpu                    # 强制 CPU（默认 auto 选 cuda）
```

默认采到 `data/runs/*_bc.jsonl`（provider=bc），可用 `--no-collect` 关掉。启动时打印加载诊断（模型路径 / 设备 / 参数量 / 词表 / best val_acc / 温度），加载失败立即报错不浪费开局。每步打印 `[N] state_type -> 动作 (bc:model)` 和 `模型: top3候选=概率`，能看到模型是自信（top-1 概率高）还是犹豫（几个动作概率接近）。

### 加载注意

- **vocab_size 以权重为准**：训练时 `TextTokenizer` 动态扩张（遇新字符加 id），导致保存时 `config.vocab_size` 偏大、与 `model_state` 里 `token_emb.weight` 的实际行数不一致。加载时用权重的实际形状重建模型，不读 config 的 vocab_size——否则 `load_state_dict` 报 `size mismatch`。
- **argmax 易卡循环**：`--temperature 0`（默认）是确定性的，连续选同一动作会导致 no_progress 停。遇到就加 `--temperature 0.5` 采样探索。
- **效果上限受数据质量限制**：BC 学的是模仿 LLM 老师，老师本身胜率低 → BC 是弱策略 baseline。实战主要验证管线通不通、模型有没有学到东西，不是指望爬多高。想提升效果，首选采更优质数据（更强 LLM 或人类数据），其次调大模型。

## 当前状态

阶段 1（环境客户端）+ 阶段 3（LLM-agent 基线 + 数据采集）+ 阶段 4（BC 训练管线 + 推理 agent）的代码已全部写好。torch+ROCm 7.2.1 已在 Windows 装通（AMD 7900 XT），训练已在 GPU 上跑通（每 epoch ~8.5s，显存 5G/20G），BC val_acc≈0.60。mod 已修好（PR #116 fork），LLM agent 已能自动玩完整局并采到真实对局数据。**BC 推理 agent 已就绪并实战验证**（`uv run sts2-bc-play`，196 步完整对局跑通、数据采集正常，终局虽败但管线端到端打通）。当前重点是提升 BC 效果：调大模型、清掉卡死局、采更优质数据；之后进入阶段 5（RL 微调，大概率要自建 Python 快速模拟器，真游戏 RL 吞吐不够）。
