"""命令行入口，供 uv 脚本调用：
    uv run sts2-smoke   # 连接自检 + 最小动作
    uv run sts2-state   # 只读一次状态 JSON
    uv run sts2-play    # LLM agent 自动玩一整局并采数据
    uv run sts2-record  # 人类自己玩，后台自动采集数据
"""

from __future__ import annotations

import argparse
import json
import os

from .client import StS2Client
from .env import StS2Env
from .legal_actions import action_key


def smoke() -> None:
    """连接自检 + 读取状态 + 打印合法动作 + 执行一个最小动作。"""
    env = StS2Env()
    print("== 1. ping mod ==")
    try:
        print(env.client.ping())
    except Exception as e:  # noqa: BLE001
        print(f"[失败] 连不上 mod，确认游戏已启动且 STS2MCP 已启用。错误：{e}")
        return

    print("\n== 2. 读取状态 ==")
    obs, _ = env.reset()
    st = obs.get("state_type")
    print(f"state_type = {st}")
    print(f"menu_screen = {obs.get('menu_screen')}")
    if obs.get("run"):
        print(f"run = {obs['run']}")
    p = obs.get("player")
    if p:
        print(f"player: {p.get('character')} hp={p.get('hp')}/{p.get('max_hp')} gold={p.get('gold')}")
        if "energy" in p:
            print(f"  战斗: energy={p.get('energy')} hand={len(p.get('hand', []))} 张")
        battle = obs.get("battle")
        if battle:
            for e in battle.get("enemies", []):
                print(f"  敌人: {e.get('name')} hp={e.get('hp')}/{e.get('max_hp')} 意图={e.get('intents')}")

    print("\n== 3. 合法动作（前 20 个）==")
    legal = env.legal_actions()
    print(f"共 {len(legal)} 个合法动作")
    for i, a in enumerate(legal[:20]):
        print(f"  [{i}] {action_key(a)}")

    print("\n== 4. 最小循环：执行一个动作并观察状态变化 ==")
    if not legal:
        print("当前无合法动作（可能在 overlay/unknown），跳过。")
        return
    choice = next((a for a in legal if a.get("action") == "end_turn"), legal[0])
    print(f"执行: {action_key(choice)}")
    try:
        obs2, reward, term, _trunc, info = env.step(choice)
        print(f"  新 state_type = {obs2.get('state_type')}")
        print(f"  reward = {reward:.3f}  terminated = {term}")
        print(f"  新合法动作数 = {len(info.get('legal_actions', []))}")
    except Exception as e:  # noqa: BLE001
        print(f"  [执行失败] {e}")

    print("\n== 完成。若状态正常推进，说明客户端与 mod 对接成功。==")


def state() -> None:
    """只读一次状态并打印 JSON，便于调试字段。"""
    c = StS2Client()
    try:
        print(json.dumps(c.get_state(), ensure_ascii=False, indent=2))
    except Exception as e:  # noqa: BLE001
        print(f"[失败] {e}")


def play() -> None:
    """LLM agent 自动玩一整局并采集数据。"""
    parser = argparse.ArgumentParser(prog="sts2-play", description="LLM agent 自动爬塔 + 采数据")
    parser.add_argument("--provider", default=os.environ.get("STS2_LLM_PROVIDER", "claude"),
                        help="llm provider: claude / openai（默认读 STS2_LLM_PROVIDER，否则 claude）")
    parser.add_argument("--base-url", default=os.environ.get("STS2_LLM_BASE_URL"),
                        help="LLM 端点 base url，兼容第三方中转（默认读 STS2_LLM_BASE_URL，否则用官方）")
    parser.add_argument("--model", default=os.environ.get("STS2_LLM_MODEL"),
                        help="模型名（默认读 STS2_LLM_MODEL）")
    parser.add_argument("--character", default="ironclad", help="开局角色")
    parser.add_argument("--seed", default=None, help="开局 seed（可选）")
    parser.add_argument("--max-steps", type=int, default=3000, help="单局最大步数")
    parser.add_argument("--no-collect", action="store_true", help="不采集数据")
    parser.add_argument("--out-dir", default="data/runs", help="数据输出目录")
    parser.add_argument("--step-pause", type=float, default=0.1, help="发动作后初始等待秒数")
    parser.add_argument("--settle-timeout", type=float, default=8.0,
                        help="每步等状态稳定的上限秒数（转场慢就调大，如 12）")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="LLM 单次回复最大 token（商店/事件选项多时 2048 易截断；"
                             "推理模型如 kimi 思考也吃预算，建议 ≥4096）")
    parser.add_argument("--debug-settle", action="store_true",
                        help="调试：settle 超时时打印读到的状态序列，定位卡死原因")
    args = parser.parse_args()

    from .agent import StS2Agent
    from .collector import RunCollector
    from .llm_provider import make_provider

    env = StS2Env(step_pause=args.step_pause, settle_timeout=args.settle_timeout)
    env.verbose_settle = args.debug_settle
    kw = {"max_tokens": args.max_tokens}
    if args.model:
        kw["model"] = args.model
    if args.base_url:
        kw["base_url"] = args.base_url
    provider = make_provider(args.provider, **kw)
    collector = None if args.no_collect else RunCollector(
        out_dir=args.out_dir, provider=provider.name, seed=args.seed)
    agent = StS2Agent(env=env, provider=provider, collector=collector,
                      max_steps=args.max_steps, character=args.character, seed=args.seed)
    summary = agent.run()
    print("== run summary ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def record() -> None:
    """Human play mode: record each step while human plays."""
    parser = argparse.ArgumentParser(
        prog="sts2-record",
        description="human record mode")
    parser.add_argument("--out-dir", default="data/runs")
    parser.add_argument("--seed", default=None)
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--idle-timeout", type=float, default=600.0)
    parser.add_argument("--no-collect", action="store_true")
    parser.add_argument("--debug-settle", action="store_true")
    args = parser.parse_args()

    from .collector import RunCollector
    from .recorder import HumanRecorder

    env = StS2Env()
    env.verbose_settle = args.debug_settle
    collector = None if args.no_collect else RunCollector(
        out_dir=args.out_dir, provider="human", seed=args.seed)
    recorder = HumanRecorder(
        env=env, collector=collector,
        poll_interval=args.poll_interval,
        idle_timeout=args.idle_timeout)
    summary = recorder.run()
    print("== record summary ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def train() -> None:
    """BC 训练：用采集的 LLM 数据训练初始策略。"""
    import argparse
    parser = argparse.ArgumentParser(prog="sts2-train", description="BC 训练")
    parser.add_argument("--data-dir", default="data/runs", help="数据目录")
    parser.add_argument("--out-dir", default="data/models", help="模型输出目录")
    parser.add_argument("--provider", default="claude",
                        help="用哪个 provider 的数据（可逗号分隔混训，如 claude,human）")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=4, help="batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Transformer 隐藏维度（默认 256，堵位置先验后需更大容量学语义）")
    parser.add_argument("--n-layers", type=int, default=4, help="Transformer 层数（默认 4）")
    parser.add_argument("--max-len", type=int, default=256, help="最大序列长度")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--min-steps", type=int, default=10,
                        help="过滤短局阈值（步数<此值的文件跳过，防 mod_error 噪声；0=不过滤）")
    parser.add_argument("--drop-state-types", default="",
                        help="丢弃特定 state_type 的样本（逗号分隔，如 crystal_sphere）；默认不丢")
    parser.add_argument("--dropout", type=float, default=0.2, help="模型 dropout（正则化，默认 0.2）")
    parser.add_argument("--weight-decay", type=float, default=0.05, help="AdamW 权重衰减（默认 0.05）")
    parser.add_argument("--early-stop-patience", type=int, default=5,
                        help="val_acc 连续 N 轮不创新高则早停（0=关闭早停）")
    args = parser.parse_args()

    drop_types = set(s.strip() for s in args.drop_state_types.split(",") if s.strip()) or None

    from .bc.train import train as run_train
    summary = run_train(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        provider=args.provider,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        max_len=args.max_len,
        val_ratio=args.val_ratio,
        min_steps=args.min_steps,
        drop_state_types=drop_types,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        early_stop_patience=args.early_stop_patience,
    )
    print("== train summary ==")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, ensure_ascii=False, indent=2))



def bc_play() -> None:
    """BC 推理 agent：用训练好的模型自动玩一整局（不调 LLM，不消耗 token）。"""
    parser = argparse.ArgumentParser(prog="sts2-bc-play", description="BC 模型自动爬塔")
    parser.add_argument("--model", default="data/models/bc_best.pt", help="模型路径")
    parser.add_argument("--character", default="ironclad", help="开局角色")
    parser.add_argument("--seed", default=None, help="开局 seed（可选）")
    parser.add_argument("--max-steps", type=int, default=3000, help="单局最大步数")
    parser.add_argument("--no-collect", action="store_true", help="不采集数据")
    parser.add_argument("--out-dir", default="data/runs", help="数据输出目录")
    parser.add_argument("--step-pause", type=float, default=0.1, help="发动作后初始等待秒数")
    parser.add_argument("--settle-timeout", type=float, default=8.0,
                        help="每步等状态稳定的上限秒数（转场慢就调大）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="推理设备（auto 自动选 cuda）")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="采样温度（0=argmax 确定性；>0 按温度采样避免卡循环，建议 0.5-1.0）")
    parser.add_argument("--debug-settle", action="store_true",
                        help="调试：settle 超时时打印读到的状态序列")
    args = parser.parse_args()

    if args.temperature < 0:
        parser.error("--temperature 必须 >= 0")

    from .bc_agent import BCAgent
    from .collector import RunCollector

    env = StS2Env(step_pause=args.step_pause, settle_timeout=args.settle_timeout)
    env.verbose_settle = args.debug_settle
    collector = None if args.no_collect else RunCollector(
        out_dir=args.out_dir, provider="bc", seed=args.seed)
    agent = BCAgent(
        env=env, model_path=args.model, collector=collector,
        max_steps=args.max_steps, character=args.character, seed=args.seed,
        device=args.device, temperature=args.temperature,
    )
    summary = agent.run()
    print("== run summary ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))



def rl_train() -> None:
    """Online RL 微调：BC warm-start + REINFORCE with baseline。

    在真游戏上跑 N 局，每局采集轨迹后更新 policy + value head。
    BC 模型作为初始策略，value head 随机初始化。
    checkpoint 每局保存（防游戏闪退），按 episode return 保存 best。
    """
    parser = argparse.ArgumentParser(prog="sts2-rl-train",
                                     description="Online RL 微调（BC warm-start + REINFORCE）")
    parser.add_argument("--model", default="data/models/bc_best.pt", help="BC warm-start 模型路径")
    parser.add_argument("--out-dir", default="data/models", help="模型输出目录")
    parser.add_argument("--episodes", type=int, default=50, help="训练局数")
    parser.add_argument("--gamma", type=float, default=0.99, help="折扣因子")
    parser.add_argument("--lr-policy", type=float, default=1e-4, help="policy 学习率（encoder+scorer）")
    parser.add_argument("--lr-value", type=float, default=1e-3, help="value head 学习率")
    parser.add_argument("--value-weight", type=float, default=0.5, help="value loss 权重")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="采样温度（1.0=标准 softmax；<1 更确定；>1 更探索）")
    parser.add_argument("--character", default="ironclad", help="开局角色")
    parser.add_argument("--seed", default=None, help="开局 seed（可选）")
    parser.add_argument("--max-steps", type=int, default=3000, help="单局最大步数")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="训练设备（auto 自动选 cuda）")
    parser.add_argument("--step-pause", type=float, default=0.1, help="发动作后初始等待秒数")
    parser.add_argument("--settle-timeout", type=float, default=8.0,
                        help="每步等状态稳定的上限秒数（转场慢就调大）")
    parser.add_argument("--checkpoint-every", type=int, default=1,
                        help="每 N 局保存 checkpoint（默认 1=每局保存）")
    args = parser.parse_args()

    from .env import StS2Env
    from .rl.train import train_rl

    env = StS2Env(step_pause=args.step_pause, settle_timeout=args.settle_timeout)
    summary = train_rl(
        env=env,
        model_path=args.model,
        out_dir=args.out_dir,
        episodes=args.episodes,
        gamma=args.gamma,
        lr_policy=args.lr_policy,
        lr_value=args.lr_value,
        value_loss_weight=args.value_weight,
        temperature=args.temperature,
        max_steps=args.max_steps,
        character=args.character,
        seed=args.seed,
        device=args.device,
        checkpoint_every=args.checkpoint_every,
    )
    print("== rl-train summary ==")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, ensure_ascii=False, indent=2))
