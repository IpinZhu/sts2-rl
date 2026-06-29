"""BC agent 实战评估：跑 N 局，统计胜率/步数/reward/死亡原因。

作为改进 BC 的对照线。每局用 BCAgent 跑完整对局，局间尝试自动回菜单，
回不去就提示用户手动回主菜单后按回车继续。

用法：
    uv run python scripts/eval_bc.py --n-games 20 --no-collect
    uv run python scripts/eval_bc.py --n-games 5 --temperature 0.5
    uv run python scripts/eval_bc.py --n-games 10 --out-report data/eval/baseline.json

输出：每局实时打印结果，全部跑完输出汇总（胜率/平均步数/平均reward/死亡原因分布），
并保存 JSON 报告到 --out-report（默认 data/eval/eval_<timestamp>.json）。
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import sys
sys.path.insert(0, ".")

from sts2_rl.client import StS2Client
from sts2_rl.env import StS2Env
from sts2_rl.bc_agent import BCAgent
from sts2_rl.collector import RunCollector

def _normalize_terminal(t) -> str:
    """把 terminal 规范化成可哈希的 str。
    BCAgent.run() 返回的 terminal 通常已是 str（如 'game_over'/'monster'/'mod_error'），
    但少数状态下 state_type 字段是 dict/list（StS2 偶尔在 overlay 等状态返回嵌套结构），
    直接放进 Counter 会触发 unhashable type: 'dict'。这里统一转 str，dict/list 用 json 序列化。
    """
    if isinstance(t, str):
        return t
    if t is None:
        return "None"
    if isinstance(t, (dict, list)):
        import json as _j
        try:
            return _j.dumps(t, ensure_ascii=False, default=str)[:200]
        except Exception:
            return str(t)[:200]
    return str(t)




def try_return_to_menu(env: StS2Env) -> bool:
    """局结束后尝试回主菜单。game_over 屏通常有确认按钮。

    尝试发 menu_select("main") 或读状态找选项；失败返回 False。
    """
    try:
        st = env.get_state()
        st_type = st.get("state_type")
        if st_type == "menu":
            return True
        # game_over / overlay 等可能有选项可点回菜单
        # 先试发 menu_select main（很多 mod 支持）
        try:
            env.client.menu_select("main")
            time.sleep(1.0)
            st = env.get_state()
            if st.get("state_type") == "menu":
                return True
        except Exception:
            pass
        return False
    except Exception:
        return False


def run_one_game(env: StS2Env, agent: BCAgent) -> dict:
    """跑一局，返回结果 dict。"""
    t0 = time.time()
    summary = agent.run()
    elapsed = time.time() - t0
    return {
        "steps": summary.get("steps", 0),
        "terminal": _normalize_terminal(summary.get("terminal", "?")),
        "victory": summary.get("victory"),
        "last_reward": summary.get("last_reward", 0.0),
        "elapsed_sec": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(prog="eval-bc", description="BC agent 实战评估")
    parser.add_argument("--model", default="data/models/bc_best.pt", help="模型路径")
    parser.add_argument("--n-games", type=int, default=10, help="跑多少局")
    parser.add_argument("--character", default="ironclad", help="开局角色")
    parser.add_argument("--max-steps", type=int, default=3000, help="单局最大步数")
    parser.add_argument("--no-collect", action="store_true", help="不采集数据（评估推荐）")
    parser.add_argument("--out-dir", default="data/runs", help="数据输出目录")
    parser.add_argument("--out-report", default="", help="报告 JSON 路径（默认 data/eval/eval_<ts>.json）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度（0=argmax）")
    parser.add_argument("--step-pause", type=float, default=0.1)
    parser.add_argument("--settle-timeout", type=float, default=8.0)
    parser.add_argument("--auto-menu", action="store_true",
                        help="尝试自动回菜单（实验性，失败则提示手动）")
    args = parser.parse_args()

    # 第一次先连一下确认游戏在线
    env = StS2Env(step_pause=args.step_pause, settle_timeout=args.settle_timeout)
    try:
        env.client.ping()
    except Exception as e:
        print(f"[错误] 连不上 mod（{e}）。确认游戏已启动且 STS2MCP 已启用。")
        return

    results = []
    print(f"== BC 实战评估: {args.n_games} 局, 模型={args.model}, temperature={args.temperature} ==\n")

    for gi in range(args.n_games):
        print(f"----- 第 {gi+1}/{args.n_games} 局 -----")
        # 每局新建 env + agent（避免内部状态污染）
        env = StS2Env(step_pause=args.step_pause, settle_timeout=args.settle_timeout)
        collector = None if args.no_collect else RunCollector(
            out_dir=args.out_dir, provider="bc_eval", seed=None)
        agent = BCAgent(
            env=env, model_path=args.model, collector=collector,
            max_steps=args.max_steps, character=args.character, seed=None,
            device=args.device, temperature=args.temperature,
            verbose=True,
        )
        try:
            r = run_one_game(env, agent)
        except Exception as e:
            print(f"[局异常] {e}")
            r = {"steps": 0, "terminal": _normalize_terminal(f"exception:{e}"), "victory": None,
                 "last_reward": 0.0, "elapsed_sec": 0.0}
        results.append(r)
        vstr = "胜" if r["victory"] else ("败" if r["victory"] is False else "?")
        print(f"[结果] 步数={r['steps']} 终态={r['terminal']} {vstr} reward={r['last_reward']:.1f} 用时={r['elapsed_sec']}s\n")

        # 局间回菜单
        if gi + 1 < args.n_games:
            if args.auto_menu:
                if try_return_to_menu(env):
                    print("[局间] 已自动回主菜单")
                else:
                    print("[局间] 自动回菜单失败。请在游戏里手动退回主菜单后按回车继续...")
                    try:
                        input()
                    except EOFError:
                        print("[局间] 非交互环境，无法等待。退出。")
                        break
            else:
                print("[局间] 请在游戏里退回主菜单（或确认已在菜单）后按回车继续（输 q 提前结束）...")
                try:
                    line = input()
                    if line.strip().lower() in ("q", "quit"):
                        print("[提前结束]")
                        break
                except EOFError:
                    print("[局间] 非交互环境，无法等待。退出。")
                    break

    # 汇总
    print("\n========== 汇总 ==========")
    n = len(results)
    n_win = sum(1 for r in results if r["victory"] is True)
    n_lose = sum(1 for r in results if r["victory"] is False)
    n_unknown = n - n_win - n_lose
    avg_steps = sum(r["steps"] for r in results) / max(n, 1)
    avg_reward = sum(r["last_reward"] for r in results) / max(n, 1)

    # 死亡原因分布
    from collections import Counter
    term_dist = Counter(r["terminal"] for r in results)

    print(f"总局数: {n}")
    print(f"胜/败/未知: {n_win}/{n_lose}/{n_unknown}")
    print(f"胜率: {n_win/max(n,1)*100:.1f}%")
    print(f"平均步数: {avg_steps:.1f}")
    print(f"平均 last_reward: {avg_reward:.1f}")
    print(f"终态分布:")
    for t, c in term_dist.most_common():
        print(f"  {t}: {c}")

    report = {
        "model": args.model,
        "n_games": n,
        "temperature": args.temperature,
        "character": args.character,
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "wins": n_win, "losses": n_lose, "unknown": n_unknown,
            "win_rate": n_win / max(n, 1),
            "avg_steps": avg_steps,
            "avg_last_reward": avg_reward,
            "terminal_dist": dict(term_dist.most_common()),
        },
        "games": results,
    }

    out_path = args.out_report
    if not out_path:
        Path("data/eval").mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = f"data/eval/eval_{ts}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存: {out_path}")


if __name__ == "__main__":
    main()
