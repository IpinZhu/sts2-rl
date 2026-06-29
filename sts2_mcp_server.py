"""STS2 MCP server: 让 Claude desktop 直接玩 Slay the Spire 2 并采集 BC 训练数据。

把 STS2MCP mod 的 REST API（localhost:15526）包成 MCP 工具，复用 sts2_rl.env 的
settle/toggle/mod_error 逻辑和 sts2_rl.collector 的 JSONL 采集。Claude 每步调
do_action(idx, reasoning)，server 自动 settle + 写 JSONL（provider=claude），
格式与 sts2-play 完全一致 → BC 训练（sts2_rl.bc.data）直接能读。

工具：
  start_run(character, seed)  开新局，启发式导航菜单到进游戏，返回首屏状态 + 合法动作
  do_action(action_index, reasoning)  执行 legal_actions[idx]，settle 后返回新状态
  finish_run(note)  关闭 JSONL、写 summary，终局或放弃时调

设计要点：
  - 状态/env/collector 在模块全局变量里跨工具调用持久（MCP server 进程存活期间）
  - 决策前重读 state（crystal_sphere 过渡帧修复，见 sts2_rl.agent 主循环同样处理）
  - 不往 stdout print（会污染 MCP 协议）；日志写 stderr + data/runs/mcp_server.log
  - env.step 返回 mod_error/settled=False 时不崩，返回错误文本让 Claude 决定是否 finish_run
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

# 日志走 stderr + 文件，绝不污染 stdout（MCP 协议用 stdout）
_LOG_PATH = Path(__file__).resolve().parent / "data" / "runs" / "mcp_server.log"
_PROJECT_ROOT = Path(__file__).resolve().parent
try:
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _log_fh = open(_LOG_PATH, "a", encoding="utf-8")
except Exception as _e:  # noqa: BLE001
    _log_fh = None


def _log(msg: str) -> None:
    line = msg.replace("\n", " ")
    if _log_fh is not None:
        try:
            _log_fh.write(line + "\n")
            _log_fh.flush()
        except Exception:  # noqa: BLE001
            pass
    print(line, file=sys.stderr, flush=True)


try:
    from mcp.server.fastmcp import FastMCP
except ImportError as e:
    _log(f"FATAL: mcp SDK 未安装。在项目目录跑 `uv pip install mcp`。错误: {e}")
    raise

from sts2_rl.collector import RunCollector
from sts2_rl.env import StS2Env
from sts2_rl.legal_actions import derive_legal_actions
from sts2_rl.state_summary import describe_action, render_legal_actions, summarize_state

mcp = FastMCP("sts2")

# ---- 跨工具调用的会话状态 ----
_env: StS2Env | None = None
_collector: RunCollector | None = None
_state: dict = {}
_legal: list = []
_step: int = 0
_character: str = "ironclad"
_terminal: str = ""
_victory: object = None
_finished: bool = False


def _format(state, legal, step, reward, terminated, note=""):
    """把状态压成给 Claude 读的紧凑文本：summary + 编号合法动作 + 步数/奖励。"""
    parts = [summarize_state(state), render_legal_actions(legal, state)]
    parts.append(
        f"[step {step} | reward {reward:+.2f} | terminated {terminated}]"
        + (f" {note}" if note else "")
    )
    return "\n".join(parts)


@mcp.tool()
def start_run(character: str = "ironclad", seed: str | None = None) -> str:
    """开一局新单机。会启发式导航菜单（main→singleplayer→standard→选角→embark）进游戏。
    返回首屏紧凑状态 + 编号合法动作。若上一局没 finish，先关掉它的采集文件。"""
    global _env, _collector, _state, _legal, _step, _character, _terminal, _victory, _finished
    _log(f"start_run(character={character}, seed={seed})")
    # 关掉上一局未结束的 collector（防文件句柄泄漏）
    if _collector is not None and not _finished:
        try:
            _collector.finish(terminal_state="abandoned", victory=None,
                              note="abandoned by new start_run")
            _log(f"  上一局 abandoned: {_collector.path}")
        except Exception as e:  # noqa: BLE001
            _log(f"  关旧 collector 失败（忽略）: {e}")
    _character = character
    _env = StS2Env()
    _collector = RunCollector(out_dir=str(_PROJECT_ROOT / "data" / "runs"), provider="claude", seed=seed)
    obs, _info = _env.reset()
    if obs.get("state_type") == "menu":
        try:
            obs = _env.start_singleplayer(character=character, seed=seed)
            _env._init_baselines()
        except Exception as e:  # noqa: BLE001
            _log(f"  start_singleplayer 失败: {e}\n{traceback.format_exc()}")
            return f"开局失败（菜单导航异常）: {e}\n可调 finish_run 放弃后重试。"
    _state = obs
    _collector.record_start(_state)
    _legal = derive_legal_actions(_state)
    _step = 0
    _terminal = _state.get("state_type", "")
    _victory = None
    _finished = False
    _log(f"  开局成功 state_type={_terminal} legal={len(_legal)} collector={_collector.path}")
    return _format(_state, _legal, _step, 0.0, False,
                   note=f"new run: {character}, data -> {_collector.path}")


@mcp.tool()
def do_action(action_index: int, reasoning: str = "") -> str:
    """执行 legal_actions[action_index]，settle 等状态稳定，自动写 JSONL，返回新状态。
    reasoning 是你选这步的理由（会记进数据，供分析/未来训练用）。
    返回的文本里若含 ERROR，说明这步失败或 mod 异常——可调 finish_run 结束或重试。
    若返回终局（terminated=True），调 finish_run 收尾。"""
    global _state, _legal, _step, _terminal, _victory
    if _env is None or _collector is None:
        return "ERROR: 还没 start_run。先调 start_run(character) 开局。"
    if _finished:
        return "ERROR: 这局已 finish_run。开新局请再调 start_run。"
    # 决策前重读最新 state（crystal_sphere 过渡帧修复，与 agent.py 一致）
    try:
        _state = _env.get_state()
    except Exception as e:  # noqa: BLE001
        _terminal = "mod_error"
        return (f"ERROR: 决策前读状态失败（mod 可能崩溃）: {e}\n"
                f"建议调 finish_run 收尾保住已采数据，然后重启游戏+mod。")
    _legal = derive_legal_actions(_state)
    if not _legal:
        _terminal = _state.get("state_type", "no_legal")
        return (f"ERROR: 当前 state_type={_terminal} 无合法动作（可能在 overlay/unknown）。\n"
                f"调 finish_run 结束。")
    if action_index < 0 or action_index >= len(_legal):
        return (f"ERROR: action_index={action_index} 越界，合法范围 [0,{len(_legal)})。\n"
                f"参考上面的 LEGAL ACTIONS 编号。")
    action = _legal[action_index]
    _log(f"[{_step + 1}] do_action idx={action_index} -> {describe_action(action, _state)} | reasoning={reasoning[:120]}")
    try:
        obs, reward, terminated, _trunc, info = _env.step(action)
    except Exception as e:  # noqa: BLE001
        _log(f"  env.step 异常: {e}\n{traceback.format_exc()}")
        return f"ERROR: env.step 异常: {e}\n建议 finish_run。"
    _step += 1
    # 写 JSONL（格式与 sts2-play collector 一致，BC 训练直接读）
    try:
        _collector.record_step(
            state=_state, legal_actions=_legal, chosen_index=action_index,
            chosen_action=action, reward=reward, terminated=terminated,
            provider="claude", rationale="claude", reasoning=reasoning,
        )
    except Exception as e:  # noqa: BLE001
        _log(f"  collector.record_step 失败（忽略，继续）: {e}")
    _state = obs
    _legal = info.get("legal_actions") or derive_legal_actions(obs)
    _terminal = obs.get("state_type", "")
    note = ""
    if info.get("error"):
        err = info["error"]
        if "mod_error" in err:
            _terminal = "mod_error"
            note = f"ERROR(mod_error): {err} — mod 崩溃，建议 finish_run + 重启游戏+mod"
        else:
            note = f"ERROR: {err}"
    elif info.get("settled") is False and not terminated:
        note = (f"WARN: 动作后状态未推进（仍在 {_terminal}）。"
                f"可能转场过慢或动作无效；可重试或 finish_run。")
    if terminated:
        msg = (obs.get("message") or "").lower()
        _victory = any(k in msg for k in ("victory", "won", " slain ", "defeated"))
        note = f"GAME OVER — {'胜利' if _victory else '失败'}: {obs.get('message', '')}"
        _log(f"  终局: {note}")
    return _format(_state, _legal, _step, reward, terminated, note=note)


@mcp.tool()
def finish_run(note: str = "") -> str:
    """关闭 JSONL 采集、写 summary。终局/放弃/重试前调。返回 summary JSON。"""
    global _finished, _terminal, _victory
    if _collector is None:
        return "ERROR: 没有 collector（还没 start_run）。"
    if _finished:
        return f"已 finish 过。summary: {_collector.summary_path}"
    try:
        summary = _collector.finish(
            terminal_state=_terminal or "unknown",
            victory=_victory,
            note=note or f"steps={_step}, character={_character}",
        )
        _finished = True
        _log(f"finish_run: {json.dumps(summary, ensure_ascii=False)}")
        return json.dumps(summary, ensure_ascii=False, indent=2)
    except Exception as e:  # noqa: BLE001
        _log(f"finish_run 异常: {e}\n{traceback.format_exc()}")
        return f"ERROR: finish_run 异常: {e}"


if __name__ == "__main__":
    _log(f"=== sts2_mcp_server 启动 (pid={os.getpid()}) ===")
    mcp.run()
