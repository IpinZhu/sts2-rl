"""LLM agent 主循环：自动玩一整局 StS2 并采集数据。

- 菜单开局用启发式（env.start_singleplayer），不消耗 LLM token
- 其余状态交给 provider 决策；每步打印模型的思考（截断显示）
- 动作失败（mod 报错）或状态未推进时，显示原因并停止，不静默循环空烧 token
- mod 崩溃（持续 500）时识别并提示重启，不反复重试
- 空合法动作 / game_over / 达到 max_steps 时结束
"""

from __future__ import annotations

from .collector import RunCollector
from .env import StS2Env
from .legal_actions import derive_legal_actions
from .llm_provider import LLMProvider
from .state_summary import render_legal_actions, summarize_state, describe_action


_SYSTEM_TAIL = (
    "\n\n从上面的 LEGAL ACTIONS 里选一个最佳动作，先用一句话说明理由，最后一行只回复该动作的整数下标。"
)


class StS2Agent:
    def __init__(
        self,
        env: StS2Env,
        provider: LLMProvider,
        collector: RunCollector | None = None,
        max_steps: int = 3000,
        character: str = "ironclad",
        seed: str | None = None,
        verbose: bool = True,
    ):
        self.env = env
        self.provider = provider
        self.collector = collector
        self.max_steps = max_steps
        self.character = character
        self.seed = seed
        self.verbose = verbose

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    @staticmethod
    def _short(text: str, n: int = 200) -> str:
        text = (text or "").replace("\n", " ").replace("\r", " ").strip()
        return text if len(text) <= n else text[: n - 1] + "…"

    def _decide(self, state: dict, legal: list) -> tuple[int, str, str]:
        """返回 (下标, 由来说明, 思考文本)。失败回退。"""
        prompt = summarize_state(state) + "\n" + render_legal_actions(legal, state) + _SYSTEM_TAIL
        try:
            idx, reasoning = self.provider.choose(prompt, len(legal))
            return idx, f"llm:{self.provider.name}", reasoning
        except Exception as e:  # noqa: BLE001
            for i, a in enumerate(legal):
                if a.get("action") == "end_turn":
                    return i, f"fallback(end_turn):{e}", ""
            return 0, f"fallback(first):{e}", ""

    def run(self) -> dict:
        env = self.env
        state = env.reset()[0]
        st = state.get("state_type")
        if st == "menu":
            self._log(f"[开局] 菜单 -> 启发式开始单机局 (角色={self.character}, seed={self.seed})")
            try:
                state = env.start_singleplayer(character=self.character, seed=self.seed)
                env._init_baselines()
            except Exception as e:  # noqa: BLE001
                self._log(f"[开局失败] {e}")
                if self.collector:
                    self.collector.finish(terminal_state=state.get("state_type", "menu"),
                                          victory=None, note=f"开局失败: {e}")
                return {"steps": 0, "terminal": state.get("state_type"), "victory": None}

        if self.collector:
            self.collector.record_start(state)

        step = 0
        terminal = state.get("state_type")
        victory = None
        last_reward = 0.0
        while step < self.max_steps:
            # 决策前重读一次最新 state。env._obs() 返回 self._state 引用，settle 期间
            # self._state 被整体替换，但循环顶部 state 变量仍指向上一次 obs 的旧 dict。
            # 对大多数状态无影响（state 字段不变），但 crystal_sphere 进入瞬间存在
            # 过渡帧（tool=None / can_proceed=True / clickable_cells=[]），derive 出来
            # 只有 set_tool 3 个动作，LLM 选了无效的 set_tool 就卡死 no_progress。
            # 重读保证 derive 和 LLM prompt 用同一份最新 state。失败走 mod_error 路径。
            try:
                state = env.get_state()
            except Exception as e:  # noqa: BLE001
                self._log(f"[停止] 决策前重读状态失败（mod 可能崩溃）: {e}")
                terminal = "mod_error"
                break
            st = state.get("state_type")
            terminal = st
            if st == "game_over":
                msg = (state.get("message") or "").lower()
                victory = any(k in msg for k in ("victory", "won", " slain ", "defeated"))
                self._log(f"[终局] game_over — {'胜利' if victory else '失败'}: {state.get('message','')}")
                break
            legal = derive_legal_actions(state)
            if not legal:
                self._log(f"[停止] state_type={st} 无合法动作（可能在 overlay/unknown），需手动处理。")
                break

            idx, rationale, reasoning = self._decide(state, legal)
            action = legal[idx]
            self._log(f"[{step+1}] {st} -> {describe_action(action, state)} ({rationale})")
            if reasoning:
                self._log(f"     思考: {self._short(reasoning)}")

            obs, reward, terminated, _trunc, info = env.step(action)
            last_reward = reward
            if self.collector:
                self.collector.record_step(
                    state=state, legal_actions=legal, chosen_index=idx,
                    chosen_action=action, reward=reward, terminated=terminated,
                    provider=self.provider.name, rationale=rationale, reasoning=reasoning,
                )

            # 动作失败（mod 报错）：显示原因并停止，不静默重试空烧 token
            if info.get("error"):
                err = info["error"]
                if "mod_error" in err:
                    self._log(f"[停止] {err}")
                    self._log("  -> mod 崩溃（HTTP 服务持续 500）。游戏 UI 可能正常但 mod 已坏。"
                              "请重启游戏 + mod 后重试。这通常不是 agent 的问题。")
                    terminal = "mod_error"
                else:
                    self._log(f"[动作失败] mod 返回错误: {err}")
                    terminal = f"action_error:{st}"
                break
            # 状态未推进（settle 超时未观测到预期变化）：提示并停止
            if info.get("settled") is False and not terminated:
                self._log(f"[停止] 动作 {describe_action(action, state)} 后状态未推进"
                          f"（仍在 {info.get('state_type')}）。可能转场过慢，可调大 --settle-timeout。")
                terminal = f"no_progress:{st}"
                break

            state = obs
            step += 1
            if terminated:
                st2 = state.get("state_type")
                terminal = st2
                msg = (state.get("message") or "").lower()
                victory = any(k in msg for k in ("victory", "won", " slain ", "defeated"))
                self._log(f"[终局] {terminal} — {'胜利' if victory else '失败'}")
                break

        summary = {"steps": step, "terminal": terminal, "victory": victory, "last_reward": last_reward}
        if self.collector:
            self.collector.finish(terminal_state=terminal, victory=victory, note=f"steps={step}")
            summary["data_path"] = str(self.collector.path)
            summary["summary_path"] = str(self.collector.summary_path)
        self._log(f"[完成] {step} 步，终态={terminal}，胜利={victory}")
        return summary
