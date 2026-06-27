"""人类采集 agent：你正常玩游戏，后台轮询状态变化自动记录每一步。

- 不发动作，只被动观察状态变化
- 检测到状态变了 -> 对比变化前后的 legal_actions，反推人类做了什么动作
- 记录到 JSONL（格式跟 LLM 采集一样，provider="human"）
- 简单提示：检测到明显低效动作时给提示（不强制）

反推动作的原理：
  轮询发现状态从 A 变到 B。看 A 时刻的 legal_actions，找出哪个动作
  最可能造成 A->B 的变化（比如手牌少了一张 + 敌人掉血 = 打了那张牌）。
  如果判断不出来，就标记 unknown，但仍然记录状态变化。
"""

from __future__ import annotations

import time

from .collector import RunCollector
from .env import StS2Env
from .legal_actions import derive_legal_actions, action_key
from .state_summary import summarize_state, describe_action


class HumanRecorder:
    """人类采集 agent：轮询状态变化，反推动作，记录数据。"""

    def __init__(
        self,
        env: StS2Env,
        collector: RunCollector | None = None,
        poll_interval: float = 0.5,
        idle_timeout: float = 600.0,
        verbose: bool = True,
    ):
        self.env = env
        self.collector = collector
        self.poll_interval = poll_interval
        self.idle_timeout = idle_timeout
        self.verbose = verbose

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def _infer_action(
        self, prev_state: dict, curr_state: dict, prev_legal: list
    ) -> tuple[int | None, dict | None, str]:
        """对比前后状态，反推人类做了什么动作。

        返回 (下标, 动作dict, 由来说明)。判断不出来返回 (None, None, "unknown")。
        """
        prev_st = prev_state.get("state_type")
        curr_st = curr_state.get("state_type")

        # 1. state_type 变了（切屏）：找切屏类动作
        if prev_st != curr_st:
            for i, a in enumerate(prev_legal):
                if a.get("action") in (
                    "choose_map_node", "proceed", "claim_reward",
                    "claim_treasure_relic", "select_relic", "skip_relic_selection",
                    "confirm_selection", "cancel_selection",
                    "confirm_bundle_selection", "cancel_bundle_selection",
                    "combat_confirm_selection", "choose_rest_option",
                    "choose_event_option", "advance_dialogue",
                    "shop_purchase", "skip_card_reward", "select_card_reward",
                    "menu_select", "crystal_sphere_proceed",
                ):
                    return i, a, f"切屏 {prev_st}->{curr_st}"
            return None, None, f"切屏 {prev_st}->{curr_st}（无法确定具体动作）"

        # 2. state_type 没变（战斗内动作）：对比手牌/敌人/能量变化
        prev_p = prev_state.get("player", {}) or {}
        curr_p = curr_state.get("player", {}) or {}
        prev_hand = prev_p.get("hand", []) or []
        curr_hand = curr_p.get("hand", []) or []
        prev_energy = prev_p.get("energy")
        curr_energy = curr_p.get("energy")
        prev_enemies = (prev_state.get("battle", {}) or {}).get("enemies", []) or []
        curr_enemies = (curr_state.get("battle", {}) or {}).get("enemies", []) or []
        prev_battle = prev_state.get("battle", {}) or {}
        curr_battle = curr_state.get("battle", {}) or {}

        # 2a. end_turn：turn 字段变化（player->enemy 或 enemy->player）
        if prev_battle.get("turn") != curr_battle.get("turn"):
            for i, a in enumerate(prev_legal):
                if a.get("action") == "end_turn":
                    return i, a, "结束回合"

        # 2b. 打牌：手牌少了某张（用 card_id 匹配，不用 card_index——后者会变）
        # 关键：用 id 找出被打出的牌，再在 prev_legal 里找对应的 play_card 动作
        curr_ids = {c.get("id") for c in curr_hand}
        played_cards = [c for c in prev_hand if c.get("id") not in curr_ids]
        if played_cards and len(curr_hand) < len(prev_hand):
            target_card = played_cards[0]
            # 在 prev_legal 里找 card_index 匹配的 play_card 动作
            # 注意：prev_legal 是基于 prev_state 生成的，card_index 对应 prev_hand 的 index
            target_idx = target_card.get("index")
            for i, a in enumerate(prev_legal):
                if a.get("action") == "play_card" and a.get("card_index") == target_idx:
                    prev_ehp = sum(e.get("hp", 0) for e in prev_enemies)
                    curr_ehp = sum(e.get("hp", 0) for e in curr_enemies)
                    dmg = prev_ehp - curr_ehp
                    note = f"打出 {target_card.get('name','?')}"
                    if dmg > 0:
                        note += f"（造成 {dmg} 伤害）"
                    else:
                        note += "（未直接造成伤害，可能是防御牌/技能牌）"
                    return i, a, note
            # 找不到精确匹配，用牌名兜底
            return None, None, f"打出 {target_card.get('name','?')}（card_index 不匹配）"

        # 2c. 药水少了：用了药水
        prev_potions = prev_p.get("potions", []) or []
        curr_potions = curr_p.get("potions", []) or []
        if len(curr_potions) < len(prev_potions):
            curr_slots = {p.get("slot") for p in curr_potions}
            used = [p for p in prev_potions if p.get("slot") not in curr_slots]
            if used:
                pot = used[0]
                for i, a in enumerate(prev_legal):
                    if a.get("action") == "use_potion" and a.get("slot") == pot.get("slot"):
                        return i, a, f"用 {pot.get('name','?')} 药水"
                return None, None, f"用 {pot.get('name','?')} 药水"

        # hand_select toggle：can_confirm 变了
        prev_hs = prev_state.get("hand_select", {}) or {}
        curr_hs = curr_state.get("hand_select", {}) or {}
        if prev_hs.get("can_confirm") != curr_hs.get("can_confirm"):
            for i, a in enumerate(prev_legal):
                if a.get("action") == "combat_select_card":
                    return i, a, "战斗内选牌"

        # card_select / bundle_select toggle
        prev_cs = prev_state.get("card_select", {}) or {}
        curr_cs = curr_state.get("card_select", {}) or {}
        if prev_cs.get("can_confirm") != curr_cs.get("can_confirm"):
            for i, a in enumerate(prev_legal):
                if a.get("action") == "select_card":
                    return i, a, "选牌"

        return None, None, "unknown（状态变了但无法确定具体动作）"

    def _check_inefficient(
        self, prev_state: dict, curr_state: dict, action: dict | None, note: str
    ) -> str | None:
        """检测明显低效动作，返回提示字符串。无问题返回 None。"""
        if not action:
            return None
        a_name = action.get("action")

        # 打出攻击牌但没造成伤害（可能被格挡/无敌人）
        if a_name == "play_card":
            prev_enemies = (prev_state.get("battle", {}) or {}).get("enemies", []) or []
            curr_enemies = (curr_state.get("battle", {}) or {}).get("enemies", []) or []
            prev_ehp = sum(e.get("hp", 0) for e in prev_enemies)
            curr_ehp = sum(e.get("hp", 0) for e in curr_enemies)
            prev_p = prev_state.get("player", {}) or {}
            curr_p = curr_state.get("player", {}) or {}
            prev_hand = prev_p.get("hand", []) or []
            curr_hand = curr_p.get("hand", []) or []
            # 手牌少了说明打了牌
            if len(curr_hand) < len(prev_hand) and prev_ehp == curr_ehp:
                curr_ids = {c.get("id") for c in curr_hand}
                played = [c for c in prev_hand if c.get("id") not in curr_ids]
                if played:
                    card = played[0]
                    if card.get("type") == "Attack" and card.get("cost") not in (None, "0"):
                        return f"  [提示] 打出攻击牌 {card.get('name','?')} 但未造成伤害（可能被格挡）"

        # 用药水但没获得 buff
        if a_name == "use_potion":
            prev_p = prev_state.get("player", {}) or {}
            curr_p = curr_state.get("player", {}) or {}
            prev_status = prev_p.get("status", []) or []
            curr_status = curr_p.get("status", []) or []
            if len(prev_status) == len(curr_status):
                return f"  [提示] 用了药水但 status 没变化（可能目标不对）"

        return None

    def run(self) -> dict:
        """主循环：轮询状态变化，反推动作，记录。"""
        env = self.env

        self._log("[人类采集] 读取初始状态...")
        state = env.reset()[0]
        st = state.get("state_type")

        if st == "menu":
            self._log("[提示] 当前在菜单。请自己开始游戏（选角色、选单机模式）。")
            self._log("       采集会在你开始操作后自动开始。")
            self._log("       按 Ctrl+C 停止采集。")

        if self.collector:
            self.collector.record_start(state)

        prev_state = state
        prev_legal = derive_legal_actions(prev_state)
        prev_sig = env._state_sig()

        step = 0
        terminal = st
        victory = None
        last_idle = time.time()
        last_change_time = time.time()

        self._log(f"[开始] 当前 state_type={st}，等你操作...")
        self._log(f"  合法动作: {len(prev_legal)} 个")

        try:
            while True:
                time.sleep(self.poll_interval)

                # 读当前状态
                try:
                    curr_state = env.get_state()
                except Exception as e:
                    self._log(f"[读状态失败] {e}（mod 可能崩了，等 2 秒重试）")
                    time.sleep(2)
                    continue

                curr_st = curr_state.get("state_type")

                # 检查终局
                if curr_st == "game_over":
                    msg = (curr_state.get("message") or "").lower()
                    victory = any(k in msg for k in ("victory", "won", " slain ", "defeated"))
                    self._log(f"[终局] game_over — {'胜利' if victory else '失败'}: {curr_state.get('message','')}")
                    terminal = "game_over"
                    break

                # 检查状态是否变化
                curr_sig = env._state_sig()
                if curr_sig == prev_sig:
                    # 状态没变，更新 idle 计时
                    last_idle = time.time()
                    continue

                # 状态变了！但先判断是不是人类动作造成的
                # 敌人回合的自动变化（敌人攻击、回合切换自动抽牌）不记录
                prev_battle = prev_state.get("battle", {}) or {}
                curr_battle = curr_state.get("battle", {}) or {}
                prev_turn = prev_battle.get("turn")
                curr_turn = curr_battle.get("turn")

                # 如果当前是敌人回合，跳过（这是游戏自动处理的，不是人类动作）
                if curr_turn == "enemy" and prev_st == curr_st:
                    prev_state = curr_state
                    prev_legal = derive_legal_actions(curr_state)
                    prev_sig = curr_sig
                    continue

                # 如果是回合切换的瞬间（player->enemy），由 end_turn 检测处理，
                # 但 enemy->player 的切换是自动抽牌，不记录
                if prev_turn == "enemy" and curr_turn == "player" and prev_st == curr_st:
                    prev_state = curr_state
                    prev_legal = derive_legal_actions(curr_state)
                    prev_sig = curr_sig
                    continue

                # 状态变了！反推动作
                step += 1
                idx, action, note = self._infer_action(prev_state, curr_state, prev_legal)
                last_change_time = time.time()

                self._log(f"\n[{step}] 状态变化: {prev_state.get('state_type')} -> {curr_st}")
                if action:
                    self._log(f"  推断动作: {describe_action(action, prev_state)} ({note})")
                else:
                    self._log(f"  {note}")

                # 检测低效动作
                hint = self._check_inefficient(prev_state, curr_state, action, note)
                if hint:
                    self._log(hint)

                # 记录
                if self.collector:
                    # 计算奖励（复用 env 的 reward 逻辑）
                    env._state = curr_state
                    reward = env._reward()
                    self.collector.record_step(
                        state=prev_state, legal_actions=prev_legal,
                        chosen_index=idx, chosen_action=action,
                        reward=reward, terminated=(curr_st == "game_over"),
                        provider="human", rationale=note, reasoning="",
                    )

                prev_state = curr_state
                prev_legal = derive_legal_actions(curr_state)
                prev_sig = curr_sig
                last_idle = time.time()

                self._log(f"  当前 state_type={curr_st}，合法动作 {len(prev_legal)} 个，继续等...")

        except KeyboardInterrupt:
            self._log("\n[停止] 用户中断采集（Ctrl+C）")
            terminal = "user_interrupt"

        summary = {"steps": step, "terminal": terminal, "victory": victory}
        if self.collector:
            self.collector.finish(terminal_state=terminal, victory=victory, note=f"human record, steps={step}")
            summary["data_path"] = str(self.collector.path)
            summary["summary_path"] = str(self.collector.summary_path)
        self._log(f"[完成] 采集 {step} 步，终态={terminal}，胜利={victory}")
        return summary
