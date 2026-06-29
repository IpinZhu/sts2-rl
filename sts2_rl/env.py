"""gym 风格的 StS2 环境封装。

依赖 STS2MCP mod 在游戏中运行（localhost:15526）。
接口：
    env = StS2Env()
    obs, info = env.reset()
    legal = env.legal_actions()
    obs, reward, terminated, truncated, info = env.step(action)
action 可以是 int（legal_actions 下标）或 dict（直接 POST）。

关键：step 发动作后会**轮询等待状态稳定**才返回。动作分三类：
  - 切屏动作（choose_map_node 等）：等到 state_type 真正变化（进战斗/事件）。
    注意 StS2 进战斗有过渡态——IsInProgress=false、地图屏没关，mod 报 map 但
    next_options 已变少；这种过渡推进也算变化。
  - toggle 动作（select_card / select_bundle）：只切换选中态，state_type 不变、
    卡片 JSON 无 selected 字段。select_card 是多步流程的 toggle——同一张选两次
    会取消，所以 env 需记录已选过的 index，不重复选同一张，直到 can_confirm
    变 true 才 confirm。legal_actions 在还没选够时只给 select_card。
  - 普通动作（play_card 等）：等决策相关字段签名变化并稳定。

mod 崩溃处理：若连续多次读状态都失败（典型是 mod 进战斗后 500），判定 mod 崩溃，
提前返回 info['error']='mod_error'，由 agent 停止——不反复重试浪费时间。
"""

from __future__ import annotations

import json
import time

from .client import StS2Client, StS2APIError
from .legal_actions import derive_legal_actions


class StS2ModError(RuntimeError):
    """mod 持续返回错误（如进战斗后 500），判定 mod 崩溃。"""


# 切屏动作：settle 必须等到 state_type 离开动作前的类型（或过渡态推进）。
_EXPECT_STATE_TYPE_CHANGE = {
    "choose_map_node",
    "choose_rest_option",
    "claim_treasure_relic",
    "select_relic",
    "skip_relic_selection",
    "confirm_bundle_selection",
    "cancel_bundle_selection",
    "confirm_selection",
    "cancel_selection",
    "combat_confirm_selection",
}

# toggle 动作：只切换选中态，不切屏。env 会做去重 + 多步闭环。
_TOGGLE_ACTIONS = {
    "select_card",
    "select_bundle",
    "combat_select_card",
}


class StS2Env:
    def __init__(
        self,
        base_url: str = "http://localhost:15526",
        timeout: float = 10.0,
        step_pause: float = 0.1,
        settle_poll: float = 0.2,
        settle_timeout: float = 8.0,
        settle_stable: int = 2,
        mod_error_threshold: int = 5,
        reward_cfg: dict | None = None,
    ):
        self.client = StS2Client(base_url, timeout)
        self.step_pause = step_pause
        self.settle_poll = settle_poll
        self.settle_timeout = settle_timeout
        self.settle_stable = settle_stable
        self.mod_error_threshold = mod_error_threshold
        self.rcfg = {
            "hp_delta": 1.0,
            "enemy_hp_delta": 0.2,
            "floor_advance": 2.0,
            "win": 100.0,
            "lose": -100.0,
            "block_gained": 0.1,
        }
        if reward_cfg:
            self.rcfg.update(reward_cfg)
        self._state: dict = {}
        self._prev_hp: float | None = None
        self._prev_enemy_hp: float | None = None
        self._prev_floor: int | None = None
        self._prev_block: float | None = None
        self.verbose_settle = False
        self._toggle_selected: set[int] = set()

    # ---- 核心 ----
    def get_state(self) -> dict:
        self._state = self.client.get_state()
        return self._state

    def legal_actions(self) -> list[dict]:
        return derive_legal_actions(self._state)

    def reset(self) -> tuple[dict, dict]:
        self.get_state()
        self._init_baselines()
        self._toggle_selected.clear()
        info = {"state_type": self._state.get("state_type"), "legal_actions": self.legal_actions()}
        return self._obs(), info

    def step(self, action: int | dict) -> tuple[dict, float, bool, bool, dict]:
        if isinstance(action, int):
            legal = self.legal_actions()
            if not legal:
                return self._obs(), 0.0, True, False, {
                    "error": "no legal action", "state_type": self._state.get("state_type")}
            if action < 0 or action >= len(legal):
                raise IndexError(f"动作下标 {action} 越界，合法范围 [0,{len(legal)})")
            action = legal[action]

        st = self._state.get("state_type")
        action_name = action.get("action")

        if st not in ("card_select", "bundle_select", "hand_select"):
            self._toggle_selected.clear()

        if action_name in _TOGGLE_ACTIONS:
            return self._step_toggle(action)

        pre_sig = self._state_sig()
        try:
            self.client.post_action(action)
        except StS2APIError as e:
            return self._obs(), -1.0, False, False, {
                "error": str(e), "action": action, "settled": False}

        if self.step_pause:
            time.sleep(self.step_pause)
        try:
            if action_name in _EXPECT_STATE_TYPE_CHANGE:
                settled = self._settle_screen_change(pre_sig)
            else:
                settled = self._settle_normal(pre_sig)
        except StS2ModError as e:
            # mod 崩溃（持续 500 等）：记录已采数据，返回 mod_error 让 agent 停
            return self._obs(), 0.0, False, False, {
                "error": f"mod_error: {e}", "action": action, "settled": False}

        reward = self._reward()
        terminated = self._state.get("state_type") == "game_over"
        info = {
            "state_type": self._state.get("state_type"),
            "action": action,
            "legal_actions": self.legal_actions(),
            "run": self._state.get("run"),
            "settled": settled,
        }
        return self._obs(), reward, terminated, False, info

    # ---- toggle 多步闭环 ----
    def _step_toggle(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        key = "card_index" if "card_index" in action else "index"
        requested = action.get(key)
        candidates = self._toggle_candidates()
        chosen = requested
        if chosen in self._toggle_selected:
            chosen = next((i for i in candidates if i not in self._toggle_selected), chosen)
        toggle_action = {**action, key: chosen}
        try:
            self.client.post_action(toggle_action)
        except StS2APIError as e:
            return self._obs(), -1.0, False, False, {
                "error": str(e), "action": toggle_action, "settled": False}
        self._toggle_selected.add(chosen)
        if self.step_pause:
            time.sleep(self.step_pause)
        try:
            self._settle_toggle()
        except StS2ModError as e:
            return self._obs(), 0.0, False, False, {
                "error": f"mod_error: {e}", "action": toggle_action, "settled": False}
        cs = self._current_toggle_state()
        if cs.get("can_confirm"):
            confirm = self._confirm_action_for(action.get("action"))
            try:
                self.client.post_action(confirm)
            except StS2APIError as e:
                return self._obs(), -1.0, False, False, {
                    "error": str(e), "action": confirm, "settled": False}
            if self.step_pause:
                time.sleep(self.step_pause)
            pre_sig = self._state_sig()
            try:
                settled = self._settle_screen_change(pre_sig)
            except StS2ModError as e:
                return self._obs(), 0.0, False, False, {
                    "error": f"mod_error: {e}", "action": confirm, "settled": False}
            reward = self._reward()
            terminated = self._state.get("state_type") == "game_over"
            info = {"state_type": self._state.get("state_type"),
                    "action": confirm, "legal_actions": self.legal_actions(),
                    "run": self._state.get("run"), "settled": settled}
            return self._obs(), reward, terminated, False, info
        return self._obs(), 0.0, False, False, {
            "state_type": self._state.get("state_type"),
            "action": toggle_action, "legal_actions": self.legal_actions(),
            "run": self._state.get("run"), "settled": True}

    def _toggle_candidates(self) -> list[int]:
        st = self._state.get("state_type")
        if st == "card_select":
            cs = self._state.get("card_select", {}) or {}
            return [c["index"] for c in cs.get("cards", []) or [] if "index" in c]
        if st == "bundle_select":
            bs = self._state.get("bundle_select", {}) or {}
            return [b["index"] for b in bs.get("bundles", []) or [] if "index" in b]
        if st == "hand_select":
            hs = self._state.get("hand_select", {}) or {}
            return [c["index"] for c in hs.get("cards", []) or [] if "index" in c]
        return []

    def _current_toggle_state(self) -> dict:
        st = self._state.get("state_type")
        if st == "card_select":
            return self._state.get("card_select", {}) or {}
        if st == "bundle_select":
            return self._state.get("bundle_select", {}) or {}
        if st == "hand_select":
            return self._state.get("hand_select", {}) or {}
        return {}

    @staticmethod
    def _confirm_action_for(toggle_action: str) -> dict:
        if toggle_action == "select_card":
            return {"action": "confirm_selection"}
        if toggle_action == "select_bundle":
            return {"action": "confirm_bundle_selection"}
        if toggle_action == "combat_select_card":
            return {"action": "combat_confirm_selection"}
        return {"action": "confirm_selection"}

    # ---- 状态稳定等待 ----
    def _state_sig(self) -> tuple:
        s = self._state or {}
        p = s.get("player") or {}
        b = s.get("battle") or {}
        enemies = tuple((e.get("entity_id"), e.get("hp"), e.get("block")) for e in b.get("enemies", []) or [])
        hand = tuple((c.get("id"), c.get("index")) for c in p.get("hand", []) or [])
        m = s.get("map") or {}
        ev = s.get("event") or {}
        rs = s.get("relic_select") or {}
        cs = s.get("card_select") or {}
        bs = s.get("bundle_select") or {}
        rw = s.get("rewards") or {}
        cr = s.get("card_reward") or {}
        sh = s.get("shop") or {}
        hs = s.get("hand_select") or {}
        tz = s.get("treasure") or {}
        csph = s.get("crystal_sphere") or {}
        return (
            s.get("state_type"),
            (s.get("run") or {}).get("floor"),
            b.get("turn"), b.get("round"),
            p.get("hp"), p.get("block"), p.get("energy"), len(p.get("hand") or []),
            enemies, hand, s.get("menu_screen"),
            tuple(o.get("index") for o in m.get("next_options", []) or []),
            tuple(o.get("index") for o in ev.get("options", []) or []),
            tuple(r.get("id") for r in rs.get("relics", []) or []),
            cs.get("can_confirm"), cs.get("preview_showing"),
            bs.get("can_confirm"), bs.get("preview_showing"),
            # rewards / card_reward / shop / hand_select / treasure：这些动作不会改
            # state_type，只改对应字段。claim_reward 让 items 缩短/标记 claimed；
            # shop_purchase 让 is_stocked 变 false、玩家金币减少；combat_select_card
            # 切换选中态、can_confirm 变 true；claim_treasure_relic 拿一个遗物后
            # relics 缩短（可能还留在 treasure 选别的）。用 json.dumps 捕获整个列表，
            # 任意字段变化都能检测到——避免 _settle_normal 误判 no_progress。
            json.dumps(rw.get("items", []), sort_keys=True, default=str),
            json.dumps(cr.get("cards", []), sort_keys=True, default=str),
            rw.get("can_proceed"),
            json.dumps(sh.get("items", []), sort_keys=True, default=str),
            p.get("gold"),
            json.dumps(hs.get("cards", []), sort_keys=True, default=str),
            hs.get("can_confirm"),
            json.dumps(tz.get("relics", []), sort_keys=True, default=str),
            tz.get("can_proceed"),
            # use_potion：药水从 player.potions 移除，玩家获得 status buff（力量等）。
            # 能量/手牌数不变，不纳入签名就检测不到用药水。
            json.dumps(p.get("potions", []), sort_keys=True, default=str),
            json.dumps(p.get("status", []), sort_keys=True, default=str),
            # crystal_sphere：set_tool 改 tool 字段（big/small），揭开图块改 cells
            # 的 is_hidden。divinations_left_text 变化反映占卜次数。用 json.dumps
            # 捕获整个 cells 列表（121 个 cell）+ tool + can_proceed + 剩余次数。
            json.dumps(csph.get("cells", []), sort_keys=True, default=str),
            csph.get("tool"),
            csph.get("can_proceed"),
            csph.get("divinations_left_text"),
        )

    def _sig_brief(self, sig: tuple) -> str:
        st = sig[0]
        floor = sig[1]
        map_opts = len(sig[11])
        n_enemies = len(sig[8])
        hand_n = sig[7]
        cc = sig[14]
        # sig[18] 是 rewards items 的 json 字符串（新增字段接在元组末尾）；
        # 解析后取长度做调试展示，让 --debug-settle 能看到奖励数变化。
        try:
            rewards_n = len(json.loads(sig[18])) if len(sig) > 18 and sig[18] else 0
        except Exception:
            rewards_n = "?"
        # sig[21] 是 shop items 的 json 字符串；sig[22] 是玩家金币
        try:
            shop_n = len(json.loads(sig[21])) if len(sig) > 21 and sig[21] else 0
        except Exception:
            shop_n = "?"
        gold = sig[22] if len(sig) > 22 else None
        # sig[23] 是 hand_select cards 的 json 字符串；sig[24] 是 hand_select.can_confirm
        try:
            hs_n = len(json.loads(sig[23])) if len(sig) > 23 and sig[23] else 0
        except Exception:
            hs_n = "?"
        hs_cc = sig[24] if len(sig) > 24 else None
        # sig[25] 是 treasure relics 的 json 字符串；sig[26] 是 treasure.can_proceed
        try:
            tz_n = len(json.loads(sig[25])) if len(sig) > 25 and sig[25] else 0
        except Exception:
            tz_n = "?"
        tz_cp = sig[26] if len(sig) > 26 else None
        # sig[27] 是 player.potions；sig[28] 是 player.status（力量等 buff）
        try:
            pot_n = len(json.loads(sig[27])) if len(sig) > 27 and sig[27] else 0
        except Exception:
            pot_n = "?"
        try:
            st_n = len(json.loads(sig[28])) if len(sig) > 28 and sig[28] else 0
        except Exception:
            st_n = "?"
        # sig[29] 是 crystal_sphere cells；sig[30] tool；sig[31] can_proceed；sig[32] divinations_left
        cs_tool = sig[30] if len(sig) > 30 else None
        cs_cp = sig[31] if len(sig) > 31 else None
        cs_div = sig[32] if len(sig) > 32 else None
        return f"{st}/floor{floor}/map_opts{map_opts}/enemies{n_enemies}/hand{hand_n}/can_confirm={cc}/rewards={rewards_n}/shop={shop_n}/gold={gold}/hs={hs_n}(cc={hs_cc})/tz={tz_n}(cp={tz_cp})/pot={pot_n}/buf={st_n}/cs(tool={cs_tool},cp={cs_cp},{cs_div})"

    def _is_transition_progress(self, pre_sig: tuple) -> bool:
        sig = self._state_sig()
        if sig[0] != pre_sig[0]:
            return False
        return sig[1:] != pre_sig[1:]

    def _read_with_mod_guard(self, trace: list) -> bool:
        """读一次状态。返回 True=成功；False=失败。
        连续失败超过阈值抛 StS2ModError（判定 mod 崩溃）。"""
        try:
            self.get_state()
            self._read_fail = 0
            return True
        except Exception as e:
            self._read_fail = getattr(self, "_read_fail", 0) + 1
            if self.verbose_settle:
                trace.append(f"读异常({self._read_fail}):{e}")
            if self._read_fail >= self.mod_error_threshold:
                raise StS2ModError(
                    f"mod 连续 {self._read_fail} 次读状态失败（可能进战斗后崩溃，500）。"
                    f"游戏 UI 可能正常但 mod HTTP 服务已坏，需重启游戏+mod。最后错误: {e}")
            return False

    def _settle_screen_change(self, pre_sig: tuple) -> bool:
        import time as _t
        self._read_fail = 0
        pre_st = pre_sig[0]
        deadline = _t.time() + self.settle_timeout
        last_sig = pre_sig
        stable = 0
        trace = []
        while _t.time() < deadline:
            _t.sleep(self.settle_poll)
            if not self._read_with_mod_guard(trace):
                stable = 0
                continue
            sig = self._state_sig()
            if self.verbose_settle: trace.append(self._sig_brief(sig))
            if sig[0] != pre_st:
                if sig == last_sig:
                    stable += 1
                    if stable >= self.settle_stable:
                        return True
                else:
                    stable = 0
                last_sig = sig
            elif self._is_transition_progress(pre_sig):
                if sig == last_sig:
                    stable += 1
                    if stable >= self.settle_stable:
                        return True
                else:
                    stable = 0
                last_sig = sig
            else:
                stable = 0
                last_sig = sig
        # 超时：尝试最后读一次（容错）
        try:
            self.get_state()
        except Exception:
            pass
        if self.verbose_settle:
            print(f"  [settle 超时] pre={self._sig_brief(pre_sig)} 最终={self._sig_brief(self._state_sig())}")
            print(f"  [settle 轨迹] {' -> '.join(trace[-12:]) if trace else '(无)'}")
        return False

    def _settle_normal(self, pre_sig: tuple) -> bool:
        import time as _t
        self._read_fail = 0
        deadline = _t.time() + self.settle_timeout
        last_sig = pre_sig
        stable = 0
        changed = False
        trace = []
        while _t.time() < deadline:
            _t.sleep(self.settle_poll)
            if not self._read_with_mod_guard(trace):
                stable = 0
                continue
            sig = self._state_sig()
            if self.verbose_settle: trace.append(self._sig_brief(sig))
            if sig != pre_sig:
                changed = True
            if sig == last_sig:
                if changed:
                    stable += 1
                    if stable >= self.settle_stable:
                        return True
            else:
                stable = 0
                last_sig = sig
        try:
            self.get_state()
        except Exception:
            pass
        if self.verbose_settle:
            print(f"  [settle 超时] pre={self._sig_brief(pre_sig)} 最终={self._sig_brief(self._state_sig())}")
            print(f"  [settle 轨迹] {' -> '.join(trace[-12:]) if trace else '(无)'}")
        return changed

    def _settle_toggle(self) -> None:
        import time as _t
        self._read_fail = 0
        trace = []
        for _ in range(self.settle_stable):
            _t.sleep(self.settle_poll)
            if not self._read_with_mod_guard(trace):
                continue

    # ---- 奖励 ----
    def _init_baselines(self):
        p = self._state.get("player", {}) or {}
        self._prev_hp = p.get("hp")
        self._prev_block = p.get("block", 0) or 0
        self._prev_floor = (self._state.get("run", {}) or {}).get("floor")
        self._prev_enemy_hp = self._total_enemy_hp()

    def _total_enemy_hp(self) -> float:
        enemies = (self._state.get("battle", {}) or {}).get("enemies", []) or []
        return sum(e.get("hp", 0) for e in enemies)

    def _reward(self) -> float:
        p = self._state.get("player", {}) or {}
        r = 0.0
        hp = p.get("hp")
        if self._prev_hp is not None and hp is not None:
            r += (hp - self._prev_hp) * self.rcfg["hp_delta"]
        block = p.get("block", 0) or 0
        if block > (self._prev_block or 0):
            r += (block - (self._prev_block or 0)) * self.rcfg["block_gained"]
        ehp = self._total_enemy_hp()
        if self._prev_enemy_hp is not None:
            r += (self._prev_enemy_hp - ehp) * self.rcfg["enemy_hp_delta"]
        floor = (self._state.get("run", {}) or {}).get("floor")
        if self._prev_floor is not None and floor is not None and floor > self._prev_floor:
            r += (floor - self._prev_floor) * self.rcfg["floor_advance"]
        if self._state.get("state_type") == "game_over":
            msg = (self._state.get("message") or "").lower()
            if "victory" in msg or "won" in msg or " slain " in msg:
                r += self.rcfg["win"]
            else:
                r += self.rcfg["lose"]
        self._prev_hp = hp if hp is not None else self._prev_hp
        self._prev_block = block
        self._prev_enemy_hp = ehp
        self._prev_floor = floor if floor is not None else self._prev_floor
        return r

    def _obs(self) -> dict:
        return self._state

    def start_singleplayer(self, character: str = "ironclad", seed: str | None = None) -> dict:
        """从主菜单开始单机局，一路导航到进入游戏。

        StS2 v0.107 菜单流：main → singleplayer → [standard/custom/daily]
        → character_select → 选角 → [embark 确认] → 进游戏。

        关键：每步 menu_select 后必须 settle 等待状态稳定（菜单转场有动画），
        否则读到过渡态会误判 menu_screen，导致导航走偏。原实现每步只 get_state()
        一次不 settle，选角后还有 embark 屏没处理，主循环就接管决策，BC 模型
        在 menu 屏乱选（如选 DEFECT）就崩。

        导航用启发式：standard 模式、指定角色、遇到 embark 就确认，直到
        state_type 离开 menu 或超过最大步数（防菜单结构变化死循环）。
        """
        self.get_state()
        if self._state.get("state_type") != "menu":
            return self._state

        char_aliases = {
            "ironclad": "铁甲战士",
            "silent": "静默猎手",
            "regent": "储君",
            "necrobinder": "亡灵契约师",
            "defect": "故障机器人",
            "random": "随机",
            "random_character": "随机",
        }
        target = character.lower()
        max_nav_steps = 8  # 最多导航 8 步，防菜单结构异常死循环
        # v0.107 character_select 屏三步流程：点角色(toggle选中) -> confirm(确认) -> embark(出发)
        # 用状态机记录走到哪步：None=未选角, "chosen"=已选角, "confirmed"=已确认
        char_step = None

        for _ in range(max_nav_steps):
            st = self._state.get("state_type")
            if st != "menu":
                break

            ms = self._state.get("menu_screen")
            opts = self._state.get("options", []) or []
            # 规范化 options：dict 取 name，str 原样
            opt_names = []
            opt_map = {}
            for o in opts:
                n = o.get("name") if isinstance(o, dict) else o
                if n is None:
                    continue
                opt_names.append(str(n))
                opt_map[str(n)] = n

            # 决定这一步选什么
            choice = None
            if ms == "main":
                choice = "singleplayer" if "singleplayer" in opt_names else None
            elif ms in ("singleplayer", None):
                choice = "standard" if "standard" in opt_names else None
            elif ms == "character_select":
                # v0.107 选角三步：点角色(toggle) -> confirm -> embark
                # 按 char_step 状态依次推进，避免重复点角色或漏点 confirm
                if char_step is None:
                    # 步骤1：点角色选中（toggle）
                    for n in opt_names:
                        if n.lower() == target:
                            choice = n
                            char_step = "chosen"
                            break
                    if not choice:
                        chars = self._state.get("characters", []) or []
                        for c in chars:
                            cn = str(c.get("name", ""))
                            if target in cn.lower() or cn.lower() in target:
                                choice = cn
                                char_step = "chosen"
                                break
                    if not choice and target in char_aliases:
                        cn_name = char_aliases[target]
                        for n in opt_names:
                            if n == cn_name:
                                choice = n
                                char_step = "chosen"
                                break
                elif char_step == "chosen":
                    # 步骤2：点 confirm 确认选角并出发（mod message 会显示 "Embarking on run"）
                    # confirm 本身就是 embark，不要再单独点 embark（会失败）
                    if "confirm" in opt_names:
                        choice = "confirm"
                        char_step = "embarked"
                # char_step="embarked" 后：confirm 已触发转场，但游戏可能还在
                # character_select 过渡态（settle 超时读到旧屏）。这时不点任何动作，
                # 靠下面的延长 settle 等转场完成，循环顶部 st != "menu" 会退出。
            else:
                # 未知 menu_screen（embark 确认屏等）：优先推进类选项
                for kw in ("embark", "continue", "proceed", "start", "begin", "confirm"):
                    for n in opt_names:
                        if kw in n.lower():
                            choice = n
                            break
                    if choice:
                        break
                if not choice:
                    for n in opt_names:
                        if n.lower() != "back":
                            choice = n
                            break

            if not choice:
                break

            option_val = opt_map.get(choice, choice)
            try:
                self.client.menu_select(option_val, seed=seed)
            except Exception:
                break
            seed = None  # 只第一次传 seed

            # settle：等状态变化并稳定
            # embarked 后游戏在转场（"Embarking on run"），但 _settle_screen_change
            # 可能误判（state_type 短暂变化又回到 menu）。embarked 后改用主动轮询：
            # 直接读状态直到 state_type 真正离开 menu，用更长超时。
            import time as _t
            if char_step == "embarked":
                # embark 转场：轮询直到离开 menu（最长 20 秒）
                deadline = _t.time() + 20.0
                while _t.time() < deadline:
                    _t.sleep(0.5)
                    try:
                        self.get_state()
                    except Exception:
                        continue
                    cur_st = self._state.get("state_type")
                    if cur_st != "menu":
                        break
            else:
                pre_sig = self._state_sig()
                try:
                    self._settle_screen_change(pre_sig)
                except Exception:
                    pass
        return self._state
