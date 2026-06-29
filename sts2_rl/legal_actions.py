"""由游戏状态推导合法动作。

STS2MCP 的状态 JSON 不含 legal_actions 字段，需按 state_type + 状态内容客户端推导。
每个合法动作返回一个可直接 POST 的 dict。

约定：返回 list[dict]。RL/agent 动作 = 该列表的下标。
字段名与结构均对照 STS2MCP docs/raw-full.md 与 McpMod 源码，未臆造。

关键：card_select / bundle_select 是多步流程：
  - select_card(index) 只 toggle 选中状态，不切屏、不执行。
  - 选够指定数量后 can_confirm 变 true，此时 confirm_selection 才真正执行并切屏。
  所以"还没选够"时只给 select_card；选够了（can_confirm/preview_showing）才给 confirm。
"""

from __future__ import annotations

# 单目标 target_type 集合：需要指定某个敌人作为 target
_SINGLE_ENEMY_TARGETS = {"AnyEnemy"}
# 无需 target 的 target_type
_NO_TARGET = {"None", "Self", "AllEnemies", "AllPlayers"}


def _enemy_targets(state: dict) -> list[str]:
    """战斗中可被选为目标的敌人 entity_id 列表。"""
    enemies = state.get("battle", {}).get("enemies", []) or []
    return [e["entity_id"] for e in enemies if e.get("hp", 0) > 0 and "entity_id" in e]


def _combat_actions(state: dict) -> list[dict]:
    """monster/elite/boss：出牌、用药水、结束回合。"""
    actions: list[dict] = []
    player = state.get("player", {}) or {}
    hand = player.get("hand", []) or []
    enemies = _enemy_targets(state)

    for card in hand:
        if not card.get("can_play", False):
            continue
        idx = card["index"]
        tt = card.get("target_type", "None")
        if tt in _SINGLE_ENEMY_TARGETS:
            for eid in enemies:
                actions.append({"action": "play_card", "card_index": idx, "target": eid})
        elif tt in _NO_TARGET or tt is None:
            actions.append({"action": "play_card", "card_index": idx})
        else:
            actions.append({"action": "play_card", "card_index": idx})

    for pot in player.get("potions", []) or []:
        if not pot.get("can_use_in_combat", False):
            continue
        slot = pot["slot"]
        tt = pot.get("target_type", "None")
        if tt in _SINGLE_ENEMY_TARGETS:
            for eid in enemies:
                actions.append({"action": "use_potion", "slot": slot, "target": eid})
        else:
            actions.append({"action": "use_potion", "slot": slot})

    actions.append({"action": "end_turn"})
    return actions


def _menu_actions(state: dict) -> list[dict]:
    """menu：menu_select(option)，排除 blocked_options。game_over 只允许 main_menu。

    StS2 v0.107 的 character_select 屏 options 返回 dict 列表
    （如 [{"name": "IRONCLAD"}, "back"]），不是纯字符串。dict 不可哈希，
    直接 `o not in blocked` 会触发 unhashable type: 'dict'。
    这里把 options 和 blocked_options 都规范化成字符串再过滤。
    """
    if state.get("state_type") == "game_over" or state.get("menu_screen") == "game_over":
        return [{"action": "menu_select", "option": "main_menu"}]
    raw_options = state.get("options", []) or []
    raw_blocked = state.get("blocked_options", []) or []

    def _opt_name(o) -> str | None:
        """把 option 元素规范化成可比较的字符串。
        dict 取 'name' 字段（StS2 menu option 的标准字段）；
        str 原样返回；其他转 str。None 元素跳过。
        """
        if isinstance(o, dict):
            return o.get("name")
        if o is None:
            return None
        return str(o)

    blocked = set()
    for b in raw_blocked:
        n = _opt_name(b)
        if n is not None:
            blocked.add(n)

    actions = []
    for o in raw_options:
        n = _opt_name(o)
        if n is None or n in blocked:
            continue
        actions.append({"action": "menu_select", "option": n})
    return actions


def derive_legal_actions(state: dict) -> list[dict]:
    """根据 state_type 推导合法动作列表。返回可直接 POST 的 dict 列表。"""
    st = state.get("state_type", "unknown")

    if st in ("monster", "elite", "boss"):
        return _combat_actions(state)

    if st == "hand_select":
        hs = state.get("hand_select", {}) or {}
        cards = hs.get("cards", []) or []
        acts = [{"action": "combat_select_card", "card_index": c["index"]} for c in cards if "index" in c]
        if hs.get("can_confirm", False):
            acts.append({"action": "combat_confirm_selection"})
        return acts

    if st == "rewards":
        items = (state.get("rewards", {}) or {}).get("items", []) or []
        p = state.get("player", {}) or {}
        potions = p.get("potions", []) or []
        max_slots = p.get("max_potion_slots")
        acts = []
        for it in items:
            if "index" not in it:
                continue
            if it.get("type") == "potion" and max_slots is not None and len(potions) >= max_slots:
                continue
            acts.append({"action": "claim_reward", "index": it["index"]})
        acts.append({"action": "proceed"})
        return acts

    if st == "card_reward":
        cr = state.get("card_reward", {}) or {}
        cards = cr.get("cards", []) or []
        acts = [{"action": "select_card_reward", "card_index": c["index"]} for c in cards if "index" in c]
        if cr.get("can_skip", False):
            acts.append({"action": "skip_card_reward"})
        return acts

    if st == "map":
        nxt = (state.get("map", {}) or {}).get("next_options", []) or []
        return [{"action": "choose_map_node", "index": opt["index"]}
                for opt in nxt if isinstance(opt, dict) and "index" in opt]

    if st == "event":
        ev = state.get("event", {}) or {}
        opts = ev.get("options", []) or []
        acts = [{"action": "choose_event_option", "index": o["index"]}
                for o in opts if "index" in o and not o.get("is_locked", False)]
        if state.get("in_dialogue") or ev.get("in_dialogue"):
            acts.append({"action": "advance_dialogue"})
        return acts

    if st == "rest_site":
        rs = state.get("rest_site", {}) or {}
        opts = rs.get("options", []) or []
        acts = [{"action": "choose_rest_option", "index": o["index"]}
                for o in opts if "index" in o and o.get("is_enabled", True)]
        if rs.get("can_proceed", False):
            acts.append({"action": "proceed"})
        return acts

    if st in ("shop", "fake_merchant"):
        shop = state.get("shop", {}) or {}
        items = shop.get("items", []) or []
        acts = [{"action": "shop_purchase", "index": it["index"]}
                for it in items
                if "index" in it and it.get("is_stocked", True) and it.get("can_afford", True)]
        acts.append({"action": "proceed"})
        return acts

    if st == "treasure":
        t = state.get("treasure", {}) or {}
        relics = t.get("relics", []) or []
        acts = [{"action": "claim_treasure_relic", "index": r["index"]} for r in relics if "index" in r]
        if t.get("can_proceed", False) or not relics:
            acts.append({"action": "proceed"})
        return acts

    if st == "card_select":
        cs = state.get("card_select", {}) or {}
        cards = cs.get("cards", []) or []
        acts = []
        if not (cs.get("can_confirm", False) or cs.get("preview_showing", False)):
            acts = [{"action": "select_card", "index": c["index"]}
                    for c in cards if isinstance(c, dict) and "index" in c]
        if cs.get("can_confirm", False):
            acts.append({"action": "confirm_selection"})
        if cs.get("can_cancel", False):
            acts.append({"action": "cancel_selection"})
        return acts

    if st == "bundle_select":
        bs = state.get("bundle_select", {}) or {}
        bundles = bs.get("bundles", []) or []
        acts = []
        if not (bs.get("can_confirm", False) or bs.get("preview_showing", False)):
            acts = [{"action": "select_bundle", "index": b["index"]} for b in bundles if "index" in b]
        if bs.get("can_confirm", False):
            acts.append({"action": "confirm_bundle_selection"})
        if bs.get("can_cancel", False):
            acts.append({"action": "cancel_bundle_selection"})
        return acts

    if st == "crystal_sphere":
        cs = state.get("crystal_sphere", {}) or {}
        acts = []
        cur_tool = cs.get("tool")
        can_big = cs.get("can_use_big_tool", False)
        can_small = cs.get("can_use_small_tool", False)
        cells = cs.get("clickable_cells", []) or []
        # 过渡态保险：能占卜但 clickable_cells 还没加载出来（进入瞬间的第一帧，
        # tool=None / can_proceed=True / cells=[]）。此时 derive 只会返回 set_tool，
        # 但 set_tool 在 tool 已是该值时是无效动作，LLM/BC 选了就卡死 no_progress。
        # 返回空让 agent 识别"过渡态无合法动作"，触发重读等待画面加载完成。
        if (can_big or can_small) and not cells:
            return []
        if can_big and cur_tool != "big":
            acts.append({"action": "crystal_sphere_set_tool", "tool": "big"})
        if can_small and cur_tool != "small":
            acts.append({"action": "crystal_sphere_set_tool", "tool": "small"})
        can_divine = can_big or can_small
        if can_divine:
            for cell in cells:
                x = cell.get("x")
                y = cell.get("y")
                if x is not None and y is not None:
                    acts.append({"action": "crystal_sphere_click_cell", "x": x, "y": y})
        if cs.get("can_proceed", False):
            acts.append({"action": "crystal_sphere_proceed"})
        return acts

    if st in ("menu", "game_over"):
        return _menu_actions(state)

    return []


def action_key(action: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(action.items()))
