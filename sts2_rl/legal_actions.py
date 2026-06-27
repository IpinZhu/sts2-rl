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
    """menu：menu_select(option)，排除 blocked_options。game_over 只允许 main_menu。"""
    if state.get("state_type") == "game_over" or state.get("menu_screen") == "game_over":
        return [{"action": "menu_select", "option": "main_menu"}]
    options = state.get("options", []) or []
    blocked = set()
    for b in state.get("blocked_options", []) or []:
        blocked.add(b.get("name") if isinstance(b, dict) else b)
    return [{"action": "menu_select", "option": o} for o in options if o not in blocked]


def derive_legal_actions(state: dict) -> list[dict]:
    """根据 state_type 推导合法动作列表。返回可直接 POST 的 dict 列表。"""
    st = state.get("state_type", "unknown")

    if st in ("monster", "elite", "boss"):
        return _combat_actions(state)

    if st == "hand_select":
        hs = state.get("hand_select", {}) or {}
        cards = hs.get("cards", []) or []
        acts = [{"action": "combat_select_card", "card_index": c["index"]} for c in cards if "index" in c]
        # 跟 card_select/bundle_select 同款门控：can_confirm=false 时只给 select，
        # 选了之后 mod 才把 can_confirm 置 true，这时才给 confirm。
        # 否则 LLM 可能直接选 confirm 但 mod 还没就绪，动作失败。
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
            # 药水奖励：药水栏满时领不了（mod 静默拒绝，items 不变 → no_progress）。
            # 过滤掉，让 LLM 直接 proceed 跳过。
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
        # 还没选够（无预览/不能确认）时，select_card 是 toggle，可继续选/取消选
        # 选够了（preview_showing 或 can_confirm）时，加 confirm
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
        # 同 card_select：没预览时可 select_bundle 打开预览；预览开后才能 confirm
        if not (bs.get("can_confirm", False) or bs.get("preview_showing", False)):
            acts = [{"action": "select_bundle", "index": b["index"]} for b in bundles if "index" in b]
        if bs.get("can_confirm", False):
            acts.append({"action": "confirm_bundle_selection"})
        if bs.get("can_cancel", False):
            acts.append({"action": "cancel_bundle_selection"})
        return acts
        if rs.get("can_skip", False):
            acts.append({"action": "skip_relic_selection"})
        return acts

    if st == "crystal_sphere":
        cs = state.get("crystal_sphere", {}) or {}
        acts = []
        cur_tool = cs.get("tool")
        # set_tool：只在不是当前值时提供（设成已经是的值是无效动作）
        if cs.get("can_use_big_tool", True) and cur_tool != "big":
            acts.append({"action": "crystal_sphere_set_tool", "tool": "big"})
        if cs.get("can_use_small_tool", True) and cur_tool != "small":
            acts.append({"action": "crystal_sphere_set_tool", "tool": "small"})
        # click_cell: only when divinations left (can_use_big/small_tool True)
        can_divine = cs.get("can_use_big_tool", False) or cs.get("can_use_small_tool", False)
        if can_divine:
            for cell in cs.get("clickable_cells", []) or []:
                x, y = cell.get("x"), cell.get("y")
                if x is not None and y is not None:
                    acts.append({"action": "crystal_sphere_click_cell", "x": x, "y": y})
        if cs.get("can_proceed", False):
            acts.append({"action": "crystal_sphere_proceed"})
        return acts

    if st in ("menu", "game_over"):
        return _menu_actions(state)

    # unknown / overlay / None
    return []


def action_key(action: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(action.items()))
