"""把完整游戏状态 JSON 压成紧凑文本提示，供 LLM 决策。

目标：在保留决策所需信息的前提下控制 token。按 state_type 分别处理。
- summarize_state(state) -> str
- describe_action(action, state) -> str  # 把动作 dict 渲染成可读标签
- render_legal_actions(legal, state) -> str  # 编号列表
"""

from __future__ import annotations


def _trunc(s: str, n: int = 90) -> str:
    s = (s or "").replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _card_one_line(card: dict) -> str:
    name = card.get("name", "?")
    cost = card.get("cost", "?")
    ctype = card.get("type", "?")
    tt = card.get("target_type", "None")
    desc = _trunc(card.get("description", ""), 80)
    upg = "+" if card.get("is_upgraded") else ""
    return f"{name}{upg}({cost},{ctype},tgt={tt}) — {desc}"


def _power_list(powers: list) -> str:
    if not powers:
        return ""
    parts = []
    for p in powers:
        amt = p.get("amount", 0)
        parts.append(f"{p.get('name','?')}{('+' if amt>=0 else '')}{amt}")
    return ", ".join(parts)


def _player_block(state: dict) -> str:
    p = state.get("player", {}) or {}
    lines = [
        f"PLAYER: {p.get('character','?')} HP {p.get('hp')}/{p.get('max_hp')} "
        f"Block {p.get('block',0)} Gold {p.get('gold',0)}"
    ]
    if "energy" in p:
        lines.append(f"  Energy {p.get('energy')}/{p.get('max_energy')}")
    st = _power_list(p.get("status", []))
    if st:
        lines.append(f"  Status: {st}")
    relics = [r.get("name") for r in p.get("relics", []) or []]
    if relics:
        lines.append(f"  Relics: {', '.join(relics)}")
    pots = []
    for pot in p.get("potions", []) or []:
        pots.append(f"{pot.get('name','?')}(slot{pot.get('slot')})")
    if pots:
        lines.append(f"  Potions: {', '.join(pots)}")
    # 手牌
    hand = p.get("hand", []) or []
    if hand:
        lines.append(f"  HAND ({len(hand)}):")
        for c in hand:
            play = "" if c.get("can_play", True) else " [不能出:" + str(c.get("unplayable_reason")) + "]"
            lines.append(f"    [{c.get('index')}] {_card_one_line(c)}{play}")
    if "draw_pile_count" in p:
        lines.append(f"  Deck: draw {p.get('draw_pile_count')} discard {p.get('discard_pile_count')} exhaust {p.get('exhaust_pile_count')}")
    return "\n".join(lines)


def _combat_block(state: dict) -> str:
    battle = state.get("battle", {}) or {}
    out = [f"  Round {battle.get('round')} turn={battle.get('turn')}"]
    for e in battle.get("enemies", []) or []:
        intent = ""
        for it in e.get("intents", []) or []:
            intent = f"{it.get('type')} {it.get('label')}"
            break
        st = _power_list(e.get("status", []))
        ststr = f" [{st}]" if st else ""
        out.append(f"    [{e.get('entity_id')}] {e.get('name')} HP {e.get('hp')}/{e.get('max_hp')} Block {e.get('block',0)}{ststr} — Intent: {intent}")
    return "\n".join(out)


def summarize_state(state: dict) -> str:
    st = state.get("state_type", "unknown")
    run = state.get("run") or {}
    head = f"[ACT {run.get('act','?')} | FLOOR {run.get('floor','?')} | ASC {run.get('ascension',0)}]"
    parts = [head, f"STATE: {st}"]

    if st in ("monster", "elite", "boss"):
        parts.append(_player_block(state))
        parts.append("ENEMIES:")
        parts.append(_combat_block(state))
        return "\n".join(parts)

    if st == "menu":
        parts.append(f"menu_screen={state.get('menu_screen')}")
        # options 元素可能是 dict（如 character_select 屏返回 {"name":"IRONCLAD"}），
        # 直接 join 会触发 "expected str instance, dict found"。规范化成 name 字段。
        raw_opts = state.get("options", []) or []
        opt_names = [o.get("name") if isinstance(o, dict) else o for o in raw_opts]
        opt_names = [str(o) for o in opt_names if o is not None]
        parts.append("options: " + ", ".join(opt_names))
        return "\n".join(parts)

    # 其余状态都带 player（非菜单）
    if state.get("player"):
        parts.append(_player_block(state))

    if st == "card_reward":
        cr = state.get("card_reward", {}) or {}
        parts.append("CARD REWARD (pick one to add to deck):")
        for c in cr.get("cards", []) or []:
            parts.append(f"  [{c.get('index')}] {_card_one_line(c)}")
        if cr.get("can_skip"):
            parts.append("  [skip] 不拿牌")
        return "\n".join(parts)

    if st == "rewards":
        items = (state.get("rewards", {}) or {}).get("items", []) or []
        p = state.get("player", {}) or {}
        potions = p.get("potions", []) or []
        max_slots = p.get("max_potion_slots")
        parts.append("REWARDS (claim by index, or proceed):")
        for it in items:
            tag = ""
            if (it.get("type") == "potion" and max_slots is not None
                    and len(potions) >= max_slots):
                tag = " [药水栏满，领不了]"
            parts.append(f"  [{it.get('index')}] {it.get('type')}: {_trunc(it.get('description',''),80)}{tag}")
        parts.append("  [proceed] 离开")
        return "\n".join(parts)

    if st == "map":
        m = state.get("map", {}) or {}
        parts.append("NEXT NODES:")
        for opt in m.get("next_options", []) or []:
            leads = opt.get("leads_to", []) or []
            lk = ",".join(x.get("type", "?") for x in leads)
            parts.append(f"  [{opt.get('index')}] {opt.get('type')} (->{lk})" if lk else f"  [{opt.get('index')}] {opt.get('type')}")
        b = m.get("boss") or {}
        if b:
            parts.append(f"BOSS: {b.get('name')}")
        return "\n".join(parts)

    if st == "event":
        ev = state.get("event", {}) or {}
        parts.append(f"EVENT: {ev.get('event_name','?')}" + (" (Ancient)" if ev.get("is_ancient") else ""))
        parts.append("  " + _trunc(ev.get("body", ""), 200))
        for o in ev.get("options", []) or []:
            lock = " [locked]" if o.get("is_locked") else ""
            parts.append(f"  [{o.get('index')}] {_trunc(o.get('title',''),40)}: {_trunc(o.get('description',''),70)}{lock}")
        if ev.get("in_dialogue"):
            parts.append("  [dialogue] 可推进对话")
        return "\n".join(parts)

    if st == "rest_site":
        rs = state.get("rest_site", {}) or {}
        parts.append("REST SITE:")
        for o in rs.get("options", []) or []:
            en = "" if o.get("is_enabled", True) else " [disabled]"
            parts.append(f"  [{o.get('index')}] {o.get('name','?')}: {_trunc(o.get('description',''),70)}{en}")
        return "\n".join(parts)

    if st in ("shop", "fake_merchant"):
        shop = state.get("shop", {}) or {}
        parts.append("SHOP:")
        for it in shop.get("items", []) or []:
            stock = "" if it.get("is_stocked", True) else " [缺货]"
            aff = "" if it.get("can_afford", True) else " [买不起]"
            nm = it.get("card_name") or it.get("relic_name") or it.get("potion_name") or it.get("name", "?")
            parts.append(f"  [{it.get('index')}] {it.get('category','?')} {nm} {it.get('price','?')}金{stock}{aff}")
        parts.append("  [proceed] 离开")
        return "\n".join(parts)

    if st == "treasure":
        t = state.get("treasure", {}) or {}
        parts.append("TREASURE:")
        for r in t.get("relics", []) or []:
            parts.append(f"  [{r.get('index')}] {r.get('name','?')}: {_trunc(r.get('description',''),70)}")
        parts.append("  [proceed] 离开")
        return "\n".join(parts)

    if st == "card_select":
        cs = state.get("card_select", {}) or {}
        parts.append(f"CARD SELECT ({cs.get('screen_type','?')}): {_trunc(cs.get('prompt',''),100)}")
        for c in cs.get("cards", []) or []:
            parts.append(f"  [{c.get('index')}] {_card_one_line(c)}")
        return "\n".join(parts)

    if st == "relic_select":
        rs = state.get("relic_select", {}) or {}
        parts.append("RELIC SELECT (boss relic):")
        for r in rs.get("relics", []) or []:
            parts.append(f"  [{r.get('index')}] {r.get('name','?')}: {_trunc(r.get('description',''),70)}")
        if rs.get("can_skip"):
            parts.append("  [skip] 不拿")
        return "\n".join(parts)

    if st == "hand_select":
        hs = state.get("hand_select", {}) or {}
        parts.append(f"HAND SELECT ({hs.get('mode','?')}): {_trunc(hs.get('prompt',''),100)}")
        for c in hs.get("cards", []) or []:
            parts.append(f"  [{c.get('index')}] {_card_one_line(c)}")
        return "\n".join(parts)

    if st == "bundle_select":
        bs = state.get("bundle_select", {}) or {}
        parts.append("BUNDLE SELECT:")
        for b in bs.get("bundles", []) or []:
            parts.append(f"  [{b.get('index')}] bundle of {b.get('card_count','?')} cards")
        return "\n".join(parts)

    if st == "game_over":
        parts.append("GAME OVER: " + _trunc(state.get("message", ""), 120))
        return "\n".join(parts)

    # overlay / unknown 等兜底
    if st == "crystal_sphere":
        cs = state.get("crystal_sphere", {}) or {}
        parts.append(f"CRYSTAL SPHERE (tool={cs.get('tool','?')}, {cs.get('divinations_left_text','?')})")
        parts.append(f"  revealed: {len(cs.get('revealed_items',[]) or [])} items")
        cc = cs.get("clickable_cells", []) or []
        parts.append(f"  clickable cells: {len(cc)} (click to reveal)")
        if cs.get("can_proceed"):
            parts.append("  [proceed] 可离开")
        return "\n".join(parts)
    parts.append("(无结构化摘要，原始 state_type=" + st + ")")
    return "\n".join(parts)


def describe_action(action: dict, state: dict) -> str:
    """把动作 dict 渲染成可读短标签，用于呈现给 LLM。"""
    a = action.get("action")
    player = state.get("player", {}) or {}

    if a == "play_card":
        idx = action.get("card_index")
        card = next((c for c in (player.get("hand") or []) if c.get("index") == idx), None)
        nm = card.get("name", f"card#{idx}") if card else f"card#{idx}"
        tgt = action.get("target")
        return f"出 {nm}" + (f" -> {tgt}" if tgt else "")
    if a == "use_potion":
        slot = action.get("slot")
        pot = next((p for p in (player.get("potions") or []) if p.get("slot") == slot), None)
        nm = pot.get("name", f"potion#{slot}") if pot else f"potion#{slot}"
        tgt = action.get("target")
        return f"用药水 {nm}" + (f" -> {tgt}" if tgt else "")
    if a == "end_turn":
        return "结束回合"
    if a == "menu_select":
        return f"菜单: {action.get('option')}"
    if a == "choose_map_node":
        return f"走地图节点 #{action.get('index')}"
    if a == "select_card_reward":
        idx = action.get("card_index")
        cr = state.get("card_reward", {}) or {}
        c = next((c for c in (cr.get("cards") or []) if c.get("index") == idx), None)
        return f"选牌 {c.get('name','?')}" if c else f"选牌#{idx}"
    if a == "skip_card_reward":
        return "跳过选牌"
    if a == "claim_reward":
        return f"领取奖励 #{action.get('index')}"
    if a == "proceed":
        return "继续/离开"
    if a == "choose_event_option":
        idx = action.get("index")
        ev = state.get("event", {}) or {}
        o = next((o for o in (ev.get("options") or []) if o.get("index") == idx), None)
        return f"事件选项: {o.get('title','?')}" if o else f"事件选项#{idx}"
    if a == "advance_dialogue":
        return "推进对话"
    if a == "choose_rest_option":
        idx = action.get("index")
        rs = state.get("rest_site", {}) or {}
        o = next((o for o in (rs.get("options") or []) if o.get("index") == idx), None)
        return f"篝火: {o.get('name','?')}" if o else f"篝火选项#{idx}"
    if a == "shop_purchase":
        idx = action.get("index")
        shop = state.get("shop", {}) or {}
        it = next((i for i in (shop.get("items") or []) if i.get("index") == idx), None)
        nm = it.get("card_name") or it.get("relic_name") or it.get("potion_name") or "?" if it else "?"
        return f"购买 {nm}" if it else f"购买#{idx}"
    if a == "claim_treasure_relic":
        return f"拿宝箱遗物 #{action.get('index')}"
    if a == "select_relic":
        idx = action.get("index")
        rs = state.get("relic_select", {}) or {}
        r = next((r for r in (rs.get("relics") or []) if r.get("index") == idx), None)
        return f"选遗物 {r.get('name','?')}" if r else f"选遗物#{idx}"
    if a == "skip_relic_selection":
        return "跳过遗物"
    if a == "select_card":
        return f"选牌组中的牌 #{action.get('index')}"
    if a == "confirm_selection":
        return "确认选择"
    if a == "cancel_selection":
        return "取消选择"
    if a == "combat_select_card":
        return f"战斗内选牌 #{action.get('card_index')}"
    if a == "combat_confirm_selection":
        return "确认战斗选牌"
    if a == "crystal_sphere_set_tool":
        return f"占卜工具: {action.get('tool','?')}"
    if a == "crystal_sphere_click_cell":
        return f"揭开格子 ({action.get('x')},{action.get('y')})"
    if a == "crystal_sphere_proceed":
        return "结束占卜离开"
    return ",".join(f"{k}={v}" for k, v in action.items())


def render_legal_actions(legal: list, state: dict) -> str:
    if not legal:
        return "（无合法动作）"
    lines = ["LEGAL ACTIONS:"]
    for i, a in enumerate(legal):
        lines.append(f"  {i}: {describe_action(a, state)}")
    return "\n".join(lines)
