"""STS2MCP HTTP 客户端。

基址 http://localhost:15526，无鉴权。
- GET /api/v1/singleplayer?format=json  读状态
- POST /api/v1/singleplayer  body {"action":...}  执行动作
"""

from __future__ import annotations

import json
from typing import Any

import requests


class StS2APIError(RuntimeError):
    """mod 返回 status=error 或 HTTP 非 2xx。"""


class StS2Client:
    def __init__(self, base_url: str = "http://localhost:15526", timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    # ---- 基础 ----
    def ping(self) -> dict:
        """根路径自检，返回 {"message":..., "status":"ok"}。"""
        r = self.session.get(self.base_url + "/", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def get_state(self, mode: str = "singleplayer") -> dict:
        """读取当前游戏状态。mode: 'singleplayer' | 'multiplayer'。"""
        url = f"{self.base_url}/api/v1/{mode}"
        r = self.session.get(url, params={"format": "json"}, timeout=self.timeout)
        if r.status_code == 409:
            # 单机/联机互斥：换一个 mode 再试，避免调用方踩坑
            other = "multiplayer" if mode == "singleplayer" else "singleplayer"
            r2 = self.session.get(
                f"{self.base_url}/api/v1/{other}",
                params={"format": "json"},
                timeout=self.timeout,
            )
            if r2.ok:
                return r2.json()
            raise StS2APIError(f"409 且备用 mode 也失败: {r2.text}")
        r.raise_for_status()
        return r.json()

    def post_action(self, action: dict, mode: str = "singleplayer") -> dict:
        """执行动作。action 是可直接 POST 的 dict，如 {"action":"end_turn"}。返回 mod 响应。"""
        url = f"{self.base_url}/api/v1/{mode}"
        r = self.session.post(url, data=json.dumps(action), timeout=self.timeout,
                              headers={"Content-Type": "application/json"})
        if r.status_code == 409:
            other = "multiplayer" if mode == "singleplayer" else "singleplayer"
            r = self.session.post(
                f"{self.base_url}/api/v1/{other}",
                data=json.dumps(action),
                timeout=self.timeout,
                headers={"Content-Type": "application/json"},
            )
        r.raise_for_status()
        body = r.json()
        if body.get("status") == "error":
            raise StS2APIError(body.get("message", "未知错误"))
        return body

    # ---- 便捷封装 ----
    def state_type(self) -> str:
        return self.get_state().get("state_type", "unknown")

    def play_card(self, card_index: int, target: str | None = None) -> dict:
        a = {"action": "play_card", "card_index": card_index}
        if target:
            a["target"] = target
        return self.post_action(a)

    def use_potion(self, slot: int, target: str | None = None) -> dict:
        a = {"action": "use_potion", "slot": slot}
        if target:
            a["target"] = target
        return self.post_action(a)

    def end_turn(self) -> dict:
        return self.post_action({"action": "end_turn"})

    def menu_select(self, option: str, seed: str | None = None) -> dict:
        a = {"action": "menu_select", "option": option}
        if seed:
            a["seed"] = seed
        return self.post_action(a)
