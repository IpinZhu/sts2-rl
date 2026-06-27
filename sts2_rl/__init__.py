"""Slay the Spire 2 RL 客户端与环境封装。

通过 STS2MCP mod 的 localhost REST API 与游戏交互。
- client.StS2Client: 底层 HTTP（读状态 / 发动作）
- legal_actions.derive_legal_actions: 由状态推导合法动作
- env.StS2Env: gym 风格封装（reset/step/legal_actions/reward）
- cli.smoke / cli.state: 命令行入口（uv run sts2-smoke / sts2-state）
"""

from .client import StS2Client
from .env import StS2Env
from .legal_actions import derive_legal_actions

__all__ = ["StS2Client", "StS2Env", "derive_legal_actions"]
