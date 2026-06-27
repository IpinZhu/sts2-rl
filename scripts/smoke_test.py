"""冒烟测试脚本（薄封装，逻辑在 sts2_rl.cli）。

用 uv 运行：
    uv run python scripts/smoke_test.py
等价于：
    uv run sts2-smoke
"""

from sts2_rl.cli import smoke

if __name__ == "__main__":
    smoke()
