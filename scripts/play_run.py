"""运行一整局 LLM agent（薄封装，逻辑在 sts2_rl.cli.play）。

用 uv 运行：
    uv run python scripts/play_run.py --provider claude --character ironclad
等价于：
    uv run sts2-play --provider claude --character ironclad
"""

from sts2_rl.cli import play

if __name__ == "__main__":
    play()
