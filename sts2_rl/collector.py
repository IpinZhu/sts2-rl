"""对局数据采集器：把每步转移写成 JSONL，供后续模仿学习。

每行一个 JSON：
    {step, state_type, run, state, legal_actions, chosen_index, chosen_action,
     reward, terminated, provider, rationale, reasoning}
run 目录：data/runs/{时间戳}_{provider}.jsonl
结束时写一个 *_summary.json 摘要。
"""

from __future__ import annotations

import json
import time
from pathlib import Path


class RunCollector:
    def __init__(self, out_dir: str = "data/runs", provider: str = "llm", seed: str | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        tag = f"{ts}_{provider}"
        if seed:
            tag += f"_seed{seed}"
        self.path = self.out_dir / f"{tag}.jsonl"
        self.summary_path = self.out_dir / f"{tag}_summary.json"
        self._fh = open(self.path, "w", encoding="utf-8")
        self.step = 0
        self.start_time = time.time()
        self.provider = provider
        self.seed = seed
        self.terminal_state: str | None = None
        self.victory: bool | None = None
        self._start_hp: int | None = None
        self._start_floor: int | None = None

    def record_start(self, state: dict):
        p = state.get("player") or {}
        self._start_hp = p.get("hp")
        r = state.get("run") or {}
        self._start_floor = r.get("floor")

    def record_step(self, *, state: dict, legal_actions: list, chosen_index: int | None,
                    chosen_action: dict | None, reward: float, terminated: bool,
                    provider: str = "", rationale: str = "", reasoning: str = ""):
        self.step += 1
        rec = {
            "step": self.step,
            "state_type": state.get("state_type"),
            "run": state.get("run"),
            "state": state,
            "legal_actions": legal_actions,
            "chosen_index": chosen_index,
            "chosen_action": chosen_action,
            "reward": reward,
            "terminated": terminated,
            "provider": provider or self.provider,
            "rationale": rationale,
            "reasoning": reasoning,
        }
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()

    def finish(self, *, terminal_state: str, victory: bool | None, note: str = ""):
        self.terminal_state = terminal_state
        self.victory = victory
        summary = {
            "path": str(self.path),
            "provider": self.provider,
            "seed": self.seed,
            "steps": self.step,
            "duration_sec": round(time.time() - self.start_time, 1),
            "terminal_state": terminal_state,
            "victory": victory,
            "start_hp": self._start_hp,
            "start_floor": self._start_floor,
            "note": note,
        }
        self._fh.close()
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not self._fh.closed:
            self._fh.close()
