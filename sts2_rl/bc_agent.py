"""BC 推理 agent：用训练好的 BC 模型自动玩一整局 StS2。

和 LLM agent 的区别：决策不再问 LLM，而是加载 bc_best.pt，
对每个 (state_text, action_text) pair 打分，取 argmax（或按温度采样）。

主循环复用 StS2Agent 的结构（settle / mod_error / fallback / 循环检测），
只是 _decide 换成模型 forward。

CLI: uv run sts2-bc-play
"""

from __future__ import annotations

import torch

from .collector import RunCollector
from .env import StS2Env
from .legal_actions import derive_legal_actions
from .state_summary import describe_action, summarize_state


class BCAgent:
    def __init__(
        self,
        env: StS2Env,
        model_path: str = "data/models/bc_best.pt",
        collector: RunCollector | None = None,
        max_steps: int = 3000,
        character: str = "ironclad",
        seed: str | None = None,
        device: str = "auto",
        temperature: float = 0.0,
        verbose: bool = True,
    ):
        self.env = env
        self.collector = collector
        self.max_steps = max_steps
        self.character = character
        self.seed = seed
        self.temperature = temperature
        self.verbose = verbose
        self._provider_name = "bc"

        # 启动时就加载模型：加载失败直接报错，不浪费一次开局
        self._load_model(model_path, device)

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    @staticmethod
    def _short(text: str, n: int = 200) -> str:
        text = (text or "").replace("\n", " ").replace("\r", " ").strip()
        return text if len(text) <= n else text[: n - 1] + "…"

    def _load_model(self, model_path: str, device: str):
        from .bc.model import BCModel, TextTokenizer

        # 设备：auto 时试 CUDA，失败回退 CPU
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                try:
                    test = torch.tensor([1.0], device="cuda")
                    _ = (test * 2).cpu()
                except Exception as e:
                    print(f"[警告] CUDA 初始化失败，回退 CPU: {e}")
                    device = "cpu"
        self.device = torch.device(device)

        # weights_only=False：checkpoint 含 tokenizer dict + config，不是纯权重
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)

        # 重建 tokenizer
        tk_cfg = ckpt["tokenizer"]
        self.tokenizer = TextTokenizer(max_len=tk_cfg["max_len"])
        self.tokenizer.char2id = tk_cfg["char2id"]
        self.tokenizer._next_id = max(self.tokenizer.char2id.values()) + 1
        self.max_len = tk_cfg["max_len"]

        # 重建模型
        cfg = ckpt["config"]
        # token_emb.weight 的实际行数才是真正的 vocab_size——以权重形状为准。
        # 训练时 TextTokenizer 会动态扩张（encode_pair 遇新字符就加 id），导致保存时
        # config.vocab_size 偏大、与 model_state 里 token_emb 的实际行数不一致。
        # 用权重实际形状重建模型，保证 load_state_dict 严格匹配。
        real_vocab = ckpt["model_state"]["token_emb.weight"].shape[0]
        if real_vocab != cfg["vocab_size"]:
            self._log(f"[警告] config.vocab_size={cfg['vocab_size']} 与权重 token_emb 行数 "
                      f"{real_vocab} 不一致，以权重为准（训练时 tokenizer 动态扩张所致，无害）。")
        self.model = BCModel(
            vocab_size=real_vocab,
            hidden_dim=cfg["hidden_dim"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            max_len=cfg["max_len"],
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        n_params = sum(p.numel() for p in self.model.parameters())
        self._log("== BC agent ==")
        self._log(f"模型: {model_path}")
        if self.device.type == "cuda":
            self._log(f"设备: {self.device} ({torch.cuda.get_device_name(0)})")
        else:
            self._log(f"设备: {self.device}")
        self._log(f"参数量: {n_params:,} ({n_params/1e6:.2f}M)")
        self._log(f"词表大小: {self.tokenizer.vocab_size}")
        self._log(f"max_len: {self.max_len}")
        self._log(f"训练 val_acc: {ckpt.get('val_acc', '?')} (epoch {ckpt.get('epoch', '?')})")
        self._log(f"温度: {self.temperature} ({'argmax 确定性' if self.temperature == 0 else '采样'})")

    def _encode_actions(self, state: dict, legal: list) -> tuple[torch.Tensor, torch.Tensor]:
        """把 (state, legal_actions) 编码成模型输入 (1, n_actions, seq_len)。

        action_text 来源用 describe_action(a, state)，跟训练时 BCDataset 一致
        （render_legal_actions 内部也是调 describe_action，所以拆行和直接调是同一份文本）。
        """
        state_text = summarize_state(state)
        all_ids, all_mask = [], []
        for a in legal:
            action_text = describe_action(a, state)
            ids, mask = self.tokenizer.encode_pair(state_text, action_text, max_len=self.max_len)
            all_ids.append(ids)
            all_mask.append(mask)
        input_ids = torch.tensor([all_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.tensor([all_mask], dtype=torch.long, device=self.device)
        return input_ids, attention_mask

    def _decide(self, state: dict, legal: list) -> tuple[int, str, str]:
        """模型 forward 取 argmax（或按温度采样）。返回 (idx, rationale, reasoning)。

        reasoning 记录 top-3 候选的描述 + softmax 概率，便于看模型是否自信。
        失败回退：优先 end_turn，否则第一个。
        """
        if not legal:
            return 0, "bc:empty", ""
        try:
            input_ids, attention_mask = self._encode_actions(state, legal)
            with torch.no_grad():
                scores = self.model(input_ids, attention_mask)  # (1, n_actions)
            scores = scores.squeeze(0)  # (n_actions,)

            if self.temperature > 0:
                probs = torch.softmax(scores / self.temperature, dim=-1)
                idx = int(torch.multinomial(probs, 1).item())
            else:
                idx = int(scores.argmax(dim=-1).item())

            # reasoning: top-3 概率（无论采样还是 argmax 都算，看模型置信度）
            with torch.no_grad():
                probs = torch.softmax(scores, dim=-1)
            top_probs, top_idx = torch.topk(probs, min(3, len(legal)))
            parts = []
            for i, p in zip(top_idx.tolist(), top_probs.tolist()):
                parts.append(f"{describe_action(legal[i], state)}={p:.2f}")
            reasoning = " | ".join(parts)
            return idx, "bc:model", reasoning
        except Exception as e:  # noqa: BLE001
            for i, a in enumerate(legal):
                if a.get("action") == "end_turn":
                    return i, f"fallback(end_turn):{e}", ""
            return 0, f"fallback(first):{e}", ""

    def run(self) -> dict:
        env = self.env
        state = env.reset()[0]
        st = state.get("state_type")
        if st == "menu":
            self._log(f"[开局] 菜单 -> 启发式开始单机局 (角色={self.character}, seed={self.seed})")
            try:
                state = env.start_singleplayer(character=self.character, seed=self.seed)
                env._init_baselines()
            except Exception as e:  # noqa: BLE001
                self._log(f"[开局失败] {e}")
                if self.collector:
                    self.collector.finish(terminal_state=state.get("state_type", "menu"),
                                          victory=None, note=f"开局失败: {e}")
                return {"steps": 0, "terminal": state.get("state_type"), "victory": None}

        if self.collector:
            self.collector.record_start(state)

        step = 0
        terminal = state.get("state_type")
        victory = None
        last_reward = 0.0
        while step < self.max_steps:
            # 决策前重读一次最新 state（同 LLM agent）。crystal_sphere 进入瞬间存在
            # 过渡帧（tool=None / cells=[]），derive 出来只有 set_tool 会让 BC 选无效
            # 动作卡死。重读保证 derive 用最新 state。失败走 mod_error 路径。
            try:
                state = env.get_state()
            except Exception as e:  # noqa: BLE001
                self._log(f"[停止] 决策前重读状态失败（mod 可能崩溃）: {e}")
                terminal = "mod_error"
                break
            st = state.get("state_type")
            terminal = st
            if st == "game_over":
                msg = (state.get("message") or "").lower()
                victory = any(k in msg for k in ("victory", "won", " slain ", "defeated"))
                self._log(f"[终局] game_over — {'胜利' if victory else '失败'}: {state.get('message','')}")
                break
            legal = derive_legal_actions(state)
            if not legal:
                self._log(f"[停止] state_type={st} 无合法动作（可能在 overlay/unknown），需手动处理。")
                break

            idx, rationale, reasoning = self._decide(state, legal)
            action = legal[idx]
            self._log(f"[{step+1}] {st} -> {describe_action(action, state)} ({rationale})")
            if reasoning:
                self._log(f"     模型: {self._short(reasoning)}")

            obs, reward, terminated, _trunc, info = env.step(action)
            last_reward = reward
            if self.collector:
                self.collector.record_step(
                    state=state, legal_actions=legal, chosen_index=idx,
                    chosen_action=action, reward=reward, terminated=terminated,
                    provider=self._provider_name, rationale=rationale, reasoning=reasoning,
                )

            # 动作失败（mod 报错）：显示原因并停止，不静默重试
            if info.get("error"):
                err = info["error"]
                if "mod_error" in err:
                    self._log(f"[停止] {err}")
                    self._log("  -> mod 崩溃（HTTP 服务持续 500）。请重启游戏 + mod 后重试。"
                              "这通常不是 agent 的问题。")
                    terminal = "mod_error"
                else:
                    self._log(f"[动作失败] mod 返回错误: {err}")
                    terminal = f"action_error:{st}"
                break
            # 状态未推进（settle 超时）：可能是转场过慢或模型卡循环（argmax 连续选同一动作）
            if info.get("settled") is False and not terminated:
                self._log(f"[停止] 动作 {describe_action(action, state)} 后状态未推进"
                          f"（仍在 {info.get('state_type')}）。"
                          f"可能转场过慢（调大 --settle-timeout）或模型卡循环（试 --temperature 0.5）。")
                terminal = f"no_progress:{st}"
                break

            state = obs
            step += 1
            if terminated:
                st2 = state.get("state_type")
                terminal = st2
                msg = (state.get("message") or "").lower()
                victory = any(k in msg for k in ("victory", "won", " slain ", "defeated"))
                self._log(f"[终局] {terminal} — {'胜利' if victory else '失败'}")
                break

        summary = {"steps": step, "terminal": terminal, "victory": victory, "last_reward": last_reward}
        if self.collector:
            self.collector.finish(terminal_state=terminal, victory=victory, note=f"steps={step}")
            summary["data_path"] = str(self.collector.path)
            summary["summary_path"] = str(self.collector.summary_path)
        self._log(f"[完成] {step} 步，终态={terminal}，胜利={victory}")
        return summary
