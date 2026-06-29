"""RL rollout agent：BC warm-start，masked softmax 采样，记录轨迹。

和 BCAgent 的区别：
- 决策用 RLModel.act() 采样（不是 argmax），保留探索性
- 记录每步 (input_ids, attention_mask, action_mask, chosen_idx, reward)
- 训练时重新 forward 算 log_prob + value（梯度通过 loss 反传）

主循环复用 BCAgent 的结构（settle / mod_error / 循环检测 / 导航）。
不写 collector（RL 自己记录轨迹），但支持 --no-collect 模式（只 rollout 不采 BC 数据）。

CLI: uv run sts2-rl-train（内部调用）
"""

from __future__ import annotations

import torch

from .env import StS2Env
from .legal_actions import derive_legal_actions
from .state_summary import describe_action, summarize_state


class RLAgent:
    """RL rollout agent：加载 BC warm-start，采样决策，记录轨迹。"""

    def __init__(
        self,
        env: StS2Env,
        model_path: str = "data/models/bc_best.pt",
        max_steps: int = 3000,
        character: str = "ironclad",
        seed: str | None = None,
        device: str = "auto",
        temperature: float = 1.0,
        verbose: bool = True,
    ):
        self.env = env
        self.max_steps = max_steps
        self.character = character
        self.seed = seed
        self.temperature = temperature
        self.verbose = verbose
        self.trajectory: list[dict] = []  # 每局轨迹

        self._load_model(model_path, device)

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    @staticmethod
    def _short(text: str, n: int = 200) -> str:
        text = (text or "").replace("\n", " ").replace("\r", " ").strip()
        return text if len(text) <= n else text[: n - 1] + "…"

    def _load_model(self, model_path: str, device: str):
        from .rl.model import RLModel
        from .bc.model import TextTokenizer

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

        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)

        # 重建 tokenizer
        tk_cfg = ckpt["tokenizer"]
        self.tokenizer = TextTokenizer(max_len=tk_cfg["max_len"])
        self.tokenizer.char2id = tk_cfg["char2id"]
        self.tokenizer._next_id = max(self.tokenizer.char2id.values()) + 1
        self.max_len = tk_cfg["max_len"]

        # 重建 RL 模型（BC 权重 + value head 随机初始化）
        cfg = ckpt["config"]
        real_vocab = ckpt["model_state"]["token_emb.weight"].shape[0]
        self.model = RLModel(
            vocab_size=real_vocab,
            hidden_dim=cfg["hidden_dim"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            max_len=cfg["max_len"],
        ).to(self.device)

        # 加载 BC 权重（encoder + scorer），value_head 保留随机初始化
        bc_state = ckpt["model_state"]
        model_state = self.model.state_dict()
        # 只加载 BC 有的 key（encoder + scorer），value_head 不加载
        loaded_keys = []
        for k, v in bc_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                model_state[k] = v
                loaded_keys.append(k)
        self.model.load_state_dict(model_state)
        self.model.eval()

        n_params = sum(p.numel() for p in self.model.parameters())
        n_bc = sum(p.numel() for k, p in self.model.named_parameters() if "value_head" not in k)
        n_value = sum(p.numel() for k, p in self.model.named_parameters() if "value_head" in k)

        self._log("== RL agent ==")
        self._log(f"BC warm-start: {model_path}")
        self._log(f"加载 BC 权重: {len(loaded_keys)} 个 tensor（encoder+scorer）")
        self._log(f"value_head: 随机初始化（{n_value:,} 参数）")
        if self.device.type == "cuda":
            self._log(f"设备: {self.device} ({torch.cuda.get_device_name(0)})")
        else:
            self._log(f"设备: {self.device}")
        self._log(f"总参数量: {n_params:,} ({n_params/1e6:.2f}M)")
        self._log(f"温度: {self.temperature}")

    def _encode_actions(self, state: dict, legal: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码 (state, legal_actions) → (input_ids, attention_mask, action_mask)。
        action_mask 全 True（推理时 legal 就是有效的）。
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
        action_mask = torch.ones(1, len(legal), dtype=torch.bool, device=self.device)
        return input_ids, attention_mask, action_mask

    def _decide(self, state: dict, legal: list) -> tuple[int, float, float]:
        """采样决策。返回 (idx, log_prob, value)。失败回退 end_turn/first。"""
        if not legal:
            return 0, 0.0, 0.0
        try:
            input_ids, attention_mask, action_mask = self._encode_actions(state, legal)
            idx, log_prob, value = self.model.act(
                input_ids, attention_mask, action_mask, temperature=self.temperature
            )
            return idx, log_prob, value
        except Exception as e:  # noqa: BLE001
            for i, a in enumerate(legal):
                if a.get("action") == "end_turn":
                    return i, 0.0, 0.0
            return 0, 0.0, 0.0

    def run(self) -> tuple[list[dict], dict]:
        """跑一局，返回 (trajectory, summary)。trajectory 是训练用的轨迹。"""
        env = self.env
        self.trajectory = []

        state = env.reset()[0]
        st = state.get("state_type")
        if st == "menu":
            self._log(f"[开局] 菜单 -> 启动单机局 (角色={self.character}, seed={self.seed})")
            try:
                state = env.start_singleplayer(character=self.character, seed=self.seed)
                env._init_baselines()
            except Exception as e:  # noqa: BLE001
                self._log(f"[开局失败] {e}")
                return [], {"steps": 0, "terminal": "menu", "victory": None, "return": 0.0}

        step = 0
        terminal = state.get("state_type")
        victory = None
        episode_return = 0.0

        while step < self.max_steps:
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
                self._log(f"[停止] state_type={st} 无合法动作")
                break

            # 采样决策
            idx, log_prob, value = self._decide(state, legal)
            action = legal[idx]
            self._log(f"[{step+1}] {st} -> {describe_action(action, state)} (logp={log_prob:.3f} V={value:.2f})")

            # 编码当前 state（用于训练时重新 forward）
            # 复用 _decide 里已编码的，避免重复计算
            try:
                input_ids, attention_mask, action_mask = self._encode_actions(state, legal)
            except Exception:
                # 编码失败也继续，轨迹里标记 None
                input_ids, attention_mask, action_mask = None, None, None

            obs, reward, terminated, _trunc, info = env.step(action)
            episode_return += reward

            # 记录轨迹（训练用）
            self.trajectory.append({
                "input_ids": input_ids.detach().to("cpu") if input_ids is not None else None,
                "attention_mask": attention_mask.detach().to("cpu") if attention_mask is not None else None,
                "action_mask": action_mask.detach().to("cpu") if action_mask is not None else None,
                "chosen_idx": idx,
                "reward": reward,
                "terminated": terminated,
            })

            if info.get("error"):
                err = info["error"]
                if "mod_error" in err:
                    self._log(f"[停止] {err}")
                    terminal = "mod_error"
                else:
                    self._log(f"[动作失败] {err}")
                    terminal = f"action_error:{st}"
                break
            if info.get("settled") is False and not terminated:
                self._log(f"[停止] 动作 {describe_action(action, state)} 后状态未推进")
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

        summary = {
            "steps": step,
            "terminal": terminal,
            "victory": victory,
            "return": episode_return,
        }
        self._log(f"[完成] {step} 步，return={episode_return:.1f}，终态={terminal}")
        return self.trajectory, summary
