"""Teacher-free online Self-Play Expert Iteration (ReST-EM + Exact-Fork DPO).

Fixes the exploration-vs-greedy mismatch observed in unfiltered T=0.60 PPO:
  - Uses duplicate-aware focused-fork sampling (`action_equiv_key`): confident frames
    (`p_group_max >= 0.65`) execute 100% greedy; only genuinely contested forks
    (`p_group_max < 0.65`, distinct tactics with `p_group >= 0.20`, Top-3) explore.
    Empirically keeps rollout win rate within ~1 pp of greedy (~52-56%) while flipping
    ~50-60% of greedy-losing A10 seeds into wins in 3 rollouts (zero teacher!).
  - Extracts two surgical, zero-negative-corruption signals per wave:
      1. Soft-target ReST-EM (`q = (1 - alpha) * p_anchor + alpha * one_hot(a_win)`)
         on post-divergence frames of winning split-seed trajectories (strongest weight
         on Greedy-LOST -> Fork-WON counterfactual flips) + pure KL anchor (`alpha=0`)
         on A10/A0 retention frames.
      2. Exact-state First-Divergence DPO (`o_k: a_win > a_lose`) ONLY on exact shared-
         prefix branching states where a winning and losing trajectory on the same seed
         first took distinct non-equivalent actions from the identical public observation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .combat_search import action_equiv_key
from .entity_student import EntityStudent, PublicPosition, collate_public, public_position
from .local_core import NORMAL_OUTCOMES


@dataclass
class FrameStep:
    position: PublicPosition
    action: int
    is_fork: bool
    in_combat: bool
    act: int
    floor: int


@dataclass
class SelfPlayRun:
    seed: str
    ascension: int
    rollout_idx: int
    is_greedy: bool
    outcome: str
    reason: str
    act: int
    floor: int
    decisions: int
    tape: list[int]
    steps: list[FrameStep]
    step_indices: list[int]  # global decision index (into `tape`) for each FrameStep


@dataclass
class RestSample:
    position: PublicPosition
    action: int
    alpha: float
    weight: float
    ascension: int
    kind: str  # "flip_fork", "flip_post", "win_fork", "a10_anchor", "a0_anchor", "a0_flip"


@dataclass
class DpoForkPair:
    position: PublicPosition
    a_win: int
    a_lose: int
    weight: float
    ascension: int


def sample_dedup_focused(
    obs_list: list,
    logits_cpu: torch.Tensor,
    *,
    is_greedy_list: list[bool],
    p_max_thresh: float,
    min_group_p: float,
    top_k: int,
    temp: float,
    gens: list[torch.Generator],
) -> tuple[list[int], list[bool], list[bool]]:
    """Select actions using standard argmax (greedy lane) or dedup focused-fork sampling.

    Returns `(chosen_actions, is_fork_flags, deviated_from_greedy_flags)`.
    """
    probs_raw = logits_cpu.softmax(dim=-1)
    actions: list[int] = []
    is_fork: list[bool] = []
    deviated: list[bool] = []

    for r, (obs, greedy_lane, gen) in enumerate(zip(obs_list, is_greedy_list, gens, strict=True)):
        n = int(obs.num_actions)
        lg = logits_cpu[r, :n]
        p = probs_raw[r, :n]

        # Standard greedy lane matches evaluation `argmax` exactly.
        greedy_a = int(lg.argmax().item())

        # Group equivalent public actions (identical card/potion/target copies).
        groups: dict[tuple, list[int]] = defaultdict(list)
        for a in range(n):
            groups[action_equiv_key(obs, a)].append(a)
        g_list = []
        for acts in groups.values():
            gp = float(p[acts].sum().item())
            rep = max(acts, key=lambda a: (float(lg[a].item()), -a))
            g_list.append((gp, rep, float(lg[rep].item())))
        g_list.sort(key=lambda x: (-x[0], -x[2], x[1]))
        top_gp, top_rep, _ = g_list[0]

        contested = (
            p_max_thresh > 0.0
            and len(g_list) > 1
            and top_gp < p_max_thresh
        )
        keep = [g for g in g_list[:top_k] if g[0] >= min_group_p or g[1] == top_rep] if contested else []
        fork_active = len(keep) > 1

        if greedy_lane or not fork_active:
            actions.append(greedy_a if greedy_lane else top_rep)
            is_fork.append(fork_active)
            deviated.append(False)
            continue

        gp_t = torch.tensor([g[0] for g in keep], dtype=torch.float32).clamp_min(1e-8)
        sub_p = (gp_t.log() / float(temp)).softmax(dim=-1)
        pick = int(torch.multinomial(sub_p, 1, generator=gen).item())
        chosen = keep[pick][1]
        actions.append(chosen)
        is_fork.append(True)
        deviated.append(chosen != top_rep)

    return actions, is_fork, deviated


@torch.inference_mode()
def rollout_selfplay_wave(
    engines,
    specs: list[tuple[str, int, int, bool]],
    policy: EntityStudent,
    *,
    p_max_thresh: float,
    min_group_p: float,
    top_k: int,
    temp: float,
    max_decisions: int,
    device: str | torch.device,
    rng_seed: int,
) -> tuple[list[SelfPlayRun], dict]:
    """Dynamically roll out `(seed, ascension, rollout_idx, is_greedy)` tuples."""
    from scripts import collect_a10_migration_corpus as col
    from scripts import study_entity_architecture as arch

    policy.eval()
    n_total = len(specs)
    results: list[SelfPlayRun | None] = [None] * n_total
    next_idx = 0

    lane_ep: dict[int, int] = {}
    lane_game: dict[int, object] = {}
    lane_tape: dict[int, list[int]] = {}
    lane_steps: dict[int, list[FrameStep]] = {}
    lane_step_idx: dict[int, list[int]] = {}
    lane_gen: dict[int, torch.Generator] = {}
    commands: dict[int, dict] = {}

    def _assign(lane: int) -> None:
        nonlocal next_idx
        if next_idx >= n_total:
            return
        ep_idx = next_idx
        next_idx += 1
        seed, asc, _ridx, _is_g = specs[ep_idx]
        lane_ep[lane] = ep_idx
        lane_game[lane] = arch.Game(seed)
        lane_tape[lane] = []
        lane_steps[lane] = []
        lane_step_idx[lane] = []
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(rng_seed) + ep_idx * 1009 + 31)
        lane_gen[lane] = gen
        commands[lane] = col.run_request(seed, asc)

    for lane in range(min(len(engines.envs), n_total)):
        _assign(lane)

    multi_n = 0
    fork_n = 0
    dev_n = 0
    explore_games = sum(1 for _s, _a, _r, is_g in specs if not is_g)

    while commands:
        replies = engines.call(commands)
        commands = {}
        live_lanes: list[int] = []
        live_obs: list = []
        score_lanes: list[int] = []
        score_obs: list = []
        score_pos: list[PublicPosition] = []
        score_greedy: list[bool] = []
        score_gens: list[torch.Generator] = []
        score_meta: list[tuple[bool, int, int]] = []
        chosen_map: dict[int, int] = {}

        for lane, (obs, error) in replies.items():
            ep_idx = lane_ep[lane]
            seed, asc, ridx, is_g = specs[ep_idx]
            game = lane_game[lane]
            status, reason = arch.outcome(obs, error, game.decisions, max_decisions)
            if game.decisions == 0 and status is not None:
                status, reason = "engine_failed", reason or "invalid reset"
            arch.set_frame(game, obs)
            if status is not None:
                ep_info = arch.episode(game, status, reason)
                results[ep_idx] = SelfPlayRun(
                    seed=seed,
                    ascension=asc,
                    rollout_idx=ridx,
                    is_greedy=is_g,
                    outcome=status,
                    reason=str(reason or ""),
                    act=int(ep_info["act"]),
                    floor=int(ep_info["floor"]),
                    decisions=int(ep_info["decisions"]),
                    tape=lane_tape[lane],
                    steps=lane_steps[lane] if status in NORMAL_OUTCOMES else [],
                    step_indices=lane_step_idx[lane] if status in NORMAL_OUTCOMES else [],
                )
                if status == "engine_failed":
                    engines.replace(lane)
                del lane_ep[lane], lane_game[lane], lane_tape[lane], lane_steps[lane], lane_step_idx[lane], lane_gen[lane]
                _assign(lane)
                continue

            arch.check_visible(obs)
            live_lanes.append(lane)
            live_obs.append(obs)
            if obs.num_actions == 1:
                chosen_map[lane] = 0
            else:
                score_lanes.append(lane)
                score_obs.append(obs)
                score_pos.append(public_position(obs))
                score_greedy.append(is_g)
                score_gens.append(lane_gen[lane])
                score_meta.append((bool(obs.in_combat), int(obs.act), int(obs.floor)))

        if score_pos:
            batch = tuple(t.to(device) for t in collate_public(score_pos))
            logits_cpu = policy(*batch).detach().cpu()
            chosen, forks, devs = sample_dedup_focused(
                score_obs,
                logits_cpu,
                is_greedy_list=score_greedy,
                p_max_thresh=p_max_thresh,
                min_group_p=min_group_p,
                top_k=top_k,
                temp=temp,
                gens=score_gens,
            )
            for lane, pos, a, fk, dv, is_g, (in_c, act, flr) in zip(
                score_lanes, score_pos, chosen, forks, devs, score_greedy, score_meta, strict=True
            ):
                chosen_map[lane] = a
                if not is_g:
                    multi_n += 1
                    if fk:
                        fork_n += 1
                    if dv:
                        dev_n += 1
                lane_steps[lane].append(FrameStep(pos, a, fk, in_c, act, flr))
                lane_step_idx[lane].append(len(lane_tape[lane]))

        for lane, obs in zip(live_lanes, live_obs, strict=True):
            a = chosen_map[lane]
            if not 0 <= a < obs.num_actions:
                raise ValueError(f"Illegal action {a} / {obs.num_actions}")
            lane_tape[lane].append(a)
            lane_game[lane].decisions += 1
            commands[lane] = dict(op="step", action=a)

    done = [r for r in results if r is not None]
    if len(done) != n_total:
        raise RuntimeError(f"Wave size mismatch: {len(done)} != {n_total}")
    meta = dict(
        explore_multi_frames=multi_n,
        explore_fork_frames=fork_n,
        explore_deviations=dev_n,
        fork_rate=fork_n / max(1, multi_n),
        dev_per_explore_game=dev_n / max(1, explore_games),
    )
    return done, meta


def _first_divergence(run_a: SelfPlayRun, run_b: SelfPlayRun) -> tuple[int, int, int] | None:
    """Return `(tape_idx, action_a, action_b)` of the first differing action, or None."""
    for idx, (aa, ab) in enumerate(zip(run_a.tape, run_b.tape)):
        if aa != ab:
            return idx, aa, ab
    return None


def _step_by_tape_index(run: SelfPlayRun, tape_idx: int) -> FrameStep | None:
    # `step_indices` is strictly sorted; binary search via bisect.
    import bisect
    pos = bisect.bisect_left(run.step_indices, tape_idx)
    if pos < len(run.step_indices) and run.step_indices[pos] == tape_idx:
        return run.steps[pos]
    return None


def extract_wave_dataset(
    runs: list[SelfPlayRun],
    *,
    alpha_flip_fork: float = 0.45,
    alpha_flip_post: float = 0.15,
    alpha_win_fork: float = 0.25,
    alpha_a0_flip: float = 0.40,
    post_stride: int = 3,
    a10_anchor_stride: int = 6,
    a0_anchor_stride: int = 2,
    anchor_weight_a10: float = 0.60,
    anchor_weight_a0: float = 1.00,
) -> tuple[list[RestSample], list[DpoForkPair], dict]:
    """Extract compact ReST-EM soft-target samples + exact first-divergence DPO pairs.

    Non-normal episodes (`truncated`, `engine_failed`) are strictly excluded.
    """
    rest_samples: list[RestSample] = []
    dpo_pairs: list[DpoForkPair] = []
    excluded = Counter()
    groups: dict[tuple[int, str], list[SelfPlayRun]] = defaultdict(list)

    for run in runs:
        if run.outcome not in NORMAL_OUTCOMES:
            excluded[run.outcome] += 1
            continue
        if not run.steps:
            continue
        groups[(run.ascension, run.seed)].append(run)

    stats_a10 = Counter()
    stats_a0 = Counter()
    kind_counts = Counter()

    for (asc, _seed), grp in groups.items():
        bucket = stats_a10 if asc >= 10 else stats_a0
        greedy_runs = [r for r in grp if r.is_greedy]
        explore_runs = [r for r in grp if not r.is_greedy]
        wins = [r for r in grp if r.outcome == "won"]
        losses = [r for r in grp if r.outcome == "lost"]

        bucket["seeds"] += 1
        bucket["total_runs"] += len(grp)
        bucket["total_wins"] += len(wins)
        if greedy_runs:
            bucket["greedy_runs"] += 1
            if greedy_runs[0].outcome == "won":
                bucket["greedy_wins"] += 1
        if explore_runs:
            bucket["explore_runs"] += len(explore_runs)
            bucket["explore_wins"] += sum(r.outcome == "won" for r in explore_runs)
        if wins:
            bucket["pass_at_k"] += 1
        if wins and losses:
            bucket["split_seeds"] += 1

        greedy_lost = bool(greedy_runs and greedy_runs[0].outcome == "lost")
        is_flip_seed = greedy_lost and bool(wins)
        if is_flip_seed:
            bucket["greedy_loss_flips"] += 1

        # 1. Exact-state first-divergence DPO pairs (identical public state `o_k`!).
        if wins and losses:
            seen_dpo: set[tuple[int, int, int]] = set()
            for rw in wins:
                for rl in losses:
                    div = _first_divergence(rw, rl)
                    if div is None:
                        continue
                    k_idx, aw, al = div
                    key = (k_idx, aw, al)
                    if key in seen_dpo:
                        continue
                    sw = _step_by_tape_index(rw, k_idx)
                    sl = _step_by_tape_index(rl, k_idx)
                    if sw is None or sl is None:
                        continue
                    # Strict exact-state verification: headers and legal candidates must match!
                    if (
                        not torch.equal(sw.position.header, sl.position.header)
                        or not torch.equal(sw.position.cand_ints, sl.position.cand_ints)
                    ):
                        continue
                    seen_dpo.add(key)
                    w_dpo = 1.5 if rl.is_greedy else 1.0
                    dpo_pairs.append(DpoForkPair(sw.position, aw, al, w_dpo, asc))
                    bucket["dpo_pairs"] += 1

        # 2. Positive ReST-EM soft-target samples on winning trajectories of split seeds.
        if wins and losses:
            for rw in wins:
                # Find earliest divergence against any losing run (prefer greedy loser if flip).
                losers_for_div = [greedy_runs[0]] if is_flip_seed else losses
                divs = [d[0] for rl in losers_for_div if (d := _first_divergence(rw, rl)) is not None]
                k_div = min(divs) if divs else 0
                for s_idx, (t_idx, st) in enumerate(zip(rw.step_indices, rw.steps, strict=True)):
                    if t_idx < k_div:
                        # Shared prefix with loser -> pure anchor only (no over-counting).
                        continue
                    if asc >= 10:
                        if is_flip_seed:
                            if st.is_fork:
                                rest_samples.append(RestSample(st.position, st.action, alpha_flip_fork, 1.5, asc, "flip_fork"))
                                kind_counts["flip_fork"] += 1
                            elif s_idx % post_stride == 0:
                                rest_samples.append(RestSample(st.position, st.action, alpha_flip_post, 0.75, asc, "flip_post"))
                                kind_counts["flip_post"] += 1
                        else:
                            if st.is_fork:
                                rest_samples.append(RestSample(st.position, st.action, alpha_win_fork, 1.0, asc, "win_fork"))
                                kind_counts["win_fork"] += 1
                    else:
                        if is_flip_seed and st.is_fork:
                            rest_samples.append(RestSample(st.position, st.action, alpha_a0_flip, 1.5, asc, "a0_flip"))
                            kind_counts["a0_flip"] += 1

        # 3. Pure KL anchor frames (`alpha = 0.0`) preserving global A10 & A0 mastery.
        anchor_stride = a10_anchor_stride if asc >= 10 else a0_anchor_stride
        anchor_w = anchor_weight_a10 if asc >= 10 else anchor_weight_a0
        anchor_kind = "a10_anchor" if asc >= 10 else "a0_anchor"
        # Use Rollout 0 (greedy) + 1 explore run for anchor diversity without bloat.
        anchor_runs = grp[:2] if asc >= 10 else grp
        for run in anchor_runs:
            for s_idx, st in enumerate(run.steps):
                if s_idx % anchor_stride == 0:
                    rest_samples.append(RestSample(st.position, st.action, 0.0, anchor_w, asc, anchor_kind))
                    kind_counts[anchor_kind] += 1

    def _rates(c: Counter) -> dict:
        out = dict(c)
        out["greedy_win_pp"] = 100.0 * c["greedy_wins"] / c["greedy_runs"] if c["greedy_runs"] else 0.0
        out["explore_win_pp"] = 100.0 * c["explore_wins"] / c["explore_runs"] if c["explore_runs"] else 0.0
        out["pass_at_k_pp"] = 100.0 * c["pass_at_k"] / c["seeds"] if c["seeds"] else 0.0
        g_losses = c["greedy_runs"] - c["greedy_wins"]
        out["flip_rate_pp"] = 100.0 * c["greedy_loss_flips"] / g_losses if g_losses else 0.0
        return out

    summary = dict(
        a10=_rates(stats_a10),
        a0=_rates(stats_a0),
        excluded=dict(excluded),
        rest_samples=len(rest_samples),
        dpo_pairs=len(dpo_pairs),
        kinds=dict(kind_counts),
    )
    return rest_samples, dpo_pairs, summary


def _micro_groups(positions: list[PublicPosition], indices: Iterable[int], *, max_items: int = 32, max_cells: int = 2_000_000):
    grp: list[int] = []
    longest = 0
    for idx in indices:
        length = len(positions[idx].tok_ints)
        prop = max(longest, length)
        if grp and (len(grp) >= max_items or (len(grp) + 1) * (prop ** 2) > max_cells):
            yield grp
            grp, longest = [], 0
        grp.append(idx)
        longest = max(longest, length)
    if grp:
        yield grp


def rest_dpo_update_epoch(
    policy: EntityStudent,
    prev_policy: EntityStudent,
    init_policy: EntityStudent,
    optimizer: torch.optim.Optimizer,
    rest_samples: list[RestSample],
    dpo_pairs: list[DpoForkPair],
    *,
    device: str | torch.device,
    epochs: int = 2,
    batch_size: int = 256,
    dpo_batch_size: int = 32,
    dpo_beta: float = 0.50,
    dpo_weight: float = 0.20,
    init_anchor_mix: float = 0.50,
    max_grad_norm: float = 0.5,
    rng_seed: int = 0,
) -> dict:
    """Update `policy` with soft-target ReST-EM + Exact-Fork DPO + dual KL anchor.

    Target per frame:
      p_anchor = init_anchor_mix * pi_init(o) + (1 - init_anchor_mix) * pi_prev(o)
      q_target = (1 - alpha) * p_anchor + alpha * one_hot(a_win)
    Minimizes weighted cross-entropy H(q_target, pi_theta) + dpo_weight * L_dpo.
    """
    if not rest_samples:
        raise ValueError("Empty ReST-EM sample buffer")

    all_pos = [s.position for s in rest_samples]
    dpo_pos = [d.position for d in dpo_pairs]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(rng_seed))

    policy.train()
    prev_policy.eval()
    init_policy.eval()

    rest_loss_sum, rest_w_sum = 0.0, 0.0
    kl_prev_sum, kl_init_sum, kl_n = 0.0, 0.0, 0
    kl_a0_sum, kl_a0_n = 0.0, 0
    dpo_loss_sum, dpo_acc_sum, dpo_n = 0.0, 0.0, 0
    grad_norm_sum, opt_steps = 0.0, 0
    dpo_cursor = 0
    dpo_perm = torch.randperm(len(dpo_pairs), generator=gen).tolist() if dpo_pairs else []

    for _ep in range(epochs):
        perm = torch.randperm(len(rest_samples), generator=gen).tolist()
        for start in range(0, len(perm), batch_size):
            mb = perm[start : start + batch_size]
            if not mb:
                continue
            optimizer.zero_grad(set_to_none=True)
            mb_w_total = sum(rest_samples[i].weight for i in mb)

            # 1. Micro-batched ReST-EM soft-target + KL anchor loss.
            for grp in _micro_groups(all_pos, mb):
                batch = tuple(t.to(device) for t in collate_public([all_pos[i] for i in grp]))
                legal = batch[-1]
                logits = policy(*batch)
                logp = logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
                with torch.no_grad():
                    prev_lp = prev_policy(*batch).masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
                    init_lp = init_policy(*batch).masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
                    prev_p = prev_lp.exp().masked_fill(~legal, 0.0)
                    init_p = init_lp.exp().masked_fill(~legal, 0.0)
                    p_anchor = init_anchor_mix * init_p + (1.0 - init_anchor_mix) * prev_p

                    alphas = torch.tensor([rest_samples[i].alpha for i in grp], dtype=torch.float32, device=device)
                    acts = torch.tensor([rest_samples[i].action for i in grp], dtype=torch.long, device=device)
                    weights = torch.tensor([rest_samples[i].weight for i in grp], dtype=torch.float32, device=device)
                    ascs = torch.tensor([rest_samples[i].ascension for i in grp], dtype=torch.int32, device=device)

                    one_hot_a = F.one_hot(acts, num_classes=logits.shape[-1]).to(torch.float32)
                    q_target = (1.0 - alphas[:, None]) * p_anchor + alphas[:, None] * one_hot_a
                    q_target = q_target.masked_fill(~legal, 0.0)

                safe_lp = logp.masked_fill(~legal, 0.0)
                ce_per_row = -(q_target * safe_lp).sum(dim=-1)
                grp_loss = (ce_per_row * weights).sum() / max(mb_w_total, 1e-8)
                if not torch.isfinite(grp_loss):
                    raise RuntimeError("Non-finite ReST-EM loss")
                grp_loss.backward()

                with torch.no_grad():
                    rest_loss_sum += float((ce_per_row * weights).sum().item())
                    rest_w_sum += float(weights.sum().item())
                    # Forward KL diagnostics: KL(prev || pol) and KL(init || pol).
                    kp = (prev_p * (prev_lp.masked_fill(~legal, 0.0) - safe_lp)).sum(dim=-1).clamp_min(0.0)
                    ki = (init_p * (init_lp.masked_fill(~legal, 0.0) - safe_lp)).sum(dim=-1).clamp_min(0.0)
                    kl_prev_sum += float(kp.sum().item())
                    kl_init_sum += float(ki.sum().item())
                    kl_n += len(grp)
                    m0 = ascs < 10
                    if m0.any():
                        kl_a0_sum += float(ki[m0].sum().item())
                        kl_a0_n += int(m0.sum().item())

            # 2. Exact-state First-Divergence DPO loss (when pairs exist).
            if dpo_pairs and dpo_weight > 0:
                if dpo_cursor + dpo_batch_size > len(dpo_perm):
                    dpo_perm = torch.randperm(len(dpo_pairs), generator=gen).tolist()
                    dpo_cursor = 0
                d_mb = dpo_perm[dpo_cursor : dpo_cursor + min(dpo_batch_size, len(dpo_perm))]
                dpo_cursor += len(d_mb)
                d_w_total = sum(dpo_pairs[i].weight for i in d_mb)
                for d_grp in _micro_groups(dpo_pos, d_mb):
                    batch = tuple(t.to(device) for t in collate_public([dpo_pos[i] for i in d_grp]))
                    legal = batch[-1]
                    logits = policy(*batch)
                    logp = logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
                    with torch.no_grad():
                        ref_lp = prev_policy(*batch).masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
                    aw = torch.tensor([dpo_pairs[i].a_win for i in d_grp], dtype=torch.long, device=device)
                    al = torch.tensor([dpo_pairs[i].a_lose for i in d_grp], dtype=torch.long, device=device)
                    dw = torch.tensor([dpo_pairs[i].weight for i in d_grp], dtype=torch.float32, device=device)
                    rows_idx = torch.arange(len(d_grp), device=device)
                    delta_pol = logp[rows_idx, aw] - logp[rows_idx, al]
                    delta_ref = ref_lp[rows_idx, aw] - ref_lp[rows_idx, al]
                    margin = dpo_beta * (delta_pol - delta_ref)
                    d_loss_vec = -F.logsigmoid(margin)
                    d_loss = dpo_weight * (d_loss_vec * dw).sum() / max(d_w_total, 1e-8)
                    if not torch.isfinite(d_loss):
                        raise RuntimeError("Non-finite Exact-Fork DPO loss")
                    d_loss.backward()
                    with torch.no_grad():
                        dpo_loss_sum += float(d_loss_vec.sum().item())
                        dpo_acc_sum += float((delta_pol > delta_ref).float().sum().item())
                        dpo_n += len(d_grp)

            gn = nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm, error_if_nonfinite=True)
            grad_norm_sum += float(gn.item())
            opt_steps += 1
            optimizer.step()

    return dict(
        rest_ce=rest_loss_sum / max(rest_w_sum, 1e-8),
        kl_prev=kl_prev_sum / max(1, kl_n),
        kl_init=kl_init_sum / max(1, kl_n),
        kl_init_a0=kl_a0_sum / max(1, kl_a0_n),
        dpo_loss=dpo_loss_sum / max(1, dpo_n) if dpo_n else 0.0,
        dpo_margin_acc=dpo_acc_sum / max(1, dpo_n) if dpo_n else 0.0,
        mean_grad_norm=grad_norm_sum / max(1, opt_steps),
        optimizer_steps=opt_steps,
    )
