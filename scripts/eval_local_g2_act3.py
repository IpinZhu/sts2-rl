"""Exploratory G2-to-Mixed switch in Act 3 only, paired with the LGSE frozen G2."""

from pathlib import Path

import torch

from scripts import confirm_local_g2 as confirm
from scripts import eval_local_g2 as base
from scripts import local_g2_replay_data as source
from scripts import study_entity_architecture as arch
from scripts import train_local_g2_act2 as pilot
from scripts.study_entity_followup import assert_disjoint, canonical_hash, load_entity, summarize


ROOT = base.local.RUNS / "local-g2-v115-act3-switch-v1"
ARM = "MixedAct3"


class ThirdActPolicy(arch.EntityStudent):
    def __init__(self, g2, mixed):
        super().__init__("attention", width=g2.width, layers=g2.layers)
        self.load_state_dict(g2.state_dict(), strict=True)
        self.mixed = mixed
        self.requires_grad_(False)

    def forward(self, header, *inputs):
        fixed = super().forward(header, *inputs)
        mask = header[:, 6] == 2
        if not mask.any():
            return fixed
        return torch.where(mask[:, None], self.mixed(header, *inputs), fixed)


def prepare():
    args, g2, ck, info = base.prepare(ROOT, pilot.PREFIX, pilot.COUNT)
    args.envs = info["envs"] = pilot.ENVS
    if arch.digest(confirm.PREVIOUS) != confirm.PREVIOUS_SHA:
        raise ValueError("Changed source experiment")
    digest = arch.read(confirm.PREVIOUS)["training"]["Mixed"]["checkpoint_sha256"]
    mixed, export = load_entity(source.ROOT / "Mixed/Mixed.pt", "Mixed", info["vocab_sha256"], digest)
    confirm.check_split({"G2": ck, "Mixed": export}, arch.read(base.SOURCE / "dataset.json"), pilot.HOLDOUT)
    assert_disjoint(pilot.HOLDOUT, pilot.TRAIN, confirm.SEEDS)
    baseline = arch.read(pilot.ROOT / "G2/manifest.json")
    if baseline["arm"] != "G2" or any(baseline[k] != v for k, v in info.items()):
        raise ValueError("G2 comparison is from a different runtime or seed group")
    plan = dict(info, schema="exploratory-mixed-act3-v1", baseline=canonical_hash(baseline),
                mixed=digest, switch="act3_only", study=arch.digest(Path(__file__)))
    return args, ThirdActPolicy(g2, mixed).eval(), plan


def collect_rows(folder, arm):
    return [row for i in range(0, pilot.COUNT, pilot.ENVS)
            for row in arch.read(folder / f"eval-{arm}/{i:06d}.json")["runs"]]


def main():
    args, model, plan = prepare()
    with source.running(ROOT):
        base.bind(ROOT, plan)
        if (ROOT / "summary.json").exists():
            candidate = collect_rows(ROOT, ARM)
        else:
            arch.progress(args, "eval-" + ARM, 0, pilot.COUNT)
            candidate = arch.evaluate_cohort(args, ARM, None, model.to(args.student_device))
            if candidate != collect_rows(ROOT, ARM):
                raise ValueError("Unexpected switch records")
        control = pilot.ROOT / "G2"
        if not (control / "summary.json").exists():
            arch.write_json(ROOT / "progress.json", dict(status="waiting-for-G2"))
            print("Awaiting LGSE G2. Repeat the command to finalize.")
            return
        baseline = collect_rows(control, "G2")
        if pilot.report_for("G2", baseline, None) != arch.read(control / "summary.json"):
            raise ValueError("Changed baseline")
        stats, comparisons = summarize({"G2": baseline, ARM: candidate}, pilot.HOLDOUT, [("G2", ARM)])
        for test in comparisons[ARM + "_minus_G2"].values():
            test["approx_ci95_pp"] = confirm.interval(test)
        early = [x["seed"] for x, y in zip(baseline, candidate, strict=True)
                 if x["outcome"] in arch.NORMAL and y["outcome"] in arch.NORMAL
                 and min(x["act"], y["act"]) < 2 and x != y]
        report = dict(status="complete", plan=plan, evaluation=stats, comparisons=comparisons,
                      pre_act3_result_mismatches=early, rows_sha256=canonical_hash(candidate))
        out = ROOT / "summary.json"
        if out.exists() and arch.read(out) != report:
            raise ValueError("Changed switch results")
        arch.write_json(out, report)
        arch.write_json(ROOT / "progress.json", dict(status="complete"))
        print(stats, comparisons, len(early))


if __name__ == "__main__":
    main()
