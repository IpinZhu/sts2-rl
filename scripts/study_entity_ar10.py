"""AR10: frozen D0/L1/H1 replication and verified AR9 training-history diagnosis."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import torch


AR9_SHA = "407bd2beec2fd2d862e6f2620b6b5051cddafa25e391e93331ab4470889055fd"
FROZEN = {
    "D0": "214e3e5212ad21cc031434cf902f23993dc2e2bc189d1f96db5dd1b121c72fe4",
    "L1": "88c8079f37d2d601a78562fbe694078824c863772e8da842fba58e04f825fdc5",
    "H1": "f8dd55f3387f4501664117c973aa402ff2ec032f10e19fcd1e0550a10ad96593",
}
TRAINING = {
    "L1": dict(checkpoint_sha256=FROZEN["L1"], updates=12, actor_updates=10, skipped_updates=0,
               parameters=387521, interactions=201974, available_decisions=184144,
               optimization_samples=98304, unique_optimization_samples=98304, outcomes={"lost":209,"won":175}),
    "H1": dict(checkpoint_sha256=FROZEN["H1"], updates=12, actor_updates=10, skipped_updates=0,
               parameters=387521, interactions=173520, available_decisions=155411,
               optimization_samples=98304, unique_optimization_samples=98304, outcomes={"lost":306,"won":78}),
}
COUNT = 2048
CONTRASTS = (("H1","L1"),("D0","L1"),("D0","H1"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def frozen_module(path):
    if digest(path)!=AR9_SHA:
        raise ValueError("AR9 driver differs")
    spec=importlib.util.spec_from_file_location("_frozen_ar9",path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def verify_report(report):
    expected=dict(status="complete",schema="entity-ar9-paired-comparison-v1",
                  primary_comparison="L1_minus_H1",primary_metric="whole_run_wins",
                  planned_seeds=512,eval_prefix="AR9PE",baseline_source="low",
                  baseline_repeated_known_disagreements=0,training=TRAINING)
    if any(report.get(k)!=v for k,v in expected.items()):
        raise ValueError("AR9 comparison or training receipts differ")
    for arm,w,a2,a3 in (("D0",243,417,318),("L1",245,415,320),("H1",226,423,310)):
        row=report["evaluation"][arm]
        if (row["complete"],row["unknown"],row["outcomes"]["won"],row["outcomes"]["lost"],row["act2"],row["act3"])!=(512,0,w,512-w,a2,a3):
            raise ValueError(f"AR9 outcome differs: {arm}")
    for name,g,l in (("L1_minus_H1",89,70),("L1_minus_D0",86,84),("H1_minus_D0",66,83)):
        row=report["comparisons"][name]["wins"]
        if tuple(row[k] for k in ("complete_pairs","unknown_pairs","gained","lost"))!=(512,0,g,l):
            raise ValueError(f"AR9 paired outcome differs: {name}")


def history_summary(history,arm):
    expected=TRAINING[arm]
    if len(history)!=12:
        raise ValueError("AR9 history length differs")
    totals=Counter()
    sums=Counter()
    compact=[]
    for i,row in enumerate(history):
        seeds=[f"AR9PT{j:06X}" for j in range(i*32,(i+1)*32)]
        runs=row["runs"]
        outcomes=Counter(r["outcome"] for r in runs)
        kind="critic-only" if i<2 else "actor-critic"
        if (row["update"]!=i+1 or row["kind"]!=kind or [r["seed"] for r in runs]!=seeds
                or dict(outcomes)!=row["outcomes"] or outcomes["won"]+outcomes["lost"]!=32
                or row["decisions"]!=sum(r["decisions"] for r in runs)
                or row["optimization_samples"]!=8192 or row["unique_optimization_samples"]!=8192
                or not 8192<=row["available_decisions"]<=row["decisions"]):
            raise ValueError(f"AR9 inconsistent update {arm}/{i+1}")
        metrics=row["metrics"]
        fields=("policy_loss","value_loss","entropy","anchor_kl","approx_kl","clip_fraction")
        if any(not math.isfinite(metrics[k]) for k in fields):
            raise ValueError("AR9 nonfinite metrics")
        totals.update(outcomes)
        for k in ("decisions","available_decisions","optimization_samples","unique_optimization_samples"):
            sums[k]+=row[k]
        compact.append(dict(update=i+1,kind=kind,won=outcomes["won"],lost=outcomes["lost"],
                           decisions=row["decisions"],available_decisions=row["available_decisions"],**metrics))
    if (dict(totals)!=expected["outcomes"] or sums["decisions"]!=expected["interactions"]
            or any(sums[k]!=expected[k] for k in ("available_decisions","optimization_samples","unique_optimization_samples"))):
        raise ValueError("AR9 history totals differ")
    return dict(updates=compact,warmup_wins=sum(r["won"] for r in compact[:2]),
                actor_phase_wins=sum(r["won"] for r in compact[2:]),
                first_half_wins=sum(r["won"] for r in compact[:6]),last_half_wins=sum(r["won"] for r in compact[6:]),
                winless_updates=sum(r["won"]==0 for r in compact),
                final_anchor_kl=compact[-1]["anchor_kl"],max_anchor_kl=max(r["anchor_kl"] for r in compact),
                mean_actor_approx_kl=sum(r["approx_kl"] for r in compact[2:])/10,
                mean_actor_clip_fraction=sum(r["clip_fraction"] for r in compact[2:])/10)


def verify_seeds(original,ar3):
    groups=[original["train_seeds"],original["validation_seeds"],ar3["new_train_seeds"]]
    groups += [[f"{p}{i:06X}" for i in range(n)] for p,n in (
        ("AR1E",256),("AR2E",2048),("AR3A",4),("AR3Q",8),("AR3VS",32),("AR3E",512),
        ("AR4E",2048),("AR5S",128),("AR5VS",32),("AR5E",512),("AR6E",2048),
        ("AR7S",128),("AR7VS",32),("AR7E",512),("AR7PT",256),("AR7PE",512),("AR7PQ",1),
        ("AR8E",2048),("AR8TE",256),("AR9PT",384),("AR9PE",512),("AR9PQ",1),("AR10E",COUNT))]
    seen=set()
    for group in groups:
        if len(set(group))!=len(group) or seen.intersection(group):
            raise ValueError("AR10 seed collision")
        seen.update(group)


def load_sources(args,vocab):
    ar9=frozen_module(args.low_source.parent/f"driver-{AR9_SHA}.py")
    if digest(args.high_source.parent/f"driver-{AR9_SHA}.py")!=AR9_SHA:
        raise ValueError("AR9 high driver differs")
    driver,_,initial,provenance=ar9.load_sources(args,vocab)
    verify_seeds(read(args.source/"dataset.json"),read(args.dagger_source/"dataset.json"))
    report=read(args.ar9_compare/"summary.json")
    verify_report(report)
    seeds=[f"AR9PE{i:06X}" for i in range(512)]
    training_seeds={f"AR9PT{i:06X}" for i in range(384)}
    models={"D0":initial}
    evaluated,baseline,histories,sources={},{},{},{}
    for mode,root,arm in (("low",args.low_source,"L1"),("high",args.high_source,"H1")):
        plan,summary=read(root/"manifest.json"),read(root/"summary.json")
        if (plan!=ar9.make_plan(mode,provenance,vocab) or summary["plan"]!=plan or summary["status"]!="complete"
                or summary["training"][arm]!=TRAINING[arm] or read(root/f"{arm}-fit.json")!=TRAINING[arm]):
            raise ValueError(f"AR9 {arm} source mismatch")
        model,ck=driver.load_entity(root/f"{arm}.pt",arm,vocab,FROZEN[arm])
        if (ck["updates"]!=12 or ck["init_sha256"]!=FROZEN["D0"] or ck["training_plan_sha256"]!=canonical(plan)
                or set(ck["train_seeds"])!=training_seeds or ck["validation_seeds"]):
            raise ValueError("AR9 checkpoint metadata differs")
        history=read(root/"training-history.json")["updates"]
        latest=torch.load(root/"latest.pt",map_location="cpu",weights_only=True)
        if latest["plan"]!=plan or latest["updates"]!=12 or latest["history"]!=history:
            raise ValueError("AR9 final training state differs")
        if any(not torch.equal(t,latest["model"]["policy."+k]) for k,t in ck["state"].items()):
            raise ValueError("AR9 actor export differs")
        histories[arm]=history_summary(history,arm)
        baseline[mode],evaluated[arm]=ar9.eval_rows(root,"D0",seeds),ar9.eval_rows(root,arm,seeds)
        e,c=driver.summarize({"D0":baseline[mode],arm:evaluated[arm]},seeds,(("D0",arm),))
        if e!=summary["evaluation"] or c!=summary["comparisons"]:
            raise ValueError("AR9 per-arm summary differs")
        models[arm]=model
        sources[mode]=dict(manifest_sha256=canonical(plan),summary_sha256=digest(root/"summary.json"),
                           history_sha256=digest(root/"training-history.json"))
    if any(a["outcome"]!=b["outcome"] for a,b in zip(baseline["low"],baseline["high"],strict=True)
           if a["outcome"] in ("won","lost") and b["outcome"] in ("won","lost")):
        raise ValueError("AR9 repeated known baseline differs")
    evaluated["D0"]=baseline["low"]
    e,c=driver.summarize(evaluated,seeds,CONTRASTS)
    if report["evaluation"]!=e or report["comparisons"]!=c:
        raise ValueError("AR9 paired report differs from saved runs")
    return driver,models,dict(provenance,ar9_driver_sha256=AR9_SHA,ar9=sources,
                              ar9_comparison_sha256=digest(args.ar9_compare/"summary.json")),histories


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("source","dagger-source","replication-source","ar5-source","ar6-source","ar7-dagger","ar7-ppo",
              "ar8-confirm","ar8-diagnose","low-source","high-source","ar9-compare","payload","upstream",
              "game-bin","dotnet","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--max-hours",type=float,default=6)
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours<0:
        p.error("Invalid time budget")
    keys=("source","dagger_source","replication_source","ar5_source","ar6_source","ar7_dagger","ar7_ppo",
          "ar8_confirm","ar8_diagnose","low_source","high_source","ar9_compare","payload","upstream","game_bin","dotnet")
    for k in keys:
        setattr(args,k,getattr(args,k).resolve(strict=True))
    args.out=args.out.resolve()
    if any(args.out==getattr(args,k).parent or getattr(args,k).parent in args.out.parents for k in keys[:-4]):
        p.error("AR10 cannot overwrite its source experiments")
    args.prefix,args.eval_count="AR4",2048
    args.student_device="cuda"
    args.envs,args.engine_timeout,args.combat_stride=4,45,3
    args.teacher=args.payload/"ironclad_ema_v24782.pt"
    args.init=args.payload/"student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip()!="v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin),ALPHADEFECT_DOTNET=str(args.dotnet),TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0]=[str(args.upstream/"python"),str(args.upstream/"tools"),str(args.payload)]
    from sts2_rl.student import vocabulary_hash
    from scripts.study_teacher_guidance import BudgetElapsed
    from scripts.train_alphadefect_ppo import run_lock,write_json
    torch.set_num_threads(2)
    vocab=vocabulary_hash(args.upstream/"engine/catalog/vocab.txt")
    driver,models,provenance,histories=load_sources(args,vocab)
    print("AR10 verified AR9 history:",flush=True)
    print(json.dumps(histories,indent=2,allow_nan=False),flush=True)
    torch.zeros(1,device="cuda");torch.cuda.synchronize()
    if args.preflight:return
    args.prefix,args.eval_count="AR10",COUNT
    args.deadline=monotonic()+args.max_hours*3600 if args.max_hours else None
    plan=dict(schema="entity-ar10-frozen-ppo-confirm-v1",driver_sha256=digest(Path(__file__)),
              source_provenance=provenance,checkpoints=FROZEN,vocabulary_sha256=vocab,
              audit="source_qualified_not_new_mutation_test",evaluation="greedy",eval_prefix="AR10E",
              planned_seeds=COUNT,envs=args.envs,engine_timeout=args.engine_timeout,
              primary_comparison="L1_minus_H1",primary_metric="whole_run_wins")
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        manifest=args.out/"manifest.json"
        if manifest.exists() and read(manifest)!=plan:
            raise ValueError("AR10 manifest changed")
        if not manifest.exists():write_json(manifest,plan)
        write_json(args.out/"ar9-history.json",histories)
        progress=args.out/"progress.json"
        try:
            e,c=driver.evaluate(args,models,CONTRASTS)
            result=dict(status="complete",plan=plan,evaluation=e,comparisons=c,ar9_history=histories,
                        primary_comparison=plan["primary_comparison"],primary_metric=plan["primary_metric"],
                        eval_prefix=plan["eval_prefix"],planned_seeds=COUNT)
            write_json(args.out/"summary.json",result)
            write_json(progress,dict(status="complete"))
            print(json.dumps(result,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="paused"))
            print("Budget reached; resume same manifest.",flush=True)
        except BaseException:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="failed"))
            raise


if __name__=="__main__":
    main()
