"""AR12: independent frozen AR11 replication and verified training-history diagnosis."""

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


AR11_SHA = "4ab51ca8dbcedd14ea4dac626bf67c20892827a4716d9db61ae44632f2390597"
FROZEN = {
    "L1": "88c8079f37d2d601a78562fbe694078824c863772e8da842fba58e04f825fdc5",
    "R1": "605eda6ab94efa6d288e1ecaa57530a0786b8c166063cb6cbd38b4593165eae1",
    "T1": "e7c38a999c5e6e40b0358825fbede2b1d9fdbbe092610c447823d2ed2f3868d7",
    "J1": "4b5fb01547a3b5202b8e6c9e968de1042a7daa99bca276e1877a10b1fc5fd133",
}
TRAINING = {
    "R1": dict(checkpoint_sha256=FROZEN["R1"], updates=12, parameters=387521,
               actor_updates=10, actor_optimizer_steps=1280, skipped_updates=0,
               interactions=199007, optimization_samples=98304, teacher_samples=0,
               outcomes={"won":166,"lost":218}),
    "T1": dict(checkpoint_sha256=FROZEN["T1"], updates=1280, parameters=387521,
               actor_optimizer_steps=1280, interactions=0, optimization_samples=0, teacher_samples=81920),
    "J1": dict(checkpoint_sha256=FROZEN["J1"], updates=12, parameters=387521,
               actor_updates=10, actor_optimizer_steps=1280, skipped_updates=0,
               interactions=201927, optimization_samples=98304, teacher_samples=81920,
               outcomes={"won":186,"lost":198}),
}
ARMS = {"ppo":"R1", "replay":"T1", "hybrid":"J1"}
COUNT = 2048
CONTRASTS = (("R1","J1"),("T1","J1"),("L1","J1"),("L1","R1"),("L1","T1"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def frozen_module(path):
    if digest(path)!=AR11_SHA:
        raise ValueError("AR11 driver differs")
    spec=importlib.util.spec_from_file_location("_frozen_ar11",path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def verify_report(report):
    expected=dict(status="complete",schema="entity-ar11-loss-comparison-v1",
                  primary_comparison="J1_minus_R1",primary_metric="whole_run_wins",
                  planned_seeds=512,eval_prefix="AR11E",baseline_source="ppo",
                  baseline_repeated_known_disagreements={"replay":0,"hybrid":0},training=TRAINING)
    if any(report.get(k)!=v for k,v in expected.items()):
        raise ValueError("AR11 comparison or training receipts differ")
    for arm,w,a2,a3 in (("L1",219,400,293),("R1",240,416,310),("T1",237,402,297),("J1",241,411,310)):
        r=report["evaluation"][arm]
        if (r["complete"],r["unknown"],r["outcomes"],r["act2"],r["act3"])!=(512,0,{"won":w,"lost":512-w},a2,a3):
            raise ValueError(f"AR11 outcome differs: {arm}")
    for name,g,l in (("J1_minus_R1",78,77),("J1_minus_T1",91,87),("J1_minus_L1",82,60),
                     ("R1_minus_L1",82,61),("T1_minus_L1",100,82)):
        r=report["comparisons"][name]["wins"]
        if tuple(r[k] for k in ("complete_pairs","unknown_pairs","gained","lost"))!=(512,0,g,l):
            raise ValueError(f"AR11 paired outcome differs: {name}")


def online_history(history,arm):
    expected=TRAINING[arm]
    if len(history)!=12 or arm not in ("R1","J1"):
        raise ValueError("AR11 online history length/arm differs")
    totals,sums=Counter(),Counter()
    compact=[]
    for i,row in enumerate(history):
        seeds=[f"AR11PT{j:06X}" for j in range(i*32,(i+1)*32)]
        runs=row["runs"]
        outcomes=Counter(r["outcome"] for r in runs)
        kind="critic-only" if i<2 else "actor-critic"
        teacher=(arm=="J1" and i>=2)
        if (row["update"]!=i+1 or row["kind"]!=kind or [r["seed"] for r in runs]!=seeds
                or dict(outcomes)!=row["outcomes"] or outcomes["won"]+outcomes["lost"]!=32
                or (i>=2 and not (outcomes["won"] and outcomes["lost"]))
                or row["decisions"]!=sum(r["decisions"] for r in runs)
                or row["optimization_samples"]!=8192 or not 0<row["available_decisions"]<=row["decisions"]
                or not 0<row["unique_optimization_samples"]<=min(8192,row["available_decisions"])
                or (row["available_decisions"]>=8192 and row["unique_optimization_samples"]!=8192)):
            raise ValueError(f"AR11 inconsistent update {arm}/{i+1}")
        metrics=row["metrics"]
        fields=("policy_loss","value_loss","entropy","anchor_kl","approx_kl","clip_fraction")
        ce=metrics["teacher_ce"]
        if (any(not math.isfinite(metrics[k]) for k in fields) or metrics["optimizer_steps"]!=128
                or metrics["teacher_samples"]!=(8192 if teacher else 0)
                or (teacher and (ce is None or not math.isfinite(ce) or ce<0))
                or (not teacher and ce is not None)):
            raise ValueError(f"AR11 inconsistent training metrics {arm}/{i+1}")
        totals.update(outcomes)
        for k in ("decisions","available_decisions","optimization_samples","unique_optimization_samples"):
            sums[k]+=row[k]
        sums["actor_optimizer_steps"]+=metrics["optimizer_steps"] if i>=2 else 0
        sums["teacher_samples"]+=metrics["teacher_samples"]
        compact.append(dict(update=i+1,kind=kind,won=outcomes["won"],lost=outcomes["lost"],
                            decisions=row["decisions"],available_decisions=row["available_decisions"],
                            optimization_samples=row["optimization_samples"],
                            unique_optimization_samples=row["unique_optimization_samples"],**metrics))
    if (dict(totals)!=expected["outcomes"] or sums["decisions"]!=expected["interactions"]
            or any(sums[k]!=expected[k] for k in ("optimization_samples","actor_optimizer_steps","teacher_samples"))):
        raise ValueError(f"AR11 history totals differ: {arm}")
    return dict(updates=compact,totals=dict(sums),warmup_wins=sum(r["won"] for r in compact[:2]),
                actor_phase_wins=sum(r["won"] for r in compact[2:]),
                first_half_wins=sum(r["won"] for r in compact[:6]),last_half_wins=sum(r["won"] for r in compact[6:]),
                final_anchor_kl=compact[-1]["anchor_kl"],max_anchor_kl=max(r["anchor_kl"] for r in compact),
                mean_actor_approx_kl=sum(r["approx_kl"] for r in compact[2:])/10,
                mean_actor_clip_fraction=sum(r["clip_fraction"] for r in compact[2:])/10,
                mean_actor_teacher_ce=sum(r["teacher_ce"] for r in compact[2:])/10 if arm=="J1" else None)


def replay_history(history):
    if len(history)!=TRAINING["T1"]["actor_optimizer_steps"]:
        raise ValueError("AR11 replay history length differs")
    for i,r in enumerate(history):
        if r["step"]!=i+1 or not math.isfinite(r["teacher_ce"]) or r["teacher_ce"]<0:
            raise ValueError("AR11 replay history differs")
    blocks=[]
    for i in range(0,len(history),128):
        chunk=history[i:i+128]
        blocks.append(dict(first_step=i+1,last_step=i+128,teacher_ce=sum(r["teacher_ce"] for r in chunk)/128,
                           teacher_samples=128*64))
    if sum(b["teacher_samples"] for b in blocks)!=TRAINING["T1"]["teacher_samples"]:
        raise ValueError("AR11 replay sample budget differs")
    return dict(blocks=blocks,mean_teacher_ce=sum(r["teacher_ce"] for r in history)/len(history))


def training_pairs(r1,j1):
    """Descriptive only: policies change over training, not a frozen test."""
    counts=[]
    for a,b in zip(r1,j1,strict=True):
        pairs=Counter()
        for r,j in zip(a["runs"],b["runs"],strict=True):
            if r["seed"]!=j["seed"]:
                raise ValueError("AR11 training pair seed mismatch")
            pairs[(r["outcome"],j["outcome"])]+=1
        counts.append(dict(update=a["update"],gained=pairs[("lost","won")],lost=pairs[("won","lost")],
                           both_win=pairs[("won","won")],both_lose=pairs[("lost","lost")]))
    return dict(scope="descriptive evolving sampled policies, not held-out inference",
                updates=counts,warmup_known_disagreements=sum(r["gained"]+r["lost"] for r in counts[:2]),
                actor_phase_gained=sum(r["gained"] for r in counts[2:]),
                actor_phase_lost=sum(r["lost"] for r in counts[2:]))


def verify_seeds(ar11,original,ar3,dataset):
    ar11.verify_seeds(original,ar3)
    new={f"AR12E{i:06X}" for i in range(COUNT)}
    old=set(original["train_seeds"]+original["validation_seeds"]+ar3["new_train_seeds"])
    old.update(dataset["old_train_seeds"]+dataset["new_train_seeds"]+dataset["validation_seeds"])
    # All generated historical groups in AR11.verify_seeds use prefixes AR1..AR11, not AR12E.
    if new&old:
        raise ValueError("AR12 holdout seed collision")


def paired_ci(comparisons):
    """Approximate unadjusted 95% paired normal intervals on complete pairs only."""
    result={}
    for name,row in comparisons.items():
        r=row["wins"]
        n,g,l=r["complete_pairs"],r["gained"],r["lost"]
        if n<2 or g+l==0:
            result[name]=None
            continue
        mean=(g-l)/n
        se=math.sqrt(max(0.,(g+l-n*mean**2)/(n-1)/n))
        result[name]=[100*(mean-1.96*se),100*(mean+1.96*se)]
    return result


def load_sources(args,vocab):
    roots=dict(ppo=args.ppo_source,replay=args.replay_source,hybrid=args.hybrid_source)
    ar11=frozen_module(args.ppo_source.parent/f"driver-{AR11_SHA}.py")
    for root in (args.corpus_source,args.replay_source,args.hybrid_source,args.ar11_compare):
        if digest(root.parent/f"driver-{AR11_SHA}.py")!=AR11_SHA:
            raise ValueError("AR11 source driver differs")
    driver,_,ar9,initial,original,provenance=ar11.load_sources(args,vocab)
    dataset,_,corpus=ar11.load_shared(args,driver,original,provenance,vocab,False)
    verify_seeds(ar11,original,read(args.dagger_source/"dataset.json"),dataset)
    report=read(args.ar11_compare/"summary.json")
    verify_report(report)
    seeds=[f"AR11E{i:06X}" for i in range(512)]
    models={"L1":initial}
    evaluated,baselines,histories,raw,sources={},{},{},{},{}
    for mode,root in roots.items():
        arm=ARMS[mode]
        plan,summary=read(root/"manifest.json"),read(root/"summary.json")
        if (plan!=ar11.arm_plan(mode,provenance,vocab,corpus) or summary["plan"]!=plan or summary["status"]!="complete"
                or summary["training"][arm]!=TRAINING[arm] or read(root/f"{arm}-fit.json")!=TRAINING[arm]):
            raise ValueError(f"AR11 {arm} source mismatch")
        model,ck=driver.load_entity(root/f"{arm}.pt",arm,vocab,FROZEN[arm])
        train=set() if mode=="replay" else ar11.seed_group("AR11PT",384)
        if mode!="ppo":train|=set(dataset["old_train_seeds"]+dataset["new_train_seeds"])
        if (ck["updates"]!=TRAINING[arm]["updates"] or ck["init_sha256"]!=FROZEN["L1"]
                or ck["training_plan_sha256"]!=canonical(plan) or set(ck["train_seeds"])!=train
                or ck["validation_seeds"]!=([] if mode=="ppo" else dataset["validation_seeds"])):
            raise ValueError(f"AR11 checkpoint metadata differs: {arm}")
        history=read(root/"training-history.json")["updates"]
        latest=torch.load(root/"latest.pt",map_location="cpu",weights_only=True)
        if latest["plan"]!=plan or latest["updates"]!=ck["updates"] or latest["history"]!=history:
            raise ValueError(f"AR11 final training state differs: {arm}")
        prefix="" if mode=="replay" else "policy."
        if any(not torch.equal(t,latest["model"][prefix+k]) for k,t in ck["state"].items()):
            raise ValueError(f"AR11 actor export differs: {arm}")
        del latest,ck
        raw[arm]=history
        histories[arm]=replay_history(history) if mode=="replay" else online_history(history,arm)
        baselines[mode],evaluated[arm]=ar9.eval_rows(root,"L1",seeds),ar9.eval_rows(root,arm,seeds)
        e,c=driver.summarize({"L1":baselines[mode],arm:evaluated[arm]},seeds,(("L1",arm),))
        if e!=summary["evaluation"] or c!=summary["comparisons"]:
            raise ValueError(f"AR11 per-arm saved runs differ: {arm}")
        models[arm]=model
        sources[mode]=dict(manifest_sha256=canonical(plan),summary_sha256=digest(root/"summary.json"),
                           history_sha256=digest(root/"training-history.json"))
    evaluated["L1"]=baselines["ppo"]
    disagreements={mode:sum(a["outcome"]!=b["outcome"] for a,b in zip(baselines["ppo"],other,strict=True)
                            if a["outcome"] in ("won","lost") and b["outcome"] in ("won","lost"))
                   for mode,other in baselines.items() if mode!="ppo"}
    e,c=driver.summarize(evaluated,seeds,CONTRASTS)
    if (report["evaluation"]!=e or report["comparisons"]!=c
            or report["baseline_repeated_known_disagreements"]!=disagreements):
        raise ValueError("AR11 paired report differs from saved runs")
    histories["training_pairs_J1_minus_R1"]=training_pairs(raw["R1"],raw["J1"])
    histories["AR11_approx_95ci_pp"]=paired_ci(c)
    return driver,models,dict(provenance,ar11_driver_sha256=AR11_SHA,ar11_corpus=corpus,ar11=sources,
                              ar11_comparison_sha256=digest(args.ar11_compare/"summary.json")),histories


def main():
    p=ArgumentParser(description=__doc__)
    prior=("source","dagger-source","replication-source","ar5-source","ar6-source","ar7-dagger","ar7-ppo",
           "ar8-confirm","ar8-diagnose","low-source","high-source","ar9-compare","ar10-source",
           "corpus-source","ppo-source","replay-source","hybrid-source","ar11-compare")
    for k in (*prior,"payload","upstream","game-bin","dotnet","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--max-hours",type=float,default=6)
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours<0:p.error("Invalid time budget")
    for k in (*prior,"payload","upstream","game-bin","dotnet"):
        name=k.replace("-","_");setattr(args,name,getattr(args,name).resolve(strict=True))
    args.out=args.out.resolve()
    if any(args.out==r.parent or r.parent in args.out.parents or args.out in r.parents
           for r in (getattr(args,k.replace("-","_")) for k in prior)):
        p.error("AR12 cannot overwrite source experiments")
    args.prefix,args.eval_count="AR4",2048
    args.student_device=args.teacher_device="cuda"
    args.envs,args.engine_timeout,args.combat_stride=4,45,3
    args.teacher=args.payload/"ironclad_ema_v24782.pt";args.init=args.payload/"student-00000016.pt"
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
    print("AR12 verified AR11 training history:",flush=True)
    print(json.dumps(histories,indent=2,allow_nan=False),flush=True)
    torch.zeros(1,device="cuda");torch.cuda.synchronize()
    if args.preflight:return
    args.prefix,args.eval_count="AR12",COUNT
    args.deadline=monotonic()+3600*args.max_hours if args.max_hours else None
    plan=dict(schema="entity-ar12-frozen-loss-confirm-v1",driver_sha256=digest(Path(__file__)),
              source_provenance=provenance,checkpoints=FROZEN,vocabulary_sha256=vocab,
              audit="source_qualified_not_new_mutation_test",evaluation="greedy",eval_prefix="AR12E",
              planned_seeds=COUNT,envs=args.envs,engine_timeout=args.engine_timeout,
              primary_comparison="J1_minus_R1",primary_metric="whole_run_wins")
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        ar11=sys.modules["_frozen_ar11"]
        ar11.checked_write(args.out/"manifest.json",plan,write_json)
        ar11.checked_write(args.out/"ar11-history.json",histories,write_json)
        progress=args.out/"progress.json"
        try:
            e,c=driver.evaluate(args,models,CONTRASTS)
            result=dict(status="complete",plan=plan,evaluation=e,comparisons=c,
                        approx_complete_pair_95ci_pp=paired_ci(c),ar11_history=histories,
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
