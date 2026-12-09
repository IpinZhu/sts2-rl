"""AR9 matched-temperature PPO, initialized from frozen AR8 D0."""

from argparse import ArgumentParser
from collections import Counter
from copy import copy, deepcopy
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import torch
from torch.distributions import Categorical


AR8_SHA = "ffebc93d3276230c1918a03eaaf5513f1ee57e4122876f169cb2d436fbfbcdd0"
AR8_PLANS = {"confirm": "3cc63855cbfeec2001904aa3a0b30d088983b51a2c71106bc754231f46993295",
             "diagnose": "798fb3ecb9da8e30eb7a244b296ed5b9f99250c274555188c396d1918f3c30f2"}
D0_SHA = "214e3e5212ad21cc031434cf902f23993dc2e2bc189d1f96db5dd1b121c72fe4"
ARMS = {"low": ("L1", 0.2), "high": ("H1", 0.7)}
COMMON = dict(updates=12, runs_per_update=32, critic_warmup_updates=2, epochs=1,
              minibatch=64, samples_per_update=8192, learning_rate=1e-5, value_learning_rate=3e-4,
              clip=0.1, entropy_weight=0.001, anchor_kl_weight=0.5, advantage_min_std=0.1,
              max_gradient_norm=0.5, gamma=1.0, target="complete_episode_win",
              minimum_complete_runs=28, max_decisions=6000,
              homogeneous_outcome_rule="skip_post_warmup_update",
              sampling_budget="uniform_without_replacement_or_with_replacement_if_short")
EVAL = 512


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def frozen_module(path):
    if digest(path) != AR8_SHA:
        raise ValueError("AR8 driver digest differs")
    spec = importlib.util.spec_from_file_location("_frozen_ar8", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def config(mode):
    return dict(COMMON, temperature=ARMS[mode][1])


def verify_ar8(mode, plan, report, provenance):
    if (canonical(plan) != AR8_PLANS[mode] or report["plan"] != plan or report["status"] != "complete"
            or plan["mode"] != mode or plan["driver_sha256"] != AR8_SHA
            or plan["source_provenance"] != provenance or plan["checkpoints"]["D0"] != D0_SHA):
        raise ValueError(f"AR8 {mode} manifest differs")
    expected = (("C1",798,2048,0),("D0",993,2047,1),("D1",958,2047,1),("P1",672,2047,1)) if mode=="confirm" else (
        ("C1_greedy",92,256,0),("C1_T020",102,256,0),("C1_T035",78,256,0),
        ("C1_T050",56,256,0),("C1_T070",29,256,0),("P1_greedy",87,256,0),("P1_T070",38,256,0))
    for arm,w,c,u in expected:
        r=report["evaluation"][arm]
        if (r["outcomes"]["won"],r["complete"],r["unknown"]) != (w,c,u):
            raise ValueError(f"AR8 {mode} outcome differs: {arm}")
    contrasts = (("D1_minus_D0",2046,2,325,361),("D1_minus_C1",2047,1,429,269),
                 ("D0_minus_C1",2047,1,446,250),("P1_minus_C1",2047,1,266,391)) if mode=="confirm" else (
        ("C1_T020_minus_C1_greedy",256,0,52,42),("C1_T070_minus_C1_greedy",256,0,9,72),
        ("P1_T070_minus_C1_T070",256,0,30,21))
    for name,c,u,g,l in contrasts:
        r=report["comparisons"][name]["wins"]
        if tuple(r[k] for k in ("complete_pairs","unknown_pairs","gained","lost")) != (c,u,g,l):
            raise ValueError(f"AR8 paired outcome differs: {name}")


def verify_seeds(original, ar3):
    groups=[original["train_seeds"], original["validation_seeds"], ar3["new_train_seeds"]]
    groups += [[f"{p}{i:06X}" for i in range(n)] for p,n in (
        ("AR1E",256),("AR2E",2048),("AR3A",4),("AR3Q",8),("AR3VS",32),("AR3E",512),
        ("AR4E",2048),("AR5S",128),("AR5VS",32),("AR5E",512),("AR6E",2048),
        ("AR7S",128),("AR7VS",32),("AR7E",512),("AR7PT",256),("AR7PE",512),("AR7PQ",1),
        ("AR8E",2048),("AR8TE",256),("AR9PT",COMMON["updates"]*COMMON["runs_per_update"]),
        ("AR9PE",EVAL),("AR9PQ",1))]
    seen=set()
    for group in groups:
        if len(set(group)) != len(group) or seen.intersection(group):
            raise ValueError("AR9 seed collision")
        seen.update(group)


def load_sources(args,vocab):
    ar8=frozen_module(args.ar8_confirm.parent/f"driver-{AR8_SHA}.py")
    if digest(args.ar8_diagnose.parent/f"driver-{AR8_SHA}.py") != AR8_SHA:
        raise ValueError("AR8 diagnosis driver differs")
    driver,models,provenance,history=ar8.load_sources(args,vocab)
    sources={}
    for mode,root in (("confirm",args.ar8_confirm),("diagnose",args.ar8_diagnose)):
        plan,report=read(root/"manifest.json"),read(root/"summary.json")
        verify_ar8(mode,plan,report,provenance)
        if mode=="diagnose" and report["ar7_ppo_history"] != history:
            raise ValueError("AR8 diagnosis history differs")
        sources[mode]=dict(manifest_sha256=canonical(plan),summary_sha256=digest(root/"summary.json"))
    verify_seeds(read(args.source/"dataset.json"),read(args.dagger_source/"dataset.json"))
    # AR8's loader imports the byte-verified AR7 module under this name.
    ar7=sys.modules["_frozen_ar7"]
    return driver,ar7,models["D0"],dict(provenance,ar8=sources)


def sample_budget(samples, count, update):
    if not samples or count < 1:
        raise ValueError("No actor-critic data")
    g=torch.Generator().manual_seed(20261210+update)
    ids=(torch.randperm(len(samples),generator=g)[:count] if len(samples)>=count
         else torch.randint(len(samples),(count,),generator=g)).tolist()
    return [samples[i] for i in ids],len(set(ids))


def update_kind(n,outcomes,cfg):
    if n < cfg["critic_warmup_updates"]:
        return "critic-only"
    if not outcomes["won"] or not outcomes["lost"]:
        return "skipped-homogeneous"
    return "actor-critic"


def make_plan(mode,provenance,vocab):
    return dict(schema="entity-ar9-matched-temperature-ppo-v1",mode=mode,
                driver_sha256=digest(Path(__file__)),source_provenance=provenance,
                init=D0_SHA,arm=ARMS[mode][0],vocabulary_sha256=vocab,protocol=config(mode),
                train_prefix="AR9PT",eval_prefix="AR9PE",planned_seeds=EVAL,evaluation="greedy",
                envs=4,engine_timeout=45,audit="source_qualified_not_new_mutation_test",
                primary_comparison="L1_minus_H1",primary_metric="whole_run_wins")


def smoke(args,ar7,initial,cfg):
    from scripts.train_alphadefect_ppo import Engines, request, outcome
    from scripts.study_teacher_guidance import check_visible
    from sts2_rl.entity_student import public_position
    a=copy(args);a.out=args.out/"preflight";a.out.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.student_device)
    reference=deepcopy(initial).to(device).eval().requires_grad_(False)
    model=ar7.EntityActorCritic(deepcopy(initial)).to(device).eval()
    sample=None
    with Engines(a,"smoke",1) as engines:
        obs,error=engines.call({0:request("AR9PQ000000")})[0]
        for i in range(32):
            status,reason=outcome(obs,error,i,6000)
            if status is not None: raise RuntimeError(f"AR9 smoke failed: {status} {reason}")
            check_visible(obs)
            action=0
            if obs.num_actions>1:
                sample=ar7.Sample(public_position(obs),0,0.,0.)
                batch=ar7.batch_positions([sample],device)
                with torch.no_grad():
                    logits,value=model(*batch)
                    torch.testing.assert_close(logits,reference(*batch),atol=1e-5,rtol=1e-5)
                    dist=Categorical(logits=logits/cfg["temperature"])
                    choice=dist.sample()
                    sample.action=action=choice.item()
                    sample.logp=dist.log_prob(choice).item()
                    sample.value=value.item()
            obs,error=engines.call({0:dict(op="step",action=action)})[0]
            if error is not None or obs.stuck: raise RuntimeError("Invalid smoke transition")
            if not obs.done: check_visible(obs)
            if sample is not None: break
    if sample is None: raise RuntimeError("No smoke decision")
    win=copy(sample);win.target=1.
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    testcfg=dict(cfg,epochs=1,minibatch=2)
    ar7.ppo_update(model,reference,opt,[sample,win],testcfg,warmup=True)
    ar7.ppo_update(model,reference,opt,[sample,win],testcfg)
    print("AR9 engine, actor identity and discarded backward smoke passed.",flush=True)


def run_arm(args,driver,ar7,initial,vocab,plan):
    from scripts.train_alphadefect_ppo import Engines, write_json
    from scripts.study_teacher_guidance import check_budget, progress
    from sts2_rl.entity_student import RAW_SCHEMA
    cfg=plan["protocol"]
    arm=plan["arm"]
    device=torch.device(args.student_device)
    torch.manual_seed(20261210)
    reference=deepcopy(initial).to(device).eval().requires_grad_(False)
    model=ar7.EntityActorCritic(deepcopy(initial)).to(device)
    optimizer=torch.optim.AdamW([dict(params=model.policy.parameters(),lr=cfg["learning_rate"]),
                                dict(params=model.value.parameters(),lr=cfg["value_learning_rate"])])
    latest=args.out/"latest.pt"
    n,history=0,[]
    if latest.exists():
        ck=torch.load(latest,map_location=device,weights_only=True)
        if ck["plan"]!=plan or not 0<=ck["updates"]<=cfg["updates"]:
            raise ValueError("AR9 resume provenance differs")
        model.load_state_dict(ck["model"],strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        n,history=ck["updates"],ck["history"]
        if len(history)!=n: raise ValueError("AR9 history differs")
    with Engines(args,"ppo-training",args.envs) as engines:
        while n<cfg["updates"]:
            check_budget(args)
            progress(args,"ppo-fit",n,cfg["updates"])
            torch.manual_seed(20261210+n)
            start=n*cfg["runs_per_update"]
            seeds=[f"AR9PT{i:06X}" for i in range(start,start+cfg["runs_per_update"])]
            rows,samples=[],[]
            for offset in range(0,len(seeds),args.envs):
                part,batch=ar7.collect_episodes(engines,seeds[offset:offset+args.envs],model,args,cfg)
                rows.extend(part);samples.extend(batch)
            if [r["seed"] for r in rows]!=seeds: raise ValueError("AR9 train seed mismatch")
            outcomes=Counter(r["outcome"] for r in rows)
            if outcomes["won"]+outcomes["lost"]<cfg["minimum_complete_runs"]:
                raise RuntimeError("Too many unknown results; no update")
            kind=update_kind(n,outcomes,cfg)
            metrics,used,unique=None,0,0
            if kind!="skipped-homogeneous":
                selected,unique=sample_budget(samples,cfg["samples_per_update"],n)
                torch.manual_seed(20261400+n)
                metrics=ar7.ppo_update(model,reference,optimizer,selected,cfg,warmup=kind=="critic-only",
                                       budget=lambda:check_budget(args))
                used=len(selected)
                del selected
            n+=1
            row=dict(update=n,kind=kind,outcomes=dict(outcomes),decisions=sum(r["decisions"] for r in rows),
                     available_decisions=len(samples),optimization_samples=used,unique_optimization_samples=unique,
                     metrics=metrics,runs=rows)
            history.append(row)
            driver.save_pt(latest,dict(plan=plan,updates=n,model=model.state_dict(),
                                      optimizer=optimizer.state_dict(),history=history))
            write_json(args.out/"training-history.json",dict(updates=history))
            progress(args,"ppo-fit",n,cfg["updates"])
            print(f"{arm} {n}/{cfg['updates']} {kind}: wins={outcomes['won']}/{len(rows)}, "
                  f"samples={used}, KL={None if metrics is None else metrics['anchor_kl']}",flush=True)
            del samples
    path,receipt=args.out/f"{arm}.pt",args.out/f"{arm}-fit.json"
    if receipt.exists():
        result=read(receipt)
        if digest(path)!=result["checkpoint_sha256"] or result["updates"]!=n:
            raise ValueError("AR9 export differs")
    else:
        driver.save_pt(path,dict(schema=RAW_SCHEMA,arm=arm,vocab_sha256=vocab,architecture="attention",
            width=64,layers=2,updates=n,init_sha256=D0_SHA,training_plan_sha256=canonical(plan),
            state={k:v.detach().cpu() for k,v in model.policy.state_dict().items()},
            train_seeds=[f"AR9PT{i:06X}" for i in range(cfg["updates"]*cfg["runs_per_update"])],validation_seeds=[]))
        result=dict(checkpoint_sha256=digest(path),updates=n,actor_updates=sum(r["kind"]=="actor-critic" for r in history),
                    skipped_updates=sum(r["kind"]=="skipped-homogeneous" for r in history),
                    parameters=sum(p.numel() for p in model.policy.parameters()),
                    interactions=sum(r["decisions"] for r in history),
                    available_decisions=sum(r["available_decisions"] for r in history),
                    optimization_samples=sum(r["optimization_samples"] for r in history),
                    unique_optimization_samples=sum(r["unique_optimization_samples"] for r in history),
                    outcomes=dict(sum((Counter(r["outcomes"]) for r in history),Counter())))
        write_json(receipt,result)
    del model,reference,optimizer
    torch.cuda.empty_cache()
    policy,_=driver.load_entity(path,arm,vocab,result["checkpoint_sha256"])
    return policy,result


def eval_rows(root,arm,seeds):
    rows=[]
    for offset in range(0,len(seeds),4):
        batch=read(root/("eval-"+arm)/f"{offset:06d}.json")["runs"]
        if [r["seed"] for r in batch]!=seeds[offset:offset+4]:
            raise ValueError("AR9 evaluation seed mismatch")
        rows.extend(batch)
    return rows


def compare(args,driver,provenance,vocab):
    seeds=[f"AR9PE{i:06X}" for i in range(EVAL)]
    evaluated,training,base={}, {}, {}
    for mode,root in (("low",args.low_source),("high",args.high_source)):
        arm=ARMS[mode][0]
        expected=make_plan(mode,provenance,vocab)
        plan,report=read(root/"manifest.json"),read(root/"summary.json")
        if plan!=expected or report["plan"]!=plan or report["status"]!="complete":
            raise ValueError(f"AR9 {mode} incomplete or mismatched")
        result=report["training"][arm]
        if (digest(root/f"{arm}.pt")!=result["checkpoint_sha256"] or result["updates"]!=COMMON["updates"]
                or read(root/f"{arm}-fit.json")!=result):
            raise ValueError("AR9 arm checkpoint mismatch")
        base[mode],evaluated[arm]=eval_rows(root,"D0",seeds),eval_rows(root,arm,seeds)
        e,c=driver.summarize({"D0":base[mode],arm:evaluated[arm]},seeds,(("D0",arm),))
        if e!=report["evaluation"] or c!=report["comparisons"]:
            raise ValueError("AR9 arm summary does not match saved runs")
        training[arm]=result
    evaluated["D0"]=base["low"]  # predeclared common baseline
    disagreements=sum(a["outcome"]!=b["outcome"] for a,b in zip(base["low"],base["high"],strict=True)
                      if a["outcome"] in ("won","lost") and b["outcome"] in ("won","lost"))
    e,c=driver.summarize(evaluated,seeds,(("H1","L1"),("D0","L1"),("D0","H1")))
    report=dict(status="complete",schema="entity-ar9-paired-comparison-v1",primary_comparison="L1_minus_H1",
                primary_metric="whole_run_wins",planned_seeds=EVAL,eval_prefix="AR9PE",
                baseline_source="low",baseline_repeated_known_disagreements=disagreements,
                training=training,evaluation=e,comparisons=c)
    from scripts.train_alphadefect_ppo import write_json
    args.out.mkdir(parents=True,exist_ok=True)
    write_json(args.out/"summary.json",report)
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("low","high","compare"),required=True)
    for k in ("source","dagger-source","replication-source","ar5-source","ar6-source",
              "ar7-dagger","ar7-ppo","ar8-confirm","ar8-diagnose","low-source","high-source",
              "payload","upstream","game-bin","dotnet","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--max-hours",type=float,default=6)
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours<0: p.error("Invalid time budget")
    for k in ("source","dagger_source","replication_source","ar5_source","ar6_source","ar7_dagger","ar7_ppo",
              "ar8_confirm","ar8_diagnose","payload","upstream","game_bin","dotnet"):
        setattr(args,k,getattr(args,k).resolve(strict=True))
    for k in ("out","low_source","high_source"):
        setattr(args,k,getattr(args,k).resolve())
    prior=(args.source,args.dagger_source,args.replication_source,args.ar5_source,args.ar6_source,
           args.ar7_dagger,args.ar7_ppo,args.ar8_confirm,args.ar8_diagnose)
    if any(args.out==root.parent or root.parent in args.out.parents for root in prior):
        p.error("AR9 cannot overwrite source experiments")
    if args.mode=="compare" and any(args.out==root or root.parent in args.out.parents for root in
                                    (args.low_source,args.high_source)):
        p.error("Comparison output cannot overwrite AR9 arms")
    args.prefix,args.eval_count="AR4",2048
    args.envs,args.engine_timeout,args.combat_stride=4,45,3
    args.student_device="cuda"
    args.teacher=args.payload/"ironclad_ema_v24782.pt"
    args.init=args.payload/"student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip()!="v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin),ALPHADEFECT_DOTNET=str(args.dotnet),TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0]=[str(args.upstream/"python"),str(args.upstream/"tools"),str(args.payload)]
    from sts2_rl.student import vocabulary_hash
    from scripts.study_teacher_guidance import BudgetElapsed
    from scripts.train_alphadefect_ppo import write_json,run_lock
    torch.set_num_threads(2)
    vocab=vocabulary_hash(args.upstream/"engine/catalog/vocab.txt")
    driver,ar7,initial,provenance=load_sources(args,vocab)
    if args.mode=="compare":
        compare(args,driver,provenance,vocab)
        return
    plan=make_plan(args.mode,provenance,vocab)
    torch.zeros(1,device="cuda");torch.cuda.synchronize()
    smoke(args,ar7,initial,plan["protocol"])
    print("AR9 source and CUDA verification passed.",flush=True)
    if args.preflight: return
    args.prefix,args.eval_count="AR9P",EVAL
    args.deadline=monotonic()+args.max_hours*3600 if args.max_hours else None
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        manifest=args.out/"manifest.json"
        if manifest.exists() and read(manifest)!=plan: raise ValueError("AR9 manifest changed")
        if not manifest.exists():write_json(manifest,plan)
        progress=args.out/"progress.json"
        arm=plan["arm"]
        try:
            model,result=run_arm(args,driver,ar7,initial,vocab,plan)
            evaluation,comparisons=driver.evaluate(args,{"D0":initial,arm:model},(("D0",arm),))
            result=dict(status="complete",plan=plan,training={arm:result},evaluation=evaluation,
                        comparisons=comparisons,eval_prefix="AR9PE",planned_seeds=EVAL)
            write_json(args.out/"summary.json",result)
            write_json(progress,dict(status="complete"))
            print(json.dumps(result,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="paused"))
            print("Budget reached; incomplete PPO update discarded. Resume same command.",flush=True)
        except BaseException:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="failed"))
            raise


if __name__=="__main__":
    main()
