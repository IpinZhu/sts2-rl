"""AR11: shared public teacher corpus, matched PPO/replay/hybrid from frozen L1."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F


AR10_SHA = "0877c54ab6cd16599d1aef113f2a11e5f920124388a0ea2555e2522cf67e2992"
L1_SHA = "88c8079f37d2d601a78562fbe694078824c863772e8da842fba58e04f825fdc5"
ARMS = {"ppo":"R1", "replay":"T1", "hybrid":"J1"}
COLLECT, VALIDATE, EVAL = 128, 32, 512
CFG = dict(updates=12, runs_per_update=32, critic_warmup_updates=2, epochs=1,
           minibatch=64, samples_per_update=8192, learning_rate=1e-5, value_learning_rate=3e-4,
           clip=0.1, entropy_weight=0.001, anchor_kl_weight=0.5, advantage_min_std=0.1,
           max_gradient_norm=0.5, gamma=1.0, temperature=0.2, target="complete_episode_win",
           minimum_complete_runs=28, max_decisions=6000,
           homogeneous_outcome_rule="skip_post_warmup_update",
           sampling_budget="uniform_without_replacement_or_with_replacement_if_short")
TEACHER_WEIGHT, REPLAY_BATCH = 0.2, 64
STEPS_PER_UPDATE = CFG["samples_per_update"] // CFG["minibatch"]
ACTOR_STEPS = (CFG["updates"] - CFG["critic_warmup_updates"]) * STEPS_PER_UPDATE


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def frozen_module(path):
    if digest(path)!=AR10_SHA:
        raise ValueError("AR10 driver differs")
    spec=importlib.util.spec_from_file_location("_frozen_ar10",path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def seed_group(prefix,n):
    return {f"{prefix}{i:06X}" for i in range(n)}


def verify_ar10(ar10,plan,report,provenance,histories,vocab):
    expected=dict(schema="entity-ar10-frozen-ppo-confirm-v1",driver_sha256=AR10_SHA,
                  source_provenance=provenance,checkpoints=ar10.FROZEN,vocabulary_sha256=vocab,
                  audit="source_qualified_not_new_mutation_test",evaluation="greedy",eval_prefix="AR10E",
                  planned_seeds=2048,envs=4,engine_timeout=45,primary_comparison="L1_minus_H1",
                  primary_metric="whole_run_wins")
    if (plan!=expected or report["plan"]!=plan or report["status"]!="complete"
            or report["ar9_history"]!=histories or report["primary_comparison"]!="L1_minus_H1"
            or report["eval_prefix"]!="AR10E" or report["planned_seeds"]!=2048):
        raise ValueError("AR10 confirmed source differs")
    for arm,w,a2,a3 in (("D0",948,1683,1216),("L1",1005,1685,1246),("H1",992,1717,1259)):
        row=report["evaluation"][arm]
        if (row["complete"],row["unknown"],row["outcomes"]["won"],row["outcomes"]["lost"],row["act2"],row["act3"])!=(2048,0,w,2048-w,a2,a3):
            raise ValueError(f"AR10 outcome differs: {arm}")
    for name,g,l in (("L1_minus_H1",336,323),("L1_minus_D0",344,287),("H1_minus_D0",351,307)):
        r=report["comparisons"][name]["wins"]
        if tuple(r[k] for k in ("complete_pairs","unknown_pairs","gained","lost"))!=(2048,0,g,l):
            raise ValueError(f"AR10 comparison differs: {name}")


def verify_seeds(original,ar3):
    groups=[original["train_seeds"],original["validation_seeds"],ar3["new_train_seeds"]]
    groups += [seed_group(p,n) for p,n in (
        ("AR1E",256),("AR2E",2048),("AR3A",4),("AR3Q",8),("AR3VS",32),("AR3E",512),
        ("AR4E",2048),("AR5S",128),("AR5VS",32),("AR5E",512),("AR6E",2048),
        ("AR7S",128),("AR7VS",32),("AR7E",512),("AR7PT",256),("AR7PE",512),("AR7PQ",1),
        ("AR8E",2048),("AR8TE",256),("AR9PT",384),("AR9PE",512),("AR9PQ",1),("AR10E",2048),
        ("AR11S",COLLECT),("AR11VS",VALIDATE),("AR11PT",CFG["updates"]*CFG["runs_per_update"]),("AR11E",EVAL))]
    seen=set()
    for group in groups:
        if len(set(group))!=len(group) or seen.intersection(group):
            raise ValueError("AR11 seed collision")
        seen.update(group)


def load_sources(args,vocab):
    ar10=frozen_module(args.ar10_source.parent/f"driver-{AR10_SHA}.py")
    driver,models,provenance,histories=ar10.load_sources(args,vocab)
    plan,report=read(args.ar10_source/"manifest.json"),read(args.ar10_source/"summary.json")
    verify_ar10(ar10,plan,report,provenance,histories,vocab)
    original=read(args.source/"dataset.json")
    verify_seeds(original,read(args.dagger_source/"dataset.json"))
    return driver,sys.modules["_frozen_ar7"],sys.modules["_frozen_ar9"],models["L1"],original,dict(
        provenance,ar10_driver_sha256=AR10_SHA,ar10_manifest_sha256=canonical(plan),
        ar10_summary_sha256=digest(args.ar10_source/"summary.json"))


def collect_plan(provenance,vocab):
    return dict(schema="entity-ar11-shared-replay-v1",driver_sha256=digest(Path(__file__)),
                source_provenance=provenance,collector="L1",collector_sha256=L1_SHA,
                vocabulary_sha256=vocab,collection="greedy",train_prefix="AR11S",validation_prefix="AR11VS",
                train_count=COLLECT,validation_count=VALIDATE,combat_stride=3,
                envs=4,engine_timeout=45,audit="source_qualified_not_new_mutation_test")


def checked_write(path,value,write_json):
    if path.exists():
        if read(path)!=value: raise ValueError(f"Immutable artifact differs: {path}")
    else:write_json(path,value)


def collect(args,driver,initial,original,vocab,plan):
    from scripts.train_alphadefect_ppo import write_json
    from scripts.study_teacher_guidance import check_budget
    train=driver.source_paths(args,original,"train")
    val=driver.source_paths(args,original,"val")
    teacher=driver.Teacher(args)
    collector=deepcopy(initial).to(args.student_device).eval()
    try:
        train["a3"]=driver.collect_cohort(args,"train-a3","AR11S",COLLECT,teacher,collector)
        val["a3"]=driver.collect_cohort(args,"validate-a3","AR11VS",VALIDATE,teacher,collector)
    finally:
        collector.cpu()
    del teacher,collector
    torch.cuda.empty_cache()
    check_budget(args)
    powers=driver.load_policy(args.init,vocab).power_ids
    data,th,tg,ts=driver.load_corpus(train,powers)
    del data
    data,vh,vg,vs=driver.load_corpus(val,powers)
    del data
    old_train,old_val=set(original["train_seeds"]),set(original["validation_seeds"])
    new_train,new_val=seed_group("AR11S",COLLECT),seed_group("AR11VS",VALIDATE)
    if ts!=old_train|new_train or vs!=old_val|new_val:
        raise ValueError("AR11 corpus coverage differs")
    dataset=dict(train_hashes=th,val_hashes=vh,train_labels=dict(tg),validation_labels=dict(vg),
                 old_train_seeds=sorted(old_train),new_train_seeds=sorted(new_train),validation_seeds=sorted(vs),
                 collector="L1",collector_sha256=L1_SHA)
    checked_write(args.out/"dataset.json",dataset,write_json)
    return dict(status="complete",plan=plan,dataset_sha256=canonical(dataset),train_labels=dict(tg),
                validation_labels=dict(vg),train_seeds=len(ts),validation_seeds=len(vs))


def verified_paths(args,driver,original,dataset,kind):
    key="train_hashes" if kind=="train" else "val_hashes"
    phase="train-a3" if kind=="train" else "validate-a3"
    hashes=dataset[key]
    paths=driver.source_paths(args,original,kind)
    # Old shard hashes must be precisely the original data, not substituted.
    if any(hashes.get(k)!=v for k,v in original[key].items()):
        raise ValueError("AR11 old corpus differs")
    paths["a3"]=[]
    for rel,expected in sorted(hashes.items()):
        if rel in original[key]:continue
        path=Path(rel)
        if len(path.parts)!=2 or path.parent.name!=phase or path.suffix!=".pt":
            raise ValueError("Unexpected AR11 shard")
        p=args.corpus_source/path
        if digest(p)!=expected:raise ValueError("AR11 shard hash differs")
        paths["a3"].append(p)
    count=COLLECT if kind=="train" else VALIDATE
    if [p.name for p in paths["a3"]]!=[f"{i:06d}.pt" for i in range(0,count,4)]:
        raise ValueError("AR11 shard coverage differs")
    return paths


def load_shared(args,driver,original,provenance,vocab,need_data):
    root=args.corpus_source
    plan,report,dataset=(read(root/name) for name in ("manifest.json","summary.json","dataset.json"))
    old_train,old_val=set(original["train_seeds"]),set(original["validation_seeds"])
    train,val=seed_group("AR11S",COLLECT),seed_group("AR11VS",VALIDATE)
    if (plan!=collect_plan(provenance,vocab) or report["plan"]!=plan or report["status"]!="complete"
            or report["dataset_sha256"]!=canonical(dataset) or dataset["collector"]!="L1"
            or dataset["collector_sha256"]!=L1_SHA or set(dataset["old_train_seeds"])!=old_train
            or set(dataset["new_train_seeds"])!=train or set(dataset["validation_seeds"])!=old_val|val
            or report["train_labels"]!=dataset["train_labels"] or report["validation_labels"]!=dataset["validation_labels"]):
        raise ValueError("AR11 shared corpus provenance differs")
    paths=verified_paths(args,driver,original,dataset,"train")
    verified_paths(args,driver,original,dataset,"val")
    replay=None
    if need_data:
        powers=driver.load_policy(args.init,vocab).power_ids
        data,th,tg,ts=driver.load_corpus(paths,powers)
        if th!=dataset["train_hashes"] or dict(tg)!=dataset["train_labels"] or ts!=old_train|train:
            raise ValueError("AR11 replay examples differ")
        replay=ReplayPool(data)
    return dataset,replay,dict(manifest_sha256=canonical(plan),dataset_sha256=canonical(dataset),
                               summary_sha256=digest(root/"summary.json"))


class ReplayPool:
    def __init__(self,data):
        self.data=data
        self.pools={source:[i for i,s in enumerate(data) if s.source==source] for source in ("teacher","student","a3")}
        if not all(self.pools.values()):raise ValueError("Empty AR11 replay pool")

    def batch(self,step):
        rng=np.random.default_rng(20261211+step)
        q=REPLAY_BATCH//4
        ids=np.concatenate([rng.choice(self.pools[source],q*mult,replace=True)
                            for source,mult in (("teacher",2),("student",1),("a3",1))])
        return [self.data[int(i)] for i in ids]


def replay_backward(driver,policy,examples,device,weight=TEACHER_WEIGHT):
    total=0.
    for part in driver.microbatches(examples,policy):
        batch,target=driver.labeled_batch(part,policy,device)
        logits=policy(*batch)
        ce=-(target*F.log_softmax(logits,-1).masked_fill(~batch[-1],0)).sum(-1).mean()
        if not torch.isfinite(ce):raise RuntimeError("AR11 nonfinite replay loss")
        fraction=len(part)/len(examples)
        (weight*fraction*ce).backward()
        total+=fraction*ce.item()
    return total


def joint_update(ar7,driver,model,reference,opt,samples,cfg,update,replay=None,warmup=False,budget=None):
    """Same on-policy PPO objective/ratio as AR7, add only the fixed replay CE."""
    from sts2_rl.online_ppo import reference_kl
    device=next(model.parameters()).device
    if not samples:raise ValueError("No complete decisions")
    actions=torch.tensor([s.action for s in samples],device=device)
    old_logp=torch.tensor([s.logp for s in samples],device=device)
    target=torch.tensor([s.target for s in samples],device=device)
    adv=target-torch.tensor([s.value for s in samples],device=device)
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(cfg["advantage_min_std"])
    totals=torch.zeros(6,device=device)
    count=0
    replay_total,replay_steps=0.,0
    model.train();reference.eval()
    steps=math.ceil(len(samples)/cfg["minibatch"])*cfg["epochs"]
    step=0
    for _ in range(cfg["epochs"]):
        for inds in torch.randperm(len(samples)).split(cfg["minibatch"]):
            if budget is not None:budget()
            opt.zero_grad(set_to_none=True)
            for group in ar7.micro_indices(samples,inds.tolist()):
                idx=torch.tensor(group,device=device)
                batch=ar7.batch_positions([samples[i] for i in group],device)
                logits,values=model(*batch)
                dist=Categorical(logits=logits/cfg["temperature"])
                lr=dist.log_prob(actions[idx])-old_logp[idx]
                ratio=lr.exp()
                actor=-torch.minimum(ratio*adv[idx],ratio.clamp(1-cfg["clip"],1+cfg["clip"])*adv[idx]).mean()
                critic=(values-target[idx]).square().mean()
                entropy=dist.entropy().mean()
                with torch.no_grad():anchor_logits=reference(*batch)
                anchor=reference_kl(anchor_logits,logits,batch[-1]).mean()
                loss=.5*critic if warmup else actor+.5*critic-cfg["entropy_weight"]*entropy+cfg["anchor_kl_weight"]*anchor
                if not torch.isfinite(loss):raise RuntimeError("AR11 nonfinite PPO loss")
                (loss*len(group)/len(inds)).backward()
                with torch.no_grad():
                    kl=(ratio-1-lr).mean()
                    clipped=((ratio-1).abs()>cfg["clip"]).float().mean()
                    totals+=len(group)*torch.stack((actor,critic,entropy,anchor,kl,clipped))
                count+=len(group)
            if replay is not None and not warmup:
                replay_index=(update-cfg["critic_warmup_updates"])*steps+step
                replay_total+=replay_backward(driver,model.policy,replay.batch(replay_index),device)
                replay_steps+=1
            nn.utils.clip_grad_norm_(model.parameters(),cfg["max_gradient_norm"],error_if_nonfinite=True)
            opt.step()
            step+=1
    if warmup and any(not torch.equal(p,q) for p,q in zip(model.policy.parameters(),reference.parameters(),strict=True)):
        raise ValueError("Actor changed in warmup")
    result=dict(zip(("policy_loss","value_loss","entropy","anchor_kl","approx_kl","clip_fraction"),
                    (totals/count).tolist(),strict=True))
    result.update(teacher_ce=replay_total/replay_steps if replay_steps else None,
                  teacher_samples=replay_steps*REPLAY_BATCH,optimizer_steps=step)
    return result


def arm_plan(mode,provenance,vocab,corpus):
    return dict(schema="entity-ar11-loss-ablation-v1",mode=mode,arm=ARMS[mode],
                driver_sha256=digest(Path(__file__)),source_provenance=provenance,corpus=corpus,
                init=L1_SHA,vocabulary_sha256=vocab,protocol=CFG,teacher_weight=TEACHER_WEIGHT if mode!="ppo" else 0.,
                replay_batch=REPLAY_BATCH,replay_quarters=[2,1,1],replay_rng="20261211+actor_step",
                planned_actor_steps=ACTOR_STEPS,train_prefix="AR11PT" if mode!="replay" else None,
                eval_prefix="AR11E",planned_seeds=EVAL,evaluation="greedy",envs=4,engine_timeout=45,
                audit="source_qualified_not_new_mutation_test",
                primary_comparison="J1_minus_R1",primary_metric="whole_run_wins")


def export(args,driver,policy,plan,vocab,counts,dataset):
    from scripts.train_alphadefect_ppo import write_json
    from sts2_rl.entity_student import RAW_SCHEMA
    arm=plan["arm"]
    path,receipt=args.out/f"{arm}.pt",args.out/f"{arm}-fit.json"
    total=CFG["updates"] if plan["mode"]!="replay" else ACTOR_STEPS
    train=set() if plan["mode"]=="replay" else seed_group("AR11PT",CFG["updates"]*CFG["runs_per_update"])
    if plan["mode"]!="ppo":train|=set(dataset["old_train_seeds"])|set(dataset["new_train_seeds"])
    if receipt.exists():
        result=read(receipt)
        if (digest(path)!=result["checkpoint_sha256"] or result["updates"]!=total
                or any(result.get(k)!=v for k,v in counts.items())):
            raise ValueError("AR11 export receipt differs")
    else:
        driver.save_pt(path,dict(schema=RAW_SCHEMA,arm=arm,vocab_sha256=vocab,architecture="attention",width=64,layers=2,
            updates=total,init_sha256=L1_SHA,training_plan_sha256=canonical(plan),
            train_seeds=sorted(train),validation_seeds=dataset["validation_seeds"] if plan["mode"]!="ppo" else [],
            state={k:v.detach().cpu() for k,v in policy.state_dict().items()}))
        result=dict(checkpoint_sha256=digest(path),updates=total,parameters=sum(p.numel() for p in policy.parameters()),**counts)
        write_json(receipt,result)
    exported,_=driver.load_entity(path,arm,vocab,result["checkpoint_sha256"])
    return exported,result


def run_online(args,driver,ar7,ar9,initial,vocab,plan,replay,dataset):
    from scripts.train_alphadefect_ppo import Engines,write_json
    from scripts.study_teacher_guidance import check_budget,progress
    cfg=plan["protocol"];device=torch.device(args.student_device)
    reference=deepcopy(initial).to(device).eval().requires_grad_(False)
    torch.manual_seed(20261211)
    model=ar7.EntityActorCritic(deepcopy(initial)).to(device)
    opt=torch.optim.AdamW([dict(params=model.policy.parameters(),lr=cfg["learning_rate"]),
                            dict(params=model.value.parameters(),lr=cfg["value_learning_rate"])])
    latest=args.out/"latest.pt";n,history=0,[]
    if latest.exists():
        ck=torch.load(latest,map_location=device,weights_only=True)
        if ck["plan"]!=plan or not 0<=ck["updates"]<=cfg["updates"]:raise ValueError("AR11 resume differs")
        model.load_state_dict(ck["model"],strict=True);opt.load_state_dict(ck["optimizer"])
        n,history=ck["updates"],ck["history"]
        if len(history)!=n:raise ValueError("AR11 history differs")
    with Engines(args,"ppo-training",args.envs) as engines:
        while n<cfg["updates"]:
            check_budget(args);progress(args,"ppo-fit",n,cfg["updates"])
            torch.manual_seed(20261211+n)
            start=n*cfg["runs_per_update"]
            seeds=[f"AR11PT{i:06X}" for i in range(start,start+cfg["runs_per_update"])]
            rows,samples=[],[]
            for offset in range(0,len(seeds),args.envs):
                part,batch=ar7.collect_episodes(engines,seeds[offset:offset+args.envs],model,args,cfg)
                rows.extend(part);samples.extend(batch)
            if [r["seed"] for r in rows]!=seeds:raise ValueError("AR11 training seed mismatch")
            outcomes=Counter(r["outcome"] for r in rows)
            if outcomes["won"]+outcomes["lost"]<cfg["minimum_complete_runs"]:
                raise RuntimeError("Insufficient complete runs")
            kind=ar9.update_kind(n,outcomes,cfg)
            metrics,used,unique=None,0,0
            if kind!="skipped-homogeneous":
                selected,unique=ar9.sample_budget(samples,cfg["samples_per_update"],n)
                torch.manual_seed(20261500+n)
                metrics=joint_update(ar7,driver,model,reference,opt,selected,cfg,n,replay,
                                     warmup=kind=="critic-only",budget=lambda:check_budget(args))
                used=len(selected);del selected
            n+=1
            row=dict(update=n,kind=kind,outcomes=dict(outcomes),decisions=sum(r["decisions"] for r in rows),
                     available_decisions=len(samples),optimization_samples=used,unique_optimization_samples=unique,
                     metrics=metrics,runs=rows)
            history.append(row)
            driver.save_pt(latest,dict(plan=plan,updates=n,model=model.state_dict(),optimizer=opt.state_dict(),history=history))
            write_json(args.out/"training-history.json",dict(updates=history))
            progress(args,"ppo-fit",n,cfg["updates"])
            print(f"{plan['arm']} {n}/{cfg['updates']} {kind}: wins={outcomes['won']}/{len(rows)}, "
                  f"teacher_ce={None if metrics is None else metrics['teacher_ce']}",flush=True)
            del samples
    counts=dict(actor_updates=sum(r["kind"]=="actor-critic" for r in history),
                actor_optimizer_steps=sum(r["metrics"]["optimizer_steps"] for r in history if r["kind"]=="actor-critic"),
                skipped_updates=sum(r["kind"]=="skipped-homogeneous" for r in history),
                interactions=sum(r["decisions"] for r in history),optimization_samples=sum(r["optimization_samples"] for r in history),
                teacher_samples=sum(r["metrics"]["teacher_samples"] for r in history if r["metrics"] is not None),
                outcomes=dict(sum((Counter(r["outcomes"]) for r in history),Counter())))
    return export(args,driver,model.policy,plan,vocab,counts,dataset)


def run_replay(args,driver,initial,vocab,plan,replay,dataset):
    from scripts.study_teacher_guidance import check_budget,progress
    from scripts.train_alphadefect_ppo import write_json
    device=torch.device(args.student_device)
    torch.manual_seed(20261211)
    model=deepcopy(initial).to(device).train()
    opt=torch.optim.AdamW(model.parameters(),lr=CFG["learning_rate"])
    latest=args.out/"latest.pt";n,history=0,[]
    if latest.exists():
        ck=torch.load(latest,map_location=device,weights_only=True)
        if ck["plan"]!=plan or not 0<=ck["updates"]<=ACTOR_STEPS:raise ValueError("AR11 replay resume differs")
        model.load_state_dict(ck["model"],strict=True);opt.load_state_dict(ck["optimizer"])
        n,history=ck["updates"],ck["history"]
        if len(history)!=n:raise ValueError("AR11 replay history differs")
    while n<ACTOR_STEPS:
        check_budget(args)
        opt.zero_grad(set_to_none=True)
        ce=replay_backward(driver,model,replay.batch(n),device)
        nn.utils.clip_grad_norm_(model.parameters(),CFG["max_gradient_norm"],error_if_nonfinite=True)
        opt.step();n+=1
        history.append(dict(step=n,teacher_ce=ce))
        if n%128==0 or n==ACTOR_STEPS:
            driver.save_pt(latest,dict(plan=plan,updates=n,model=model.state_dict(),optimizer=opt.state_dict(),history=history))
            write_json(args.out/"training-history.json",dict(updates=history))
            progress(args,"replay-fit",n,ACTOR_STEPS)
            print(f"T1 {n}/{ACTOR_STEPS}: teacher_ce={ce:.5f}",flush=True)
    counts=dict(actor_optimizer_steps=n,interactions=0,optimization_samples=0,teacher_samples=n*REPLAY_BATCH)
    return export(args,driver,model,plan,vocab,counts,dataset)


def compare(args,driver,vocab,provenance,corpus):
    from scripts.train_alphadefect_ppo import write_json
    seeds=[f"AR11E{i:06X}" for i in range(EVAL)]
    evaluated,baselines,training={},{},{}
    def rows(root,arm):
        result=[]
        for offset in range(0,len(seeds),4):
            batch=read(root/f"eval-{arm}"/f"{offset:06d}.json")["runs"]
            if [r["seed"] for r in batch]!=seeds[offset:offset+4]:raise ValueError("AR11 eval seeds differ")
            result.extend(batch)
        return result
    for mode,root in (("ppo",args.ppo_source),("replay",args.replay_source),("hybrid",args.hybrid_source)):
        arm=ARMS[mode];plan,report=read(root/"manifest.json"),read(root/"summary.json")
        if plan!=arm_plan(mode,provenance,vocab,corpus) or report["plan"]!=plan or report["status"]!="complete":
            raise ValueError("Incomplete/mismatched AR11 arm")
        fit=report["training"][arm]
        if digest(root/f"{arm}.pt")!=fit["checkpoint_sha256"] or read(root/f"{arm}-fit.json")!=fit:
            raise ValueError("AR11 arm checkpoint differs")
        training[arm]=fit
        baselines[mode],evaluated[arm]=rows(root,"L1"),rows(root,arm)
        e,c=driver.summarize({"L1":baselines[mode],arm:evaluated[arm]},seeds,(("L1",arm),))
        if e!=report["evaluation"] or c!=report["comparisons"]:raise ValueError("AR11 saved runs differ")
    evaluated["L1"]=baselines["ppo"]
    disagreements={mode:sum(a["outcome"]!=b["outcome"] for a,b in zip(baselines["ppo"],other,strict=True)
                            if a["outcome"] in ("won","lost") and b["outcome"] in ("won","lost"))
                   for mode,other in baselines.items() if mode!="ppo"}
    contrasts=(("R1","J1"),("T1","J1"),("L1","J1"),("L1","R1"),("L1","T1"))
    e,c=driver.summarize(evaluated,seeds,contrasts)
    result=dict(status="complete",schema="entity-ar11-loss-comparison-v1",primary_comparison="J1_minus_R1",
                primary_metric="whole_run_wins",eval_prefix="AR11E",planned_seeds=EVAL,baseline_source="ppo",
                baseline_repeated_known_disagreements=disagreements,training=training,evaluation=e,comparisons=c)
    args.out.mkdir(parents=True,exist_ok=True);write_json(args.out/"summary.json",result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("collect","ppo","replay","hybrid","compare"),required=True)
    prior=("source","dagger-source","replication-source","ar5-source","ar6-source","ar7-dagger","ar7-ppo",
           "ar8-confirm","ar8-diagnose","low-source","high-source","ar9-compare","ar10-source")
    for k in (*prior,"corpus-source","ppo-source","replay-source","hybrid-source","payload","upstream","game-bin","dotnet","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--max-hours",type=float,default=6)
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours<0:p.error("Invalid time budget")
    for k in (*prior,"payload","upstream","game-bin","dotnet"):
        name=k.replace("-","_");setattr(args,name,getattr(args,name).resolve(strict=True))
    for name in ("corpus_source","ppo_source","replay_source","hybrid_source","out"):
        setattr(args,name,getattr(args,name).resolve())
    forbidden=[getattr(args,k.replace("-","_")) for k in prior]
    if args.mode!="collect":forbidden.append(args.corpus_source)
    if args.mode=="compare":forbidden.extend((args.ppo_source,args.replay_source,args.hybrid_source))
    if any(args.out==r.parent or r.parent in args.out.parents for r in forbidden):
        p.error("AR11 cannot overwrite source experiment")
    args.prefix,args.eval_count="AR4",2048
    args.student_device=args.teacher_device="cuda"
    args.envs,args.engine_timeout,args.combat_stride=4,45,3
    args.teacher=args.payload/"ironclad_ema_v24782.pt";args.init=args.payload/"student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip()!="v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin),ALPHADEFECT_DOTNET=str(args.dotnet),TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0]=[str(args.upstream/"python"),str(args.upstream/"tools"),str(args.payload)]
    from sts2_rl.student import vocabulary_hash
    from scripts.train_alphadefect_ppo import run_lock,write_json
    from scripts.study_teacher_guidance import BudgetElapsed
    torch.set_num_threads(2)
    vocab=vocabulary_hash(args.upstream/"engine/catalog/vocab.txt")
    driver,ar7,ar9,initial,original,provenance=load_sources(args,vocab)
    dataset,replay,corpus=None,None,None
    if args.mode!="collect":
        dataset,replay,corpus=load_shared(args,driver,original,provenance,vocab,args.mode in ("replay","hybrid"))
    if args.mode=="compare":compare(args,driver,vocab,provenance,corpus);return
    plan=collect_plan(provenance,vocab) if args.mode=="collect" else arm_plan(args.mode,provenance,vocab,corpus)
    torch.zeros(1,device="cuda");torch.cuda.synchronize()
    if args.mode in ("ppo","hybrid"):
        # Reuse the qualified AR9 engine probe, only on its separate, non-training seed.
        ar9.smoke(args,ar7,initial,CFG)
    if replay is not None:
        # Check the actual cached public labels and the auxiliary gradient on
        # a discarded model; no training parameters are changed by preflight.
        probe=deepcopy(initial).to(args.student_device).train()
        ce=replay_backward(driver,probe,replay.batch(0),torch.device(args.student_device))
        nn.utils.clip_grad_norm_(probe.parameters(),CFG["max_gradient_norm"],error_if_nonfinite=True)
        del probe
        torch.cuda.empty_cache()
        print(f"AR11 replay backward smoke passed: CE={ce:.5f}",flush=True)
    print("AR11 source and CUDA verification passed.",flush=True)
    if args.preflight:return
    args.prefix,args.eval_count="AR11",EVAL
    args.deadline=monotonic()+3600*args.max_hours if args.max_hours else None
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        checked_write(args.out/"manifest.json",plan,write_json)
        progress=args.out/"progress.json"
        try:
            if args.mode=="collect":
                result=collect(args,driver,initial,original,vocab,plan)
            else:
                if args.mode=="replay":model,fit=run_replay(args,driver,initial,vocab,plan,replay,dataset)
                else:model,fit=run_online(args,driver,ar7,ar9,initial,vocab,plan,replay,dataset)
                del replay
                torch.cuda.empty_cache()
                arm=plan["arm"]
                e,c=driver.evaluate(args,{"L1":initial,arm:model},(("L1",arm),))
                result=dict(status="complete",plan=plan,training={arm:fit},evaluation=e,comparisons=c,
                            eval_prefix="AR11E",planned_seeds=EVAL)
            write_json(args.out/"summary.json",result);write_json(progress,dict(status="complete"))
            print(json.dumps(result,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="paused"))
            print("Budget reached; resume same manifest. Incomplete update discarded.",flush=True)
        except BaseException:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="failed"))
            raise


if __name__=="__main__":
    main()
