"""AR15: fixed teacher weight vs bounded, step-local actor gradient norm matching."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import monotonic


AR14_SHA = "da07616f6d95a4c48e119d66452a52104867aefabd96e8f3caaf9970a22f722a"
INIT_SHA = "f416735edb29b776af3943d1b40250bff2919df3aab9c660086e55a25dfdd4ce"
ARMS = {"fixed": "F3", "balance": "N3"}
EVAL = 1024
SEED = 20261213
BASE_WEIGHT = .2
TARGET = .15
MIN_SCALE, MAX_SCALE = .5, 4.
CONTRASTS = (("F3","N3"),("G2","N3"),("G2","F3"))
PRIOR = ("source","dagger-source","replication-source","ar5-source","ar6-source","ar7-dagger",
         "ar7-ppo","ar8-confirm","ar8-diagnose","low-source","high-source","ar9-compare","ar10-source",
         "corpus-source","ppo-source","replay-source","hybrid-source","ar11-compare","ar12-source",
         "fixed-source","project-source","ar13-compare","ar14-source")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def frozen_ar14(path):
    if digest(path)!=AR14_SHA:
        raise ValueError("AR14 driver differs")
    spec=importlib.util.spec_from_file_location("_frozen_ar14",path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def verify_ar14(report):
    expected=dict(status="complete",primary_comparison="G2_minus_F2",primary_metric="whole_run_wins",
                  eval_prefix="AR14E",planned_seeds=4096)
    if any(report.get(k)!=v for k,v in expected.items()):
        raise ValueError("AR14 source header differs")
    for a,w,l,u,a2,a3 in (("J1",2022,2074,0,3250,2504),("F2",2027,2068,1,3331,2520),
                         ("G2",2049,2046,1,3356,2566)):
        r=report["evaluation"][a]
        outcomes=dict(won=w,lost=l)
        if u:outcomes["truncated"]=u
        if (r["outcomes"],r["complete"],r["unknown"],r["act2"],r["act3"])!=(outcomes,4096-u,u,a2,a3):
            raise ValueError(f"AR14 source result differs: {a}")
    pairs={
        "G2_minus_F2":(2,((612,590),(326,300),(590,543))),
        "G2_minus_J1":(1,((601,574),(364,257),(585,523))),
        "F2_minus_J1":(1,((619,614),(365,284),(569,553))),
    }
    for name,(u,values) in pairs.items():
        for metric,(g,l) in zip(("wins","act2","act3"),values,strict=True):
            r=report["comparisons"][name][metric]
            if tuple(r[k] for k in ("complete_pairs","unknown_pairs","gained","lost"))!=(4096-u,u,g,l):
                raise ValueError(f"AR14 paired result differs: {name}/{metric}")


def seed_isolation(dataset,dagger_seeds,train_count):
    new_train={f"AR15PT{i:06X}" for i in range(train_count)}
    new_eval={f"AR15E{i:06X}" for i in range(EVAL)}
    old=set(dataset["old_train_seeds"]+dataset["new_train_seeds"]+dataset["validation_seeds"])
    old.update(dagger_seeds)
    old.update(f"AR14E{i:06X}" for i in range(4096))
    if new_train&new_eval or (new_train|new_eval)&old:
        raise ValueError("AR15 holdout seed collision")


def base_provenance(provenance):
    added=("ar11_driver_sha256","ar11_corpus","ar11","ar11_comparison_sha256",
           "ar12_driver_sha256","ar12_manifest_sha256","ar12_summary_sha256",
           "ar13_driver_sha256","ar13","ar13_comparison_sha256")
    return {k:v for k,v in provenance.items() if k not in added}


def load_sources(args,vocab,need_data):
    ar14=frozen_ar14(args.ar14_source.parent/f"driver-{AR14_SHA}.py")
    driver,ar11,ar12,models,provenance,ar13_report=ar14.load_sources(args,vocab)
    plan,report=read(args.ar14_source/"manifest.json"),read(args.ar14_source/"summary.json")
    expected=dict(schema="entity-ar14-frozen-gradient-confirm-v1",driver_sha256=AR14_SHA,
                  source_provenance=provenance,checkpoints=ar14.FROZEN,vocabulary_sha256=vocab,
                  audit="source_qualified_not_new_mutation_test",evaluation="greedy",
                  eval_prefix="AR14E",planned_seeds=4096,envs=4,engine_timeout=45,
                  primary_comparison="G2_minus_F2",primary_metric="whole_run_wins")
    if plan!=expected or report["plan"]!=plan or ar14.FROZEN["G2"]!=INIT_SHA:
        raise ValueError("AR14 source provenance differs")
    verify_ar14(report)
    if report["ar13_gradient"]!={a:ar13_report["training"][a]["gradient"] for a in ("F2","G2")}:
        raise ValueError("AR14 gradient receipt differs")
    ar13,ar7,ar9=(sys.modules[f"_frozen_ar{i}"] for i in (13,7,9))
    seeds=[f"AR14E{i:06X}" for i in range(4096)]
    evaluated={a:ar9.eval_rows(args.ar14_source,a,seeds) for a in ar14.FROZEN}
    e,c=driver.summarize(evaluated,seeds,ar14.CONTRASTS)
    if e!=report["evaluation"] or c!=report["comparisons"] or ar12.paired_ci(c)!=report["approx_complete_pair_95ci_pp"]:
        raise ValueError("AR14 saved runs differ")
    original=read(args.source/"dataset.json")
    dataset,replay,corpus=ar11.load_shared(args,driver,original,base_provenance(provenance),vocab,need_data)
    if corpus!=provenance["ar11_corpus"]:
        raise ValueError("AR15 replay corpus mismatch")
    cfg=dict(ar11.CFG)
    if ar11.TEACHER_WEIGHT!=BASE_WEIGHT or ar11.ACTOR_STEPS!=1280:
        raise ValueError("Unexpected frozen AR11 gradient protocol")
    seed_isolation(dataset,read(args.dagger_source/"dataset.json")["new_train_seeds"],
                   cfg["updates"]*cfg["runs_per_update"])
    return driver,ar7,ar9,ar11,ar12,ar13,models["G2"],dataset,replay,cfg,dict(
        provenance,ar14_driver_sha256=AR14_SHA,ar14_manifest_sha256=canonical(plan),
        ar14_summary_sha256=digest(args.ar14_source/"summary.json"))


def norm_scale(base_ratio,balanced):
    """Scale already-.2-weighted CE gradients, not the PPO/critic gradients.

    With a zero/undefined component, keep the base weight; no division by zero.
    The scalar is a measured, detached Python value (not a differentiated loss).
    """
    if base_ratio is not None and (base_ratio<0 or not math.isfinite(base_ratio)):
        raise ValueError("Invalid component gradient norm ratio")
    if not balanced or base_ratio is None or base_ratio==0:
        return 1.0
    return max(MIN_SCALE,min(MAX_SCALE,TARGET/base_ratio))


def mix(ar13,ppo,teacher,balanced):
    """teacher is preweighted by BASE_WEIGHT. Both arms use unprojected sum."""
    fixed,raw=ar13.mix_gradients(ppo,teacher,False)
    ratio=raw["teacher_to_ppo_ratio"]
    scale=norm_scale(ratio,balanced)
    if scale==1.:
        mixed,record=fixed,dict(raw)
    else:
        scaled=[None if g is None else g*scale for g in teacher]
        mixed,record=ar13.mix_gradients(ppo,scaled,False)
    record.update(base_teacher_to_ppo_ratio=ratio,base_weighted_teacher_norm=raw["weighted_teacher_norm"],
                  teacher_scale=scale,effective_teacher_weight=BASE_WEIGHT*scale,
                  weight_at_min=bool(balanced and scale==MIN_SCALE),
                  weight_at_max=bool(balanced and scale==MAX_SCALE))
    return mixed,record


def gradient_replay(ar11,ar13,driver,policy,examples,device,balanced):
    params=list(policy.parameters())
    ppo=[p.grad for p in params]
    for p in params:p.grad=None
    ce=ar11.replay_backward(driver,policy,examples,device,weight=BASE_WEIGHT)
    teacher=[p.grad for p in params]
    mixed,record=mix(ar13,ppo,teacher,balanced)
    for p,g in zip(params,mixed,strict=True):p.grad=g
    record["teacher_ce"]=ce
    return record


def grad_summary(ar13,rows):
    if not rows:return None
    r=dict(ar13.gradient_summary(rows))
    base=[g["base_teacher_to_ppo_ratio"] for g in rows if g["base_teacher_to_ppo_ratio"] is not None]
    actual=[g["teacher_to_ppo_ratio"] for g in rows if g["teacher_to_ppo_ratio"] is not None]
    r.update(median_base_teacher_to_ppo_ratio=median(base) if base else None,
             median_effective_teacher_weight=median(g["effective_teacher_weight"] for g in rows),
             mean_effective_teacher_weight=mean(g["effective_teacher_weight"] for g in rows),
             min_effective_teacher_weight=min(g["effective_teacher_weight"] for g in rows),
             max_effective_teacher_weight=max(g["effective_teacher_weight"] for g in rows),
             weight_at_min_steps=sum(g["weight_at_min"] for g in rows),
             weight_at_max_steps=sum(g["weight_at_max"] for g in rows),
             undefined_or_zero_base_ratio_steps=sum(g["base_teacher_to_ppo_ratio"] in (None,0) for g in rows),
             within_10pct_target_steps=sum(abs(v-TARGET)<=.1*TARGET for v in actual))
    return r


def joint_update(ar7,ar11,ar13,driver,model,reference,opt,samples,cfg,update,replay,balanced,warmup=False,budget=None):
    import torch
    from torch import nn
    from torch.distributions import Categorical
    from sts2_rl.online_ppo import reference_kl
    device=next(model.parameters()).device
    if not samples:raise ValueError("No complete decisions")
    actions=torch.tensor([s.action for s in samples],device=device)
    old_logp=torch.tensor([s.logp for s in samples],device=device)
    target=torch.tensor([s.target for s in samples],device=device)
    adv=target-torch.tensor([s.value for s in samples],device=device)
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(cfg["advantage_min_std"])
    totals=torch.zeros(6,device=device)
    count,step=0,0
    gradients=[]
    model.train();reference.eval()
    steps=math.ceil(len(samples)/cfg["minibatch"])*cfg["epochs"]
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
                if not torch.isfinite(loss):raise RuntimeError("AR15 nonfinite PPO loss")
                (loss*len(group)/len(inds)).backward()
                with torch.no_grad():
                    kl=(ratio-1-lr).mean()
                    clipped=((ratio-1).abs()>cfg["clip"]).float().mean()
                    totals+=len(group)*torch.stack((actor,critic,entropy,anchor,kl,clipped))
                count+=len(group)
            if not warmup:
                # AR11 used 0..1279; AR13 used 1280..2559. Same new index in both arms.
                index=2*ar11.ACTOR_STEPS+(update-cfg["critic_warmup_updates"])*steps+step
                r=gradient_replay(ar11,ar13,driver,model.policy,replay.batch(index),device,balanced)
            norm=nn.utils.clip_grad_norm_(model.parameters(),cfg["max_gradient_norm"],error_if_nonfinite=True)
            if not warmup:
                r["global_clip_factor"]=min(1.,cfg["max_gradient_norm"]/(float(norm)+1e-6))
                gradients.append(r)
            opt.step();step+=1
    if warmup and any(not torch.equal(p,q) for p,q in zip(model.policy.parameters(),reference.parameters(),strict=True)):
        raise ValueError("Actor changed in AR15 warmup")
    result=dict(zip(("policy_loss","value_loss","entropy","anchor_kl","approx_kl","clip_fraction"),
                    (totals/count).tolist(),strict=True))
    result.update(teacher_ce=mean(r["teacher_ce"] for r in gradients) if gradients else None,
                  teacher_samples=len(gradients)*ar11.REPLAY_BATCH,optimizer_steps=step,
                  gradient=grad_summary(ar13,gradients))
    return result,gradients


def make_plan(mode,provenance,vocab,cfg,ar11):
    return dict(schema="entity-ar15-gradient-norm-ablation-v1",driver_sha256=digest(Path(__file__)),mode=mode,
                arm=ARMS[mode],source_provenance=provenance,init=INIT_SHA,vocabulary_sha256=vocab,protocol=cfg,
                teacher_base_weight=BASE_WEIGHT,replay_batch=ar11.REPLAY_BATCH,replay_quarters=[2,1,1],
                replay_index_offset=2*ar11.ACTOR_STEPS,train_seed=SEED,gradient_projection=False,
                weight_rule="bounded_norm_ratio" if mode=="balance" else "fixed",
                norm_target=TARGET if mode=="balance" else None,
                norm_scale_bounds=[MIN_SCALE,MAX_SCALE] if mode=="balance" else [1.,1.],
                norm_scope="actor_PPO_entropy_anchor_vs_weighted_teacher_CE_pre_global_clip",
                train_prefix="AR15PT",eval_prefix="AR15E",planned_seeds=EVAL,evaluation="greedy",
                envs=4,engine_timeout=45,audit="source_qualified_not_new_mutation_test",
                primary_comparison="N3_minus_F3",primary_metric="whole_run_wins")


def history_fit(history,ar11,ar13,cfg,balanced):
    if len(history)!=cfg["updates"]:raise ValueError("AR15 incomplete history")
    steps=cfg["samples_per_update"]//cfg["minibatch"]*cfg["epochs"]
    gradients=[]
    for i,r in enumerate(history):
        seeds=[f"AR15PT{k:06X}" for k in range(i*cfg["runs_per_update"],(i+1)*cfg["runs_per_update"])]
        kind="critic-only" if i<cfg["critic_warmup_updates"] else "actor-critic"
        if (r["update"]!=i+1 or [x["seed"] for x in r["runs"]]!=seeds or r["kind"]!=kind
                or r["metrics"]["optimizer_steps"]!=steps or r["optimization_samples"]!=cfg["samples_per_update"]
                or r["outcomes"]!=dict(Counter(x["outcome"] for x in r["runs"]))
                or r["decisions"]!=sum(x["decisions"] for x in r["runs"])):
            raise ValueError("AR15 training history/budget differs")
        gs=r["gradient_steps"]
        if len(gs)!=(steps if kind=="actor-critic" else 0) or r["metrics"]["gradient"]!=grad_summary(ar13,gs):
            raise ValueError("AR15 gradient records differ")
        for g in gs:
            if any(not math.isfinite(v) for v in g.values() if v is not None and not isinstance(v,bool)):
                raise ValueError("AR15 nonfinite gradient record")
            scale=norm_scale(g["base_teacher_to_ppo_ratio"],balanced)
            if (g["projected"] or g["teacher_scale"]!=scale or g["effective_teacher_weight"]!=BASE_WEIGHT*scale
                    or g["weight_at_min"]!=bool(balanced and scale==MIN_SCALE)
                    or g["weight_at_max"]!=bool(balanced and scale==MAX_SCALE)):
                raise ValueError("AR15 gradient weighting rule differs")
            base=g["base_teacher_to_ppo_ratio"]
            actual=g["teacher_to_ppo_ratio"]
            if base is None:
                if actual is not None:raise ValueError("AR15 undefined ratio differs")
            elif actual is None or not math.isclose(actual,base*scale,rel_tol=1e-5,abs_tol=1e-8):
                raise ValueError("AR15 gradient ratio differs")
        if r["metrics"]["teacher_samples"]!=len(gs)*ar11.REPLAY_BATCH:
            raise ValueError("AR15 teacher budget differs")
        gradients.extend(gs)
    return dict(updates=len(history),actor_updates=sum(r["kind"]=="actor-critic" for r in history),
                actor_optimizer_steps=len(gradients),interactions=sum(r["decisions"] for r in history),
                optimization_samples=sum(r["optimization_samples"] for r in history),
                teacher_samples=len(gradients)*ar11.REPLAY_BATCH,
                outcomes=dict(sum((Counter(r["outcomes"]) for r in history),Counter())),
                gradient=grad_summary(ar13,gradients),
                per_update=[dict(update=r["update"],outcomes=r["outcomes"],metrics=r["metrics"]) for r in history])


def training_seeds(ar11,dataset,cfg):
    return set(dataset["old_train_seeds"]+dataset["new_train_seeds"])|ar11.seed_group("AR15PT",cfg["updates"]*cfg["runs_per_update"])


def run_online(args,driver,ar7,ar9,ar11,ar13,initial,vocab,plan,replay,dataset):
    import torch
    from scripts.train_alphadefect_ppo import Engines,write_json
    from scripts.study_teacher_guidance import check_budget,progress
    from sts2_rl.entity_student import RAW_SCHEMA
    cfg=plan["protocol"];device=torch.device(args.student_device)
    balanced=plan["mode"]=="balance"
    reference=deepcopy(initial).to(device).eval().requires_grad_(False)
    torch.manual_seed(SEED)
    model=ar7.EntityActorCritic(deepcopy(initial)).to(device)
    opt=torch.optim.AdamW([dict(params=model.policy.parameters(),lr=cfg["learning_rate"]),
                            dict(params=model.value.parameters(),lr=cfg["value_learning_rate"])])
    latest=args.out/"latest.pt";n,history=0,[]
    if latest.exists():
        ck=torch.load(latest,map_location=device,weights_only=True)
        if ck["plan"]!=plan or not 0<=ck["updates"]<=cfg["updates"]:raise ValueError("AR15 resume differs")
        model.load_state_dict(ck["model"],strict=True);opt.load_state_dict(ck["optimizer"])
        n,history=ck["updates"],ck["history"]
        if len(history)!=n:raise ValueError("AR15 history differs")
        del ck
    if n<cfg["updates"]:
        with Engines(args,"ppo-training",args.envs) as engines:
            while n<cfg["updates"]:
                check_budget(args);progress(args,"ppo-fit",n,cfg["updates"])
                torch.manual_seed(SEED+n)
                start=n*cfg["runs_per_update"]
                seeds=[f"AR15PT{i:06X}" for i in range(start,start+cfg["runs_per_update"])]
                rows,samples=[],[]
                for offset in range(0,len(seeds),args.envs):
                    part,batch=ar7.collect_episodes(engines,seeds[offset:offset+args.envs],model,args,cfg)
                    rows.extend(part);samples.extend(batch)
                if [r["seed"] for r in rows]!=seeds:raise ValueError("AR15 training seed mismatch")
                outcomes=Counter(r["outcome"] for r in rows)
                if outcomes["won"]+outcomes["lost"]<cfg["minimum_complete_runs"]:
                    raise RuntimeError("Insufficient complete runs")
                kind=ar9.update_kind(n,outcomes,cfg)
                if kind=="skipped-homogeneous":raise RuntimeError("Homogeneous actor update; matched budget not satisfied")
                selected,unique=ar9.sample_budget(samples,cfg["samples_per_update"],n)
                torch.manual_seed(SEED+400+n)
                metrics,gradients=joint_update(ar7,ar11,ar13,driver,model,reference,opt,selected,cfg,n,replay,
                                               balanced,warmup=kind=="critic-only",budget=lambda:check_budget(args))
                n+=1
                history.append(dict(update=n,kind=kind,outcomes=dict(outcomes),decisions=sum(r["decisions"] for r in rows),
                                    available_decisions=len(samples),optimization_samples=len(selected),
                                    unique_optimization_samples=unique,metrics=metrics,gradient_steps=gradients,runs=rows))
                driver.save_pt(latest,dict(plan=plan,updates=n,model=model.state_dict(),optimizer=opt.state_dict(),history=history))
                write_json(args.out/"training-history.json",dict(updates=history))
                progress(args,"ppo-fit",n,cfg["updates"])
                print(f"{plan['arm']} {n}/{cfg['updates']}: wins={outcomes['won']}/{len(rows)} gradient={metrics['gradient']}",flush=True)
                del samples,selected,batch
    # A previous process can stop after latest.pt is saved but before the JSON mirror.
    write_json(args.out/"training-history.json",dict(updates=history))
    counts=history_fit(history,ar11,ar13,cfg,balanced)
    arm=plan["arm"];path=args.out/f"{arm}.pt";receipt=args.out/f"{arm}-fit.json"
    if receipt.exists():
        fit=read(receipt)
        if fit!=dict(checkpoint_sha256=digest(path),parameters=sum(p.numel() for p in model.policy.parameters()),**counts):
            raise ValueError("AR15 export receipt differs")
    else:
        driver.save_pt(path,dict(schema=RAW_SCHEMA,arm=arm,vocab_sha256=vocab,architecture="attention",width=64,layers=2,
                                updates=n,init_sha256=INIT_SHA,training_plan_sha256=canonical(plan),
                                train_seeds=sorted(training_seeds(ar11,dataset,cfg)),validation_seeds=dataset["validation_seeds"],
                                state={k:v.detach().cpu() for k,v in model.policy.state_dict().items()}))
        fit=dict(checkpoint_sha256=digest(path),parameters=sum(p.numel() for p in model.policy.parameters()),**counts)
        write_json(receipt,fit)
    exported,ck=driver.load_entity(path,arm,vocab,fit["checkpoint_sha256"])
    state=model.policy.state_dict()
    if any(not torch.equal(t,state[k].cpu()) for k,t in ck["state"].items()):
        raise ValueError("AR15 checkpoint export differs")
    return exported,fit


def compare(args,driver,ar9,ar11,ar12,ar13,vocab,provenance,cfg,dataset):
    import torch
    from scripts.train_alphadefect_ppo import write_json
    seeds=[f"AR15E{i:06X}" for i in range(EVAL)]
    evaluated,baselines,training={},{},{}
    for mode,root in (("fixed",args.fixed15_source),("balance",args.balance15_source)):
        arm=ARMS[mode];plan=read(root/"manifest.json");report=read(root/"summary.json")
        if plan!=make_plan(mode,provenance,vocab,cfg,ar11) or report["plan"]!=plan or report["status"]!="complete":
            raise ValueError("AR15 incomplete/mismatched arm")
        ckpath=root/f"{arm}.pt";fit=read(root/f"{arm}-fit.json")
        if digest(ckpath)!=fit["checkpoint_sha256"] or fit!=report["training"][arm]:
            raise ValueError("AR15 checkpoint differs")
        h=read(root/"training-history.json")["updates"]
        latest=torch.load(root/"latest.pt",map_location="cpu",weights_only=True)
        if latest["history"]!=h or latest["plan"]!=plan or latest["updates"]!=cfg["updates"]:
            raise ValueError("AR15 final training state differs")
        model,ck=driver.load_entity(ckpath,arm,vocab,fit["checkpoint_sha256"])
        if (ck["training_plan_sha256"]!=canonical(plan) or ck["init_sha256"]!=INIT_SHA
                or set(ck["train_seeds"])!=training_seeds(ar11,dataset,cfg)
                or ck["validation_seeds"]!=dataset["validation_seeds"] or ck["updates"]!=cfg["updates"]
                or any(not torch.equal(t,latest["model"]["policy."+k]) for k,t in ck["state"].items())):
            raise ValueError("AR15 actor export differs")
        if fit!=dict(checkpoint_sha256=digest(ckpath),parameters=sum(p.numel() for p in model.parameters()),
                     **history_fit(h,ar11,ar13,cfg,mode=="balance")):
            raise ValueError("AR15 training receipt differs")
        training[arm]=fit
        baselines[mode]=ar9.eval_rows(root,"G2",seeds);evaluated[arm]=ar9.eval_rows(root,arm,seeds)
        e,c=driver.summarize({"G2":baselines[mode],arm:evaluated[arm]},seeds,(("G2",arm),))
        if e!=report["evaluation"] or c!=report["comparisons"]:raise ValueError("AR15 saved runs differ")
    evaluated["G2"]=baselines["fixed"]
    disagreements=sum(a["outcome"]!=b["outcome"] for a,b in zip(baselines["fixed"],baselines["balance"],strict=True)
                      if a["outcome"] in ("won","lost") and b["outcome"] in ("won","lost"))
    if disagreements:raise ValueError("AR15 repeated G2 baseline differs")
    e,c=driver.summarize(evaluated,seeds,CONTRASTS)
    tiny={arm:{k:v for k,v in fit.items() if k!="per_update"} for arm,fit in training.items()}
    result=dict(status="complete",schema="entity-ar15-gradient-norm-comparison-v1",primary_comparison="N3_minus_F3",
                primary_metric="whole_run_wins",eval_prefix="AR15E",planned_seeds=EVAL,baseline_source="fixed",
                baseline_repeated_known_disagreements=disagreements,training=tiny,evaluation=e,comparisons=c,
                approx_complete_pair_95ci_pp=ar12.paired_ci(c))
    args.out.mkdir(parents=True,exist_ok=True);write_json(args.out/"summary.json",result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("fixed","balance","compare"),required=True)
    for k in (*PRIOR,"payload","upstream","game-bin","dotnet","out","fixed15-source","balance15-source"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--max-hours",type=float,default=6)
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours<0:p.error("Invalid time budget")
    for k in (*PRIOR,"payload","upstream","game-bin","dotnet"):
        name=k.replace("-","_");setattr(args,name,getattr(args,name).resolve(strict=True))
    for k in ("out","fixed15_source","balance15_source"):setattr(args,k,getattr(args,k).resolve())
    protected=[getattr(args,k.replace("-","_")) for k in PRIOR]
    protected.extend(getattr(args,mode+"15_source") for mode in ARMS if mode!=args.mode)
    if any(args.out==r.parent or r.parent in args.out.parents or args.out in r.parents for r in protected):
        p.error("AR15 cannot overwrite source experiments")
    args.prefix,args.eval_count="AR4",2048
    args.student_device=args.teacher_device="cuda"
    args.envs,args.engine_timeout,args.combat_stride=4,45,3
    args.teacher=args.payload/"ironclad_ema_v24782.pt";args.init=args.payload/"student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip()!="v0.114.0":
        raise ValueError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin),ALPHADEFECT_DOTNET=str(args.dotnet),TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0]=[str(args.upstream/"python"),str(args.upstream/"tools"),str(args.payload)]
    import torch
    from torch import nn
    from sts2_rl.student import vocabulary_hash
    from scripts.train_alphadefect_ppo import run_lock,write_json
    from scripts.study_teacher_guidance import BudgetElapsed
    torch.set_num_threads(2)
    vocab=vocabulary_hash(args.upstream/"engine/catalog/vocab.txt")
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        progress=args.out/"progress.json"
        try:
            driver,ar7,ar9,ar11,ar12,ar13,initial,dataset,replay,cfg,provenance=load_sources(args,vocab,args.mode!="compare")
            if args.mode=="compare":
                compare(args,driver,ar9,ar11,ar12,ar13,vocab,provenance,cfg,dataset);return
            torch.zeros(1,device="cuda");torch.cuda.synchronize()
            plan=make_plan(args.mode,provenance,vocab,cfg,ar11)
            ar9.smoke(args,ar7,initial,cfg)
            probe=deepcopy(initial).to(args.student_device).train()
            ce=ar11.replay_backward(driver,probe,replay.batch(2*ar11.ACTOR_STEPS),torch.device(args.student_device),weight=BASE_WEIGHT)
            # Exercise actual replay gradient tensors on the GPU, with a synthetic
            # actor component giving a known 0.05 base ratio. No optimizer step.
            teacher=[p.grad for p in probe.parameters()]
            ppo=[None if g is None else 20*g for g in teacher]
            mixed,diagnostic=mix(ar13,ppo,teacher,True)
            if diagnostic["teacher_to_ppo_ratio"] is None or not math.isclose(
                    diagnostic["teacher_to_ppo_ratio"],TARGET,rel_tol=1e-5,abs_tol=1e-7):
                raise ValueError("AR15 actual gradient norm smoke differs")
            nn.utils.clip_grad_norm_(probe.parameters(),cfg["max_gradient_norm"],error_if_nonfinite=True)
            del probe,teacher,ppo,mixed
            torch.cuda.empty_cache()
            print(f"AR15 actual cached replay smoke passed: CE={ce:.5f}; ratio={diagnostic['teacher_to_ppo_ratio']:.5f}",flush=True)
            if args.preflight:return
            ar11.checked_write(args.out/"manifest.json",plan,write_json)
            args.prefix,args.eval_count="AR15",EVAL
            args.deadline=monotonic()+3600*args.max_hours if args.max_hours else None
            model,fit=run_online(args,driver,ar7,ar9,ar11,ar13,initial,vocab,plan,replay,dataset)
            del replay;torch.cuda.empty_cache()
            arm=plan["arm"]
            e,c=driver.evaluate(args,{"G2":initial,arm:model},(("G2",arm),))
            result=dict(status="complete",plan=plan,training={arm:fit},evaluation=e,comparisons=c,
                        eval_prefix="AR15E",planned_seeds=EVAL)
            write_json(args.out/"summary.json",result);write_json(progress,dict(status="complete"))
            print(json.dumps(result,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="paused"))
            print("Budget reached; resume the same mode. Incomplete update discarded.",flush=True)
        except BaseException:
            if not args.preflight:write_json(progress,dict(read(progress) if progress.exists() else {},status="failed"))
            raise


if __name__=="__main__":
    main()
