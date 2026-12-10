"""AR13: matched continuation from J1, measuring/projecting teacher gradients."""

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

import torch
from torch import nn
from torch.distributions import Categorical


AR12_SHA = "360a7ab545c0e49a87e35fb3e70a8c5a93fea8a2d50a86f05a8c8c5f03ef91a1"
J1_SHA = "4b5fb01547a3b5202b8e6c9e968de1042a7daa99bca276e1877a10b1fc5fd133"
ARMS = {"fixed":"F2", "project":"G2"}
EVAL = 1024
CONTRASTS = (("F2","G2"),("J1","G2"),("J1","F2"))
SEED = 20261212


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def frozen_ar12(path):
    if digest(path)!=AR12_SHA:
        raise ValueError("AR12 driver differs")
    spec=importlib.util.spec_from_file_location("_frozen_ar12",path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def verify_ar12(report):
    expected=dict(status="complete",primary_comparison="J1_minus_R1",primary_metric="whole_run_wins",
                  eval_prefix="AR12E",planned_seeds=2048)
    if any(report.get(k)!=v for k,v in expected.items()):
        raise ValueError("AR12 source comparison differs")
    for arm,w,l,u,a2,a3 in (("L1",947,1101,0,1592,1180),("R1",942,1105,1,1591,1170),
                            ("T1",935,1113,0,1576,1190),("J1",995,1053,0,1600,1219)):
        r=report["evaluation"][arm]
        outcomes={"won":w,"lost":l}
        if u:outcomes["truncated"]=u
        if (r["outcomes"],r["complete"],r["unknown"],r["act2"],r["act3"])!=(outcomes,2048-u,u,a2,a3):
            raise ValueError(f"AR12 result differs: {arm}")
    for arm,g,l,u in (("J1_minus_R1",355,303,1),("J1_minus_T1",379,319,0),("J1_minus_L1",335,287,0),
                      ("R1_minus_L1",284,288,1),("T1_minus_L1",334,346,0)):
        r=report["comparisons"][arm]["wins"]
        if tuple(r[k] for k in ("complete_pairs","unknown_pairs","gained","lost"))!=(2048-u,u,g,l):
            raise ValueError(f"AR12 paired result differs: {arm}")


def load_sources(args,vocab,need_data):
    ar12=frozen_ar12(args.ar12_source.parent/f"driver-{AR12_SHA}.py")
    driver,models,provenance,histories=ar12.load_sources(args,vocab)
    expected=dict(schema="entity-ar12-frozen-loss-confirm-v1",driver_sha256=AR12_SHA,
                  source_provenance=provenance,checkpoints=ar12.FROZEN,vocabulary_sha256=vocab,
                  audit="source_qualified_not_new_mutation_test",evaluation="greedy",eval_prefix="AR12E",
                  planned_seeds=2048,envs=4,engine_timeout=45,primary_comparison="J1_minus_R1",
                  primary_metric="whole_run_wins")
    plan,report=read(args.ar12_source/"manifest.json"),read(args.ar12_source/"summary.json")
    if plan!=expected or report["plan"]!=plan or report["ar11_history"]!=histories:
        raise ValueError("AR12 source provenance differs")
    verify_ar12(report)
    ar11,ar7,ar9=(sys.modules[f"_frozen_ar{i}"] for i in (11,7,9))
    seeds=[f"AR12E{i:06X}" for i in range(2048)]
    evaluated={a:ar9.eval_rows(args.ar12_source,a,seeds) for a in ar12.FROZEN}
    e,c=driver.summarize(evaluated,seeds,ar12.CONTRASTS)
    if (e!=report["evaluation"] or c!=report["comparisons"]
            or ar12.paired_ci(c)!=report["approx_complete_pair_95ci_pp"]):
        raise ValueError("AR12 saved runs differ")
    original=read(args.source/"dataset.json")
    base_prov={k:v for k,v in provenance.items() if k not in
               ("ar11_driver_sha256","ar11_corpus","ar11","ar11_comparison_sha256")}
    dataset,replay,corpus=ar11.load_shared(args,driver,original,base_prov,vocab,need_data)
    if corpus!=provenance["ar11_corpus"]:
        raise ValueError("AR13 replay source mismatch")
    cfg=dict(ar11.CFG)
    new_train=ar11.seed_group("AR13PT",cfg["updates"]*cfg["runs_per_update"])
    new_eval=ar11.seed_group("AR13E",EVAL)
    old=set(dataset["old_train_seeds"]+dataset["new_train_seeds"]+dataset["validation_seeds"])
    old.update(read(args.dagger_source/"dataset.json")["new_train_seeds"])
    if new_train&new_eval or (new_train|new_eval)&old:
        raise ValueError("AR13 seed collision")
    return driver,ar7,ar9,ar11,ar12,models["J1"],dataset,replay,cfg,dict(
        provenance,ar12_driver_sha256=AR12_SHA,ar12_manifest_sha256=canonical(plan),
        ar12_summary_sha256=digest(args.ar12_source/"summary.json"))


def mix_gradients(ppo,teacher,project):
    """Teacher is already lambda-weighted; project only its component opposing PPO.

    The detached critic is not included. A missing gradient is distinct from a
    zero gradient for optimizer semantics. All reported norms are pre-clipping.
    """
    pairs=[(p,t) for p,t in zip(ppo,teacher,strict=True) if p is not None or t is not None]
    if not pairs:raise ValueError("No actor gradient")
    pflat=torch.cat([(p if p is not None else torch.zeros_like(t)).reshape(-1) for p,t in pairs])
    tflat=torch.cat([(t if t is not None else torch.zeros_like(p)).reshape(-1) for p,t in pairs])
    p2,t2,dot=(float(x) for x in torch.stack((pflat.dot(pflat),tflat.dot(tflat),pflat.dot(tflat))).tolist())
    if not all(math.isfinite(v) for v in (p2,t2,dot)):
        raise RuntimeError("Nonfinite component gradients")
    pn,tn=math.sqrt(p2),math.sqrt(t2)
    cosine=max(-1.,min(1.,dot/(pn*tn))) if pn>0 and tn>0 else None
    conflict=cosine is not None and dot<0
    coefficient=dot/p2 if project and conflict else 0.
    # (g_PPO + g_T) - min(0, dot(g_PPO,g_T)/||g_PPO||²) g_PPO.
    # Apply the correction to the teacher component only.
    mixed=[]
    for p,t in zip(ppo,teacher,strict=True):
        if p is None:mixed.append(t)
        elif t is None:mixed.append(p*(1-coefficient) if coefficient else p)
        else:mixed.append(p+t-p*coefficient if coefficient else p+t)
    retained=math.sqrt(max(0.,t2-2*coefficient*dot+coefficient**2*p2))
    return mixed,dict(ppo_norm=pn,weighted_teacher_norm=tn,teacher_to_ppo_ratio=tn/pn if pn>0 else None,
                      cosine=cosine,conflict=conflict,projected=bool(project and conflict),
                      retained_weighted_teacher_norm=retained,
                      ppo_dot_teacher=dot,ppo_dot_applied_teacher=dot-coefficient*p2)


def gradient_replay(ar11,driver,policy,examples,device,project):
    params=list(policy.parameters())
    ppo=[p.grad for p in params]
    for p in params:p.grad=None
    ce=ar11.replay_backward(driver,policy,examples,device,weight=ar11.TEACHER_WEIGHT)
    teacher=[p.grad for p in params]
    mixed,record=mix_gradients(ppo,teacher,project)
    for p,g in zip(params,mixed,strict=True):p.grad=g
    record["teacher_ce"]=ce
    return ce,record


def gradient_summary(rows):
    if not rows:return None
    cos=[r["cosine"] for r in rows if r["cosine"] is not None]
    ratios=[r["teacher_to_ppo_ratio"] for r in rows if r["teacher_to_ppo_ratio"] is not None]
    return dict(steps=len(rows),defined_cosines=len(cos),conflicts=sum(r["conflict"] for r in rows),
                conflict_fraction=sum(r["conflict"] for r in rows)/len(cos) if cos else None,
                projected_steps=sum(r["projected"] for r in rows),
                mean_cosine=mean(cos) if cos else None,median_cosine=median(cos) if cos else None,
                median_teacher_to_ppo_ratio=median(ratios) if ratios else None,
                mean_ppo_norm=mean(r["ppo_norm"] for r in rows),
                mean_weighted_teacher_norm=mean(r["weighted_teacher_norm"] for r in rows),
                mean_retained_weighted_teacher_norm=mean(r["retained_weighted_teacher_norm"] for r in rows),
                mean_global_clip_factor=mean(r["global_clip_factor"] for r in rows),
                global_clipped_steps=sum(r["global_clip_factor"]<1 for r in rows),
                mean_teacher_ce=mean(r["teacher_ce"] for r in rows))


def joint_update(ar7,ar11,driver,model,reference,opt,samples,cfg,update,replay,project,warmup=False,budget=None):
    """AR11 objective; only the detached actor-gradient mixing rule varies."""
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
                if not torch.isfinite(loss):raise RuntimeError("AR13 nonfinite PPO loss")
                (loss*len(group)/len(inds)).backward()
                with torch.no_grad():
                    kl=(ratio-1-lr).mean()
                    clipped=((ratio-1).abs()>cfg["clip"]).float().mean()
                    totals+=len(group)*torch.stack((actor,critic,entropy,anchor,kl,clipped))
                count+=len(group)
            if not warmup:
                # Identical replay index schedule across arms, offset from AR11.
                index=ar11.ACTOR_STEPS+(update-cfg["critic_warmup_updates"])*steps+step
                _,r=gradient_replay(ar11,driver,model.policy,replay.batch(index),device,project)
            norm=nn.utils.clip_grad_norm_(model.parameters(),cfg["max_gradient_norm"],error_if_nonfinite=True)
            if not warmup:
                r["global_clip_factor"]=min(1.,cfg["max_gradient_norm"]/(float(norm)+1e-6))
                gradients.append(r)
            opt.step();step+=1
    if warmup and any(not torch.equal(p,q) for p,q in zip(model.policy.parameters(),reference.parameters(),strict=True)):
        raise ValueError("Actor changed in AR13 warmup")
    result=dict(zip(("policy_loss","value_loss","entropy","anchor_kl","approx_kl","clip_fraction"),
                    (totals/count).tolist(),strict=True))
    result.update(teacher_ce=mean(r["teacher_ce"] for r in gradients) if gradients else None,
                  teacher_samples=len(gradients)*ar11.REPLAY_BATCH,optimizer_steps=step,
                  gradient=gradient_summary(gradients))
    return result,gradients


def make_plan(mode,provenance,vocab,cfg,ar11):
    return dict(schema="entity-ar13-gradient-ablation-v1",driver_sha256=digest(Path(__file__)),mode=mode,
                arm=ARMS[mode],source_provenance=provenance,init=J1_SHA,vocabulary_sha256=vocab,
                protocol=cfg,teacher_weight=ar11.TEACHER_WEIGHT,replay_batch=ar11.REPLAY_BATCH,
                replay_quarters=[2,1,1],replay_index_offset=ar11.ACTOR_STEPS,train_seed=SEED,
                gradient_rule="teacher_project_if_negative_dot" if mode=="project" else "sum",
                gradient_scope="actor_PPO_entropy_anchor_vs_weighted_teacher_CE_pre_global_clip",
                train_prefix="AR13PT",eval_prefix="AR13E",planned_seeds=EVAL,evaluation="greedy",
                envs=4,engine_timeout=45,audit="source_qualified_not_new_mutation_test",
                primary_comparison="G2_minus_F2",primary_metric="whole_run_wins")


def history_fit(history,ar11,cfg,project=None):
    if len(history)!=cfg["updates"]:raise ValueError("AR13 incomplete history")
    steps=cfg["samples_per_update"]//cfg["minibatch"]*cfg["epochs"]
    gradients=[]
    for i,r in enumerate(history):
        seeds=[f"AR13PT{k:06X}" for k in range(i*cfg["runs_per_update"],(i+1)*cfg["runs_per_update"])]
        if r["update"]!=i+1 or [x["seed"] for x in r["runs"]]!=seeds:
            raise ValueError("AR13 training seeds/history differ")
        expected_kind="critic-only" if i<cfg["critic_warmup_updates"] else "actor-critic"
        if (r["kind"]!=expected_kind or r["metrics"]["optimizer_steps"]!=steps
                or r["optimization_samples"]!=cfg["samples_per_update"]
                or r["outcomes"]!=dict(Counter(x["outcome"] for x in r["runs"]))
                or r["decisions"]!=sum(x["decisions"] for x in r["runs"])):
            raise ValueError("AR13 matched budget/history differs")
        gs=r["gradient_steps"]
        if len(gs)!=(steps if expected_kind=="actor-critic" else 0) or r["metrics"]["gradient"]!=gradient_summary(gs):
            raise ValueError("AR13 gradient records differ")
        for g in gs:
            if any(not math.isfinite(v) for v in g.values() if v is not None and not isinstance(v,bool)):
                raise ValueError("AR13 nonfinite gradient record")
            if project is not None and g["projected"]!=bool(project and g["conflict"]):
                raise ValueError("AR13 gradient mixing rule differs")
        if r["metrics"]["teacher_samples"]!=len(gs)*ar11.REPLAY_BATCH:
            raise ValueError("AR13 teacher budget differs")
        gradients.extend(gs)
    return dict(updates=len(history),actor_updates=sum(r["kind"]=="actor-critic" for r in history),
                actor_optimizer_steps=len(gradients),interactions=sum(r["decisions"] for r in history),
                optimization_samples=sum(r["optimization_samples"] for r in history),
                teacher_samples=len(gradients)*ar11.REPLAY_BATCH,
                outcomes=dict(sum((Counter(r["outcomes"]) for r in history),Counter())),
                gradient=gradient_summary(gradients),
                per_update=[dict(update=r["update"],outcomes=r["outcomes"],metrics=r["metrics"]) for r in history])


def run_online(args,driver,ar7,ar9,ar11,initial,vocab,plan,replay,dataset):
    from scripts.train_alphadefect_ppo import Engines,write_json
    from scripts.study_teacher_guidance import check_budget,progress
    from sts2_rl.entity_student import RAW_SCHEMA
    cfg=plan["protocol"];device=torch.device(args.student_device)
    reference=deepcopy(initial).to(device).eval().requires_grad_(False)
    torch.manual_seed(SEED)
    model=ar7.EntityActorCritic(deepcopy(initial)).to(device)
    opt=torch.optim.AdamW([dict(params=model.policy.parameters(),lr=cfg["learning_rate"]),
                            dict(params=model.value.parameters(),lr=cfg["value_learning_rate"])])
    latest=args.out/"latest.pt";n,history=0,[]
    if latest.exists():
        ck=torch.load(latest,map_location=device,weights_only=True)
        if ck["plan"]!=plan or not 0<=ck["updates"]<=cfg["updates"]:raise ValueError("AR13 resume differs")
        model.load_state_dict(ck["model"],strict=True);opt.load_state_dict(ck["optimizer"])
        n,history=ck["updates"],ck["history"]
        if len(history)!=n:raise ValueError("AR13 history differs")
        del ck
    if n<cfg["updates"]:
        with Engines(args,"ppo-training",args.envs) as engines:
            while n<cfg["updates"]:
                check_budget(args);progress(args,"ppo-fit",n,cfg["updates"])
                torch.manual_seed(SEED+n)
                start=n*cfg["runs_per_update"]
                seeds=[f"AR13PT{i:06X}" for i in range(start,start+cfg["runs_per_update"])]
                rows,samples=[],[]
                for offset in range(0,len(seeds),args.envs):
                    part,batch=ar7.collect_episodes(engines,seeds[offset:offset+args.envs],model,args,cfg)
                    rows.extend(part);samples.extend(batch)
                if [r["seed"] for r in rows]!=seeds:raise ValueError("AR13 training seed mismatch")
                outcomes=Counter(r["outcome"] for r in rows)
                if outcomes["won"]+outcomes["lost"]<cfg["minimum_complete_runs"]:
                    raise RuntimeError("Insufficient complete runs")
                kind=ar9.update_kind(n,outcomes,cfg)
                # A skipped actor update would invalidate the matched-step comparison.
                if kind=="skipped-homogeneous":raise RuntimeError("Homogeneous actor update; matched budget not satisfied")
                selected,unique=ar9.sample_budget(samples,cfg["samples_per_update"],n)
                torch.manual_seed(SEED+400+n)
                metrics,gradients=joint_update(ar7,ar11,driver,model,reference,opt,selected,cfg,n,replay,
                                               project=plan["mode"]=="project",warmup=kind=="critic-only",
                                               budget=lambda:check_budget(args))
                n+=1
                history.append(dict(update=n,kind=kind,outcomes=dict(outcomes),decisions=sum(r["decisions"] for r in rows),
                                    available_decisions=len(samples),optimization_samples=len(selected),
                                    unique_optimization_samples=unique,metrics=metrics,gradient_steps=gradients,runs=rows))
                driver.save_pt(latest,dict(plan=plan,updates=n,model=model.state_dict(),optimizer=opt.state_dict(),history=history))
                write_json(args.out/"training-history.json",dict(updates=history))
                progress(args,"ppo-fit",n,cfg["updates"])
                print(f"{plan['arm']} {n}/{cfg['updates']}: wins={outcomes['won']}/{len(rows)} gradient={metrics['gradient']}",flush=True)
                del samples,selected,batch
    counts=history_fit(history,ar11,cfg,plan["mode"]=="project")
    arm=plan["arm"];path=args.out/f"{arm}.pt";receipt=args.out/f"{arm}-fit.json"
    train=set(dataset["old_train_seeds"]+dataset["new_train_seeds"])|ar11.seed_group("AR13PT",cfg["updates"]*cfg["runs_per_update"])
    if receipt.exists():
        fit=read(receipt)
        if fit!=dict(checkpoint_sha256=digest(path),parameters=sum(p.numel() for p in model.policy.parameters()),**counts):
            raise ValueError("AR13 export receipt differs")
    else:
        driver.save_pt(path,dict(schema=RAW_SCHEMA,arm=arm,vocab_sha256=vocab,architecture="attention",width=64,layers=2,
                                updates=n,init_sha256=J1_SHA,training_plan_sha256=canonical(plan),
                                train_seeds=sorted(train),validation_seeds=dataset["validation_seeds"],
                                state={k:v.detach().cpu() for k,v in model.policy.state_dict().items()}))
        fit=dict(checkpoint_sha256=digest(path),parameters=sum(p.numel() for p in model.policy.parameters()),**counts)
        write_json(receipt,fit)
    exported,ck=driver.load_entity(path,arm,vocab,fit["checkpoint_sha256"])
    if any(not torch.equal(t,model.policy.state_dict()[k].cpu()) for k,t in ck["state"].items()):
        raise ValueError("AR13 checkpoint export differs")
    return exported,fit


def compare(args,driver,ar9,ar11,ar12,vocab,provenance,cfg,dataset):
    from scripts.train_alphadefect_ppo import write_json
    seeds=[f"AR13E{i:06X}" for i in range(EVAL)]
    evaluated,baselines,training={},{},{}
    for mode,root in (("fixed",args.fixed_source),("project",args.project_source)):
        arm=ARMS[mode];plan=read(root/"manifest.json");report=read(root/"summary.json")
        if (plan!=make_plan(mode,provenance,vocab,cfg,ar11) or report["plan"]!=plan or report["status"]!="complete"):
            raise ValueError("AR13 incomplete/mismatched arm")
        ckpath=root/f"{arm}.pt";fit=read(root/f"{arm}-fit.json")
        if digest(ckpath)!=fit["checkpoint_sha256"] or fit!=report["training"][arm]:raise ValueError("AR13 checkpoint differs")
        h=read(root/"training-history.json")["updates"]
        latest=torch.load(root/"latest.pt",map_location="cpu",weights_only=True)
        if latest["history"]!=h or latest["plan"]!=plan or latest["updates"]!=cfg["updates"]:
            raise ValueError("AR13 final training state differs")
        model,ck=driver.load_entity(ckpath,arm,vocab,fit["checkpoint_sha256"])
        expected_train=ar11.seed_group("AR13PT",cfg["updates"]*cfg["runs_per_update"])|set(dataset["old_train_seeds"]+dataset["new_train_seeds"])
        if (ck["training_plan_sha256"]!=canonical(plan) or ck["init_sha256"]!=J1_SHA
                or set(ck["train_seeds"])!=expected_train or ck["validation_seeds"]!=dataset["validation_seeds"]
                or ck["updates"]!=cfg["updates"] or any(not torch.equal(t,latest["model"]["policy."+k]) for k,t in ck["state"].items())):
            raise ValueError("AR13 actor export differs")
        if fit!=dict(checkpoint_sha256=digest(ckpath),parameters=sum(p.numel() for p in model.parameters()),**history_fit(h,ar11,cfg,mode=="project")):
            raise ValueError("AR13 training receipt differs")
        training[arm]=fit
        baselines[mode]=ar9.eval_rows(root,"J1",seeds)
        evaluated[arm]=ar9.eval_rows(root,arm,seeds)
        e,c=driver.summarize({"J1":baselines[mode],arm:evaluated[arm]},seeds,(("J1",arm),))
        if e!=report["evaluation"] or c!=report["comparisons"]:raise ValueError("AR13 saved runs differ")
    evaluated["J1"]=baselines["fixed"]
    disagreements=sum(a["outcome"]!=b["outcome"] for a,b in zip(baselines["fixed"],baselines["project"],strict=True)
                      if a["outcome"] in ("won","lost") and b["outcome"] in ("won","lost"))
    if disagreements:raise ValueError("AR13 repeated J1 baseline differs")
    e,c=driver.summarize(evaluated,seeds,CONTRASTS)
    tiny={arm:{k:v for k,v in fit.items() if k!="per_update"} for arm,fit in training.items()}
    result=dict(status="complete",schema="entity-ar13-gradient-comparison-v1",primary_comparison="G2_minus_F2",
                primary_metric="whole_run_wins",eval_prefix="AR13E",planned_seeds=EVAL,baseline_source="fixed",
                baseline_repeated_known_disagreements=disagreements,training=tiny,evaluation=e,comparisons=c,
                approx_complete_pair_95ci_pp=ar12.paired_ci(c))
    args.out.mkdir(parents=True,exist_ok=True);write_json(args.out/"summary.json",result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("fixed","project","compare"),required=True)
    prior=("source","dagger-source","replication-source","ar5-source","ar6-source","ar7-dagger","ar7-ppo",
           "ar8-confirm","ar8-diagnose","low-source","high-source","ar9-compare","ar10-source",
           "corpus-source","ppo-source","replay-source","hybrid-source","ar11-compare","ar12-source")
    for k in (*prior,"payload","upstream","game-bin","dotnet","out","fixed-source","project-source"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--max-hours",type=float,default=6)
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    if not math.isfinite(args.max_hours) or args.max_hours<0:p.error("Invalid time budget")
    for k in (*prior,"payload","upstream","game-bin","dotnet"):
        name=k.replace("-","_");setattr(args,name,getattr(args,name).resolve(strict=True))
    for k in ("out","fixed_source","project_source"):setattr(args,k,getattr(args,k).resolve())
    protected=[getattr(args,k.replace("-","_")) for k in prior]
    protected.extend(getattr(args,mode+"_source") for mode in ARMS if mode!=args.mode)
    if any(args.out==r.parent or r.parent in args.out.parents or args.out in r.parents for r in protected):
        p.error("AR13 cannot overwrite source experiments")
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
    driver,ar7,ar9,ar11,ar12,initial,dataset,replay,cfg,provenance=load_sources(args,vocab,args.mode!="compare")
    if args.mode=="compare":compare(args,driver,ar9,ar11,ar12,vocab,provenance,cfg,dataset);return
    torch.zeros(1,device="cuda");torch.cuda.synchronize()
    plan=make_plan(args.mode,provenance,vocab,cfg,ar11)
    ar9.smoke(args,ar7,initial,cfg)
    probe=deepcopy(initial).to(args.student_device).train()
    ce=ar11.replay_backward(driver,probe,replay.batch(ar11.ACTOR_STEPS),torch.device(args.student_device))
    nn.utils.clip_grad_norm_(probe.parameters(),cfg["max_gradient_norm"],error_if_nonfinite=True)
    del probe
    torch.cuda.empty_cache()
    print(f"AR13 actual cached replay smoke passed: CE={ce:.5f}",flush=True)
    if args.preflight:return
    args.prefix,args.eval_count="AR13",EVAL
    args.deadline=monotonic()+3600*args.max_hours if args.max_hours else None
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        ar11.checked_write(args.out/"manifest.json",plan,write_json)
        progress=args.out/"progress.json"
        try:
            model,fit=run_online(args,driver,ar7,ar9,ar11,initial,vocab,plan,replay,dataset)
            del replay;torch.cuda.empty_cache()
            arm=plan["arm"]
            e,c=driver.evaluate(args,{"J1":initial,arm:model},(("J1",arm),))
            result=dict(status="complete",plan=plan,training={arm:fit},evaluation=e,comparisons=c,
                        eval_prefix="AR13E",planned_seeds=EVAL)
            write_json(args.out/"summary.json",result);write_json(progress,dict(status="complete"))
            print(json.dumps(result,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="paused"))
            print("Budget reached; resume the same mode. Incomplete update discarded.",flush=True)
        except BaseException:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="failed"))
            raise


if __name__=="__main__":
    main()
