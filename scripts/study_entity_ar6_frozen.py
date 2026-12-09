"""AR6 frozen C0/C1/B1 independent holdout. Never trains or queries teacher."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import monotonic

AR4_SHA = "94e3556d975ddde1a130fb33f4c4e9c17753a284a7a608824c39e0b602f8ad0d"
AR5_SHA = "09c866f8aaf10aea499c495ebaa63104582c7bc5da5cff9246c0e75dd675b352"
AR4_SUMMARY_SHA = "b853d71f05f794275ecf90f8265fe8d9bef97a10fa719d7e2dabe585d8f3c5fe"
ENGINE = "09946546a88df0f2a58e7f86143b6485da1864e4ad510775e0abf8840ee635c5"
VOCAB = "f11d26d6589a369ecf52f00d69521f3cc302df152afb0f18588322ad6ce1161a"
FROZEN = {
    "B1": "c059020d11032ee3e929c11c2c7a22513ef675495feb6a86e55ae4da9ebc2514",
    "C0": "4f7eec3ab5483258db15ec2ffd6c7f3bc0b531733ed6e0ae2bd971781ee9943f",
    "C1": "e0bb57106090af2b1bbd15fef7d84151ec35de79f05c3cd947435061a0379775",
}
UPSTREAM_FROZEN = {
    "A3": "03961374d6188a6de4775fde26c591cb46f05d8a4ae86e8459f05078ca25d414",
    "B0": "390beb9c7911f40aa5b896ea33c2732de28f8d8128ff2d04835e4a53ea49b9ed",
    "B1": FROZEN["B1"],
}
SOURCES = {
    "C0": dict(collector="A3",
        dataset_sha256="da07b9886ea634e0dc6b31c81bde46199eaa14c72d6812e79f91dd0b8dd838c0",
        internal_checkpoint_sha256="afa7865a850f9d68d970b842a0c06737c7784d0853e6d2d9326639895e32656a"),
    "C1": dict(collector="B1",
        dataset_sha256="cc8f7181f10c0beea83530d82afc406df2f67768d91cdf7387c973f6e4e643f7",
        internal_checkpoint_sha256="de6f2819c2f354aed8880319579492b8e30e1bcebb00e3ba20a3c9f6a7eff66a"),
}
SEEDS = 2048

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def frozen_module(path,sha,name):
    if digest(path)!=sha: raise RuntimeError(f"Frozen driver mismatch: {path}")
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

def verify_ar5(plan, report, provenance):
    expected=dict(schema="ar5-matched-trajectory-refresh-v1",driver_sha256=AR5_SHA,
                  ar4_driver_sha256=AR4_SHA,ar4_summary_sha256=AR4_SUMMARY_SHA,
                  source_provenance=provenance,engine_sha256=ENGINE,vocabulary_sha256=VOCAB,
                  frozen_checkpoints=UPSTREAM_FROZEN,init=FROZEN["B1"],
                  collectors={"C0":"A3","C1":"B1"},collect_prefix="AR5S",
                  validation_prefix="AR5VS",eval_prefix="AR5E",collect_count=128,
                  validation_count=32,planned_seeds=512,fit_updates=4096,batch_size=64,
                  lr=1e-4,sample_quarters=[2,1,1],
                  source_slots=["teacher","old_student","new_matched_trajectory"],
                  envs=4,evaluation="greedy",primary_comparison="C1_minus_C0",
                  primary_metric="whole_run_wins",audit="source_qualified_not_new_mutation_test")
    if (report["plan"]!=plan or plan!=expected or report["status"]!="complete"
            or report["audit"]!=expected["audit"] or report["eval_prefix"]!="AR5E"
            or report["planned_seeds"]!=512 or report["primary_metric"]!="whole_run_wins"
            or report["primary_comparison"]!="C1_minus_C0"):
        raise RuntimeError("Reported AR5 manifest or status mismatch")
    for arm,w,a2,a3 in (("B1",172,383,250),("C0",189,389,246),("C1",215,387,279)):
        r=report["evaluation"][arm]
        if (r["complete"],r["unknown"],r["outcomes"]["won"],r["outcomes"]["lost"],r["act2"],r["act3"])!=(512,0,w,512-w,a2,a3):
            raise RuntimeError(f"AR5 result mismatch: {arm}")
    for contrast,g,l in (("C1_minus_C0",91,65),("C0_minus_B1",95,78),("C1_minus_B1",106,63)):
        r=report["comparisons"][contrast]["wins"]
        if (r["complete_pairs"],r["unknown_pairs"],r["gained"],r["lost"])!=(512,0,g,l):
            raise RuntimeError(f"AR5 paired comparison mismatch: {contrast}")
    for arm,source in SOURCES.items():
        t=report["training"][arm]
        if (t["checkpoint_sha256"]!=FROZEN[arm] or t["updates"]!=4096 or t["parameters"]!=387521
                or any(t[k]!=v for k,v in source.items())):
            raise RuntimeError(f"AR5 checkpoint provenance mismatch: {arm}")

def check_seeds(ar1,ar3):
    groups=[ar1["train_seeds"],ar1["validation_seeds"],ar3["new_train_seeds"]]
    groups += [[f"{prefix}{i:06X}" for i in range(n)] for prefix,n in
              (("AR1E",256),("AR2E",2048),("AR3E",512),("AR3A",4),("AR3Q",8),
               ("AR3VS",32),("AR4E",2048),("AR5S",128),("AR5VS",32),("AR5E",512),("AR6E",SEEDS))]
    seen=set()
    for group in groups:
        if len(set(group))!=len(group) or seen.intersection(group):
            raise RuntimeError("AR6 seed collision")
        seen.update(group)
    return set(groups[-4]),set(groups[-3])

def check_dataset(dataset,arm,old_train,old_val,new_train,new_val):
    spec=SOURCES[arm]
    if (canonical(dataset)!=spec["dataset_sha256"]
            or dataset["collector"]!=spec["collector"]
            or dataset["collector_sha256"]!=UPSTREAM_FROZEN[spec["collector"]]
            or dataset["init_sha256"]!=FROZEN["B1"]
            or set(dataset["old_train_seeds"])!=old_train
            or set(dataset["new_train_seeds"])!=new_train
            or set(dataset["validation_seeds"])!=old_val|new_val):
        raise RuntimeError(f"AR5 dataset mismatch: {arm}")

def verify_export(ck,arm,old_train,old_val,new_train,new_val):
    spec=SOURCES[arm]
    if (ck["updates"]!=4096 or ck["init_sha256"]!=FROZEN["B1"]
            or ck["data_sha256"]!=spec["dataset_sha256"]
            or ck["collector_sha256"]!=UPSTREAM_FROZEN[spec["collector"]]
            or ck["internal_checkpoint_sha256"]!=spec["internal_checkpoint_sha256"]
            or set(ck["train_seeds"])!=old_train|new_train
            or set(ck["validation_seeds"])!=old_val|new_val):
        raise RuntimeError(f"AR5 exported model metadata mismatch: {arm}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","dagger-source","replication-source","ar5-source","payload","upstream","game-bin","dotnet","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--max-hours",type=float,default=6)
    p.add_argument("--preflight",action="store_true")
    args=p.parse_args()
    for k in ("source","dagger_source","replication_source","ar5_source","payload","upstream","game_bin","dotnet"):
        setattr(args,k,getattr(args,k).resolve(strict=True))
    args.out=args.out.resolve()
    if any(args.out==x or x in args.out.parents for x in
           (args.source.parent,args.dagger_source.parent,args.replication_source.parent,args.ar5_source.parent)):
        raise RuntimeError("AR6 must not write into previous experiments")
    args.mode="confirm"
    args.prefix,args.eval_count="AR4",2048
    args.student_device="cuda"
    args.envs,args.engine_timeout,args.combat_stride=4,45,3
    args.teacher=args.payload/"ironclad_ema_v24782.pt"
    args.init=args.payload/"student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip()!="v0.114.0":
        raise RuntimeError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin),ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0]=[str(args.upstream/"python"),str(args.upstream/"tools"),str(args.payload)]
    import torch
    from sts2_rl.student import vocabulary_hash
    from scripts.train_alphadefect_ppo import run_lock,write_json
    from scripts.study_teacher_guidance import BudgetElapsed
    torch.set_num_threads(2)
    vocab=vocabulary_hash(args.upstream/"engine/catalog/vocab.txt")
    if vocab!=VOCAB: raise RuntimeError("Vocabulary mismatch")
    ar4=frozen_module(args.replication_source.parent/f"driver-{AR4_SHA}.py",AR4_SHA,"_ar4_frozen")
    driver=ar4.frozen_driver(args.dagger_source)
    policies,provenance=ar4.load_sources(args,vocab,driver)
    if digest(args.replication_source/"summary.json")!=AR4_SUMMARY_SHA:
        raise RuntimeError("AR4 source summary mismatch")
    ar5_driver=args.ar5_source.parent/f"driver-{AR5_SHA}.py"
    if digest(ar5_driver)!=AR5_SHA:
        raise RuntimeError("AR5 training driver mismatch")
    ar5_plan=read(args.ar5_source/"manifest.json")
    ar5_report=read(args.ar5_source/"summary.json")
    verify_ar5(ar5_plan,ar5_report,provenance)
    ar1=read(args.source/"dataset.json")
    ar3=read(args.dagger_source/"dataset.json")
    new_train,new_val=check_seeds(ar1,ar3)
    old_train,old_val=set(ar1["train_seeds"]),set(ar1["validation_seeds"])
    models={"B1":policies["B1"]}
    for arm,spec in SOURCES.items():
        branch=args.ar5_source/arm
        dataset=read(branch/"dataset.json")
        check_dataset(dataset,arm,old_train,old_val,new_train,new_val)
        if digest(branch/"B1.pt")!=spec["internal_checkpoint_sha256"]:
            raise RuntimeError(f"AR5 internal checkpoint mismatch: {arm}")
        export=read(branch/"export.json")
        if export!={"checkpoint_sha256":FROZEN[arm],"internal_checkpoint_sha256":spec["internal_checkpoint_sha256"]}:
            raise RuntimeError(f"AR5 export receipt mismatch: {arm}")
        model,ck=driver.load_entity(args.ar5_source/f"{arm}.pt",arm,vocab,FROZEN[arm])
        verify_export(ck,arm,old_train,old_val,new_train,new_val)
        models[arm]=model
    del policies
    torch.zeros(1,device="cuda"); torch.cuda.synchronize()
    print("AR6 preflight passed: all source manifests, checkpoints and CUDA verified.",flush=True)
    if args.preflight: return
    args.prefix,args.eval_count="AR6",SEEDS
    args.deadline=monotonic()+args.max_hours*3600 if args.max_hours else None
    plan=dict(schema="ar6-frozen-dagger-confirm-v1",driver_sha256=digest(Path(__file__)),
              checkpoints=FROZEN,engine_sha256=ENGINE,vocabulary_sha256=vocab,
              ar5_driver_sha256=AR5_SHA,ar5_summary_sha256=digest(args.ar5_source/"summary.json"),
              ar5_manifest_sha256=canonical(ar5_plan),ar5_sources=SOURCES,
              ar4_summary_sha256=AR4_SUMMARY_SHA,source_provenance=provenance,
              evaluation="greedy",eval_prefix="AR6E",planned_seeds=SEEDS,envs=args.envs,
              student_device=args.student_device,engine_timeout=args.engine_timeout,
              primary_comparison="C1_minus_C0",primary_metric="whole_run_wins")
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        manifest=args.out/"manifest.json"
        if manifest.exists() and read(manifest)!=plan:
            raise RuntimeError("AR6 manifest changed; resume only same protocol")
        if not manifest.exists(): write_json(manifest,plan)
        progress=args.out/"progress.json"
        try:
            evaluation,comparisons=driver.evaluate(args,models,(("C0","C1"),("B1","C1"),("B1","C0")))
            result=dict(status="complete",audit="source_qualified_not_new_mutation_test",
                        evaluation=evaluation,comparisons=comparisons,plan=plan,
                        primary_comparison=plan["primary_comparison"],primary_metric=plan["primary_metric"],
                        eval_prefix="AR6E",planned_seeds=SEEDS)
            write_json(args.out/"summary.json",result)
            write_json(progress,dict(status="complete"))
            print(json.dumps(result,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="paused"))
            print("Budget reached; same command resumes saved batches.",flush=True)
        except BaseException:
            write_json(progress,dict(read(progress) if progress.exists() else {},status="failed"))
            raise

if __name__=="__main__":
    main()
