"""AR5: matched-seed trajectory refresh, two equal-budget B1 continuations."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import monotonic

AR4_SHA = "94e3556d975ddde1a130fb33f4c4e9c17753a284a7a608824c39e0b602f8ad0d"
AR3_SHA = "d5256cabfa857c6fb436a2bf202c5ffaaffd14c349d7e49f9439fb2e38efd1d5"
FROZEN = {
    "A3": "03961374d6188a6de4775fde26c591cb46f05d8a4ae86e8459f05078ca25d414",
    "B0": "390beb9c7911f40aa5b896ea33c2732de28f8d8128ff2d04835e4a53ea49b9ed",
    "B1": "c059020d11032ee3e929c11c2c7a22513ef675495feb6a86e55ae4da9ebc2514",
}
ENGINE = "09946546a88df0f2a58e7f86143b6485da1864e4ad510775e0abf8840ee635c5"
VOCAB = "f11d26d6589a369ecf52f00d69521f3cc302df152afb0f18588322ad6ce1161a"
ARMS = {"C0": "A3", "C1": "B1"}
COLLECT, VALIDATE, UPDATES, BATCH, EVAL = 128, 32, 4096, 64, 512


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_frozen(path, sha, module_name):
    if digest(path) != sha:
        raise RuntimeError(f"Frozen driver mismatch: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def verify_ar4(report, provenance):
    p = report["plan"]
    if (report["status"] != "complete" or report["audit"] != "source_qualified_not_new_mutation_test"
            or p["schema"] != "entity-dagger-replication-v1"
            or p["checkpoints"] != FROZEN or p["engine_sha256"] != ENGINE
            or p["vocabulary_sha256"] != VOCAB or p["driver_sha256"] != AR4_SHA
            or p["provenance"] != provenance or p["evaluation"] != "greedy"
            or p["eval_prefix"] != "AR4E" or p["planned_seeds"] != 2048
            or report["primary_comparison"] != "B1_minus_B0"
            or report["primary_metric"] != "whole_run_wins"):
        raise RuntimeError("Expected completed AR4 replication not found")
    for arm, wins in (("A3", 416), ("B0", 478), ("B1", 669)):
        row = report["evaluation"][arm]
        if row["complete"] != 2048 or row["unknown"] != 0 or row["outcomes"]["won"] != wins:
            raise RuntimeError(f"AR4 outcome mismatch: {arm}")
    primary = report["comparisons"]["B1_minus_B0"]["wins"]
    if (primary["complete_pairs"], primary["unknown_pairs"], primary["gained"], primary["lost"]) != (2048, 0, 376, 185):
        raise RuntimeError("AR4 primary result differs")


def fresh_seeds(ar1, ar3):
    groups = [ar1["train_seeds"], ar1["validation_seeds"], ar3["new_train_seeds"]]
    groups += [[f"{prefix}{i:06X}" for i in range(n)] for prefix,n in
               (("AR3VS",32), ("AR1E",256), ("AR2E",2048), ("AR3E",512), ("AR4E",2048),
                ("AR3A",4), ("AR3Q",8), ("AR5S",COLLECT), ("AR5VS",VALIDATE), ("AR5E",EVAL))]
    seen = set()
    for group in groups:
        if len(set(group)) != len(group) or seen.intersection(group):
            raise RuntimeError("Training/validation/holdout seed collision")
        seen.update(group)
    return set(groups[-3]), set(groups[-2])


def checked_write(path, value, write_json):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f"Immutable manifest changed: {path}")
    else:
        write_json(path, value)


def fit_arm(args, driver, arm, initial, collector, original, vocab, new_train, new_val, teacher):
    from scripts.train_alphadefect_ppo import write_json
    from scripts.study_teacher_guidance import check_budget
    import torch
    a = copy.copy(args)
    a.out = args.out / arm
    a.out.mkdir(exist_ok=True)
    train_paths = driver.source_paths(a, original, "train")
    val_paths = driver.source_paths(a, original, "val")
    powers = driver.load_policy(a.init, vocab).power_ids
    collector.to(a.student_device).eval()
    try:
        train_paths["a3"] = driver.collect_cohort(a, "train-a3", "AR5S", COLLECT, teacher, collector)
        val_paths["a3"] = driver.collect_cohort(a, "validate-a3", "AR5VS", VALIDATE, teacher, collector)
    finally:
        collector.cpu()
    check_budget(a)
    training, th, tg, ts = driver.load_corpus(train_paths, powers)
    validation, vh, vg, vs = driver.load_corpus(val_paths, powers)
    old_train, old_val = set(original["train_seeds"]), set(original["validation_seeds"])
    if ts != old_train | new_train or vs != old_val | new_val:
        raise RuntimeError(f"{arm}: wrong corpus seed coverage")
    dataset = dict(train_hashes=th, val_hashes=vh, train_labels=dict(tg), validation_labels=dict(vg),
                   old_train_seeds=sorted(old_train), new_train_seeds=sorted(new_train),
                   validation_seeds=sorted(vs), collector=ARMS[arm],
                   collector_sha256=FROZEN[ARMS[arm]], init_sha256=FROZEN["B1"])
    checked_write(a.out/"dataset.json", dataset, write_json)
    # Reuse the byte-identical original B1 recipe for BOTH arms. Only its
    # initial checkpoint identity and the newly collected corpus change.
    # Separate directories prevent old internal arm names from colliding.
    frozen_before = driver.FROZEN.copy()
    try:
        driver.FROZEN["A3"] = FROZEN["B1"]
        model, result = driver.fit_continuation(a, "B1", copy.deepcopy(initial).cpu(),
                                                 training, validation, vocab, dataset)
    finally:
        driver.FROZEN.clear()
        driver.FROZEN.update(frozen_before)
    del training, validation
    path = a.out/"B1.pt"
    if digest(path) != result["checkpoint_sha256"] or result["updates"] != UPDATES or result["parameters"] != 387521:
        raise RuntimeError(f"{arm}: incorrect training output")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if (ck["init_sha256"] != FROZEN["B1"] or ck["data_sha256"] != canonical(dataset)
            or set(ck["train_seeds"]) != old_train | new_train or set(ck["validation_seeds"]) != old_val | new_val):
        raise RuntimeError(f"{arm}: incorrect checkpoint metadata")
    # Export the canonical external arm while preserving the original trainer's
    # internal checkpoint and resume metadata unchanged.
    export = args.out / (arm+".pt")
    receipt = a.out/"export.json"
    ck.update(arm=arm, collector_sha256=FROZEN[ARMS[arm]],
              internal_checkpoint_sha256=result["checkpoint_sha256"])
    if receipt.exists():
        r = read(receipt)
        if digest(export) != r["checkpoint_sha256"] or r["internal_checkpoint_sha256"] != result["checkpoint_sha256"]:
            raise RuntimeError(f"{arm}: export mismatch")
    else:
        driver.save_pt(export, ck)
        r = dict(checkpoint_sha256=digest(export), internal_checkpoint_sha256=result["checkpoint_sha256"])
        write_json(receipt,r)
    exported, _ = driver.load_entity(export,arm,vocab,r["checkpoint_sha256"])
    return exported, dict(result, **r, collector=ARMS[arm], dataset_sha256=canonical(dataset),
                          train_labels=dict(tg), validation_labels=dict(vg))


def main():
    parser = argparse.ArgumentParser()
    for name in ("source","dagger-source","replication-source","payload","upstream","game-bin","dotnet","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--max-hours",type=float,default=6)
    parser.add_argument("--preflight",action="store_true")
    args = parser.parse_args()
    for name in ("source","dagger_source","replication_source","payload","upstream","game_bin","dotnet"):
        setattr(args,name,getattr(args,name).resolve(strict=True))
    args.out=args.out.resolve()
    if any(args.out == x or x in args.out.parents for x in (args.source.parent,args.dagger_source.parent,args.replication_source.parent)):
        raise RuntimeError("AR5 must not write into prior experiment directories")
    args.mode="dagger"
    args.student_device=args.teacher_device="cuda"
    args.envs, args.eval_count, args.engine_timeout, args.combat_stride = 4,2048,45,3
    args.prefix="AR4"
    args.fit_updates,args.batch_size,args.collect_count,args.validation_count=UPDATES,BATCH,COLLECT,VALIDATE
    args.teacher=args.payload/"ironclad_ema_v24782.pt"
    args.init=args.payload/"student-00000016.pt"
    if (args.upstream/"engine/game_version.txt").read_text(encoding="utf-8-sig").strip() != "v0.114.0":
        raise RuntimeError("Wrong game version")
    os.environ.update(STS2_GAME_DIR=str(args.game_bin), ALPHADEFECT_DOTNET=str(args.dotnet),
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0]=[str(args.upstream/"python"),str(args.upstream/"tools"),str(args.payload)]
    import torch
    from sts2_rl.student import vocabulary_hash
    from scripts.train_alphadefect_ppo import run_lock,write_json
    from scripts.study_teacher_guidance import BudgetElapsed
    torch.set_num_threads(2)
    vocab=vocabulary_hash(args.upstream/"engine/catalog/vocab.txt")
    if vocab != VOCAB: raise RuntimeError("Vocabulary mismatch")
    ar4=load_frozen(args.replication_source.parent/f"driver-{AR4_SHA}.py",AR4_SHA,"_ar4_frozen")
    driver=ar4.frozen_driver(args.dagger_source)
    policies,provenance=ar4.load_sources(args,vocab,driver)
    verify_ar4(read(args.replication_source/"summary.json"),provenance)
    original=read(args.source/"dataset.json")
    new_train,new_val=fresh_seeds(original,read(args.dagger_source/"dataset.json"))
    if driver.CONTINUATION["B1"] != (2,1,1) or driver.LR != 1e-4:
        raise RuntimeError("Unexpected frozen training recipe")
    for kind in ("train", "val"):
        driver.source_paths(args, original, kind)
    # The exact audited teacher/engine and public-frame guard are reused.
    # This is source qualification, not a new hidden-state mutation audit.
    torch.zeros(1,device="cuda"); torch.cuda.synchronize()
    print("AR5 preflight passed; CUDA:",torch.cuda.get_device_name(),flush=True)
    if args.preflight:
        teacher = driver.Teacher(args)
        del teacher
        print("Teacher checkpoint and runtime loaded successfully; no labels or training.", flush=True)
        return
    args.prefix,args.eval_count="AR5",EVAL
    args.deadline=monotonic()+args.max_hours*3600 if args.max_hours else None
    plan=dict(schema="ar5-matched-trajectory-refresh-v1",driver_sha256=digest(Path(__file__)),
              ar4_driver_sha256=AR4_SHA,ar4_summary_sha256=digest(args.replication_source/"summary.json"),
              source_provenance=provenance,engine_sha256=ENGINE,vocabulary_sha256=vocab,
              frozen_checkpoints=FROZEN,init=FROZEN["B1"],collectors=ARMS,
              collect_prefix="AR5S",validation_prefix="AR5VS",eval_prefix="AR5E",
              collect_count=COLLECT,validation_count=VALIDATE,planned_seeds=EVAL,
              fit_updates=UPDATES,batch_size=BATCH,lr=1e-4,sample_quarters=[2,1,1],
              source_slots=["teacher","old_student","new_matched_trajectory"],
              envs=4,evaluation="greedy",primary_comparison="C1_minus_C0",primary_metric="whole_run_wins",
              audit="source_qualified_not_new_mutation_test")
    args.out.mkdir(parents=True,exist_ok=True)
    with run_lock(args.out):
        checked_write(args.out/"manifest.json",plan,write_json)
        progress_path=args.out/"progress.json"
        def progress(phase,status="running"): write_json(progress_path,dict(status=status,phase=phase))
        phase="initialization"
        try:
            teacher=driver.Teacher(args)
            models={"B1":policies["B1"]}
            training={}
            for arm,collector in ARMS.items():
                phase="train-"+arm
                progress(phase)
                models[arm],training[arm]=fit_arm(args,driver,arm,policies["B1"],
                    copy.deepcopy(policies[collector]),original,vocab,new_train,new_val,teacher)
            del teacher
            torch.cuda.empty_cache()
            phase="evaluation"
            progress(phase)
            evaluation,comparisons=driver.evaluate(args,models,(("C0","C1"),("B1","C0"),("B1","C1")))
            report=dict(status="complete",audit=plan["audit"],plan=plan,training=training,
                        evaluation=evaluation,comparisons=comparisons,primary_comparison=plan["primary_comparison"],
                        primary_metric=plan["primary_metric"],eval_prefix="AR5E",planned_seeds=EVAL)
            write_json(args.out/"summary.json",report)
            write_json(progress_path,dict(status="complete"))
            print(json.dumps(report,indent=2,allow_nan=False),flush=True)
        except BudgetElapsed:
            progress(phase,"paused")
            print("Budget reached; same command resumes saved batches and updates.",flush=True)
        except BaseException:
            progress(phase,"failed")
            raise


if __name__=="__main__":
    main()
