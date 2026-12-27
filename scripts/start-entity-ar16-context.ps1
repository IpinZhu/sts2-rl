param(
    [ValidateSet('Launch','Status','Package','InputTrace','InputTraceStatus','InputTracePackage',
                 'HeaderAudit','HeaderAuditPackage','CounterCheck','CounterCheckStatus','CounterCheckPackage',
                 'TokenCheck','TokenCheckStatus','TokenCheckPackage','TrialAudit','TrialAuditPackage',
                 'TrialCheck','TrialCheckStatus','TrialCheckPackage','Reevaluate','ReevaluateStatus','ReevaluatePackage',
                 'Holdout','HoldoutStatus','HoldoutPackage')][string]$Mode='Launch',
    [ValidateRange(1,24)][int]$MaxHours=1,
    [switch]$Password,
    [string]$Server,
    [string]$RemoteUser
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$probe=if($Mode -like 'Holdout*'){'holdout'}elseif($Mode -like 'Reevaluate*'){'reeval'}elseif($Mode -like 'TrialCheck*'){'trial'}elseif($Mode -like 'TokenCheck*' -or $Mode -like 'TrialAudit*'){'token'}elseif($Mode -like 'CounterCheck*'){'counter'}elseif($Mode -like 'InputTrace*' -or $Mode -like 'HeaderAudit*'){'input'}else{'context'}
$action=if($Mode -like 'TrialAudit*'){'TrialAudit'}elseif($Mode -like 'HeaderAudit*'){'HeaderAudit'}elseif($Mode -like '*Status'){'Status'}else{'Launch'}
$driverPath=Join-Path $PSScriptRoot 'study_entity_ar16_context.py'
$hash=(Get-FileHash -LiteralPath $driverPath -Algorithm SHA256).Hash.ToLowerInvariant()
$blob=[Convert]::ToBase64String([IO.File]::ReadAllBytes($driverPath))
$options=@('-T','-p','22','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12')
if($Password){
    $options+=@('-o','BatchMode=no','-o','PubkeyAuthentication=no','-o','PreferredAuthentications=keyboard-interactive,password')
}else{
    $options+=@('-i',(Join-Path $env:USERPROFILE '.ssh/id_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes')
}
$source=@'
import base64, hashlib, json, os, subprocess, sys, time
from collections import deque
from pathlib import Path

home=Path.home()
base=home/"Desktop/sts2-rl/data/runs/ppo-picker-6h-20261129"
probe="__PROBE__"
context_job=base/"entity-context-ar16-v1"
input_trace_job=base/"entity-input-trace-ar16-v1"
counter_job=base/"entity-counter-check-ar16-v1"
token_job=base/"entity-token-check-ar16-v1"
trial_job=base/"entity-trial-check-ar16-v1"
stable_job=base/"entity-stable-eval-ar17-v1"
job={"context":context_job,"input":input_trace_job,"counter":counter_job,"token":token_job,
     "trial":trial_job,"reeval":stable_job,"holdout":base/"entity-stable-holdout-ar18-v1"}[probe]
label={"holdout":"AR18 holdout","reeval":"AR17 stable evaluation"}.get(probe,"AR16 context probe")
action="__ACTION__"
python=home/"Desktop/sts2-rl/.venv-ppo/bin/python"
paths={
    "source":base/"entity-architecture-ar1-v1/run",
    "dagger-source":base/"entity-dagger-ar3-v4/run",
    "replication-source":base/"entity-dagger-confirm-ar4-v1/run",
    "ar5-source":base/"entity-dagger-ar5-v1/run",
    "ar6-source":base/"entity-dagger-confirm-ar6-v1/run",
    "ar7-dagger":base/"entity-dagger-ar7-v1/run",
    "ar7-ppo":base/"entity-ppo-ar7-v1/run",
    "ar8-confirm":base/"entity-confirm-ar8-v1/run",
    "ar8-diagnose":base/"entity-diagnose-ar8-v1/run",
    "low-source":base/"entity-low-ar9-v1/run",
    "high-source":base/"entity-high-ar9-v1/run",
    "ar9-compare":base/"entity-compare-ar9-v1/run",
    "ar10-source":base/"entity-confirm-ar10-v1/run",
    "corpus-source":base/"entity-collect-ar11-v1/run",
    "ppo-source":base/"entity-ppo-ar11-v1/run",
    "replay-source":base/"entity-replay-ar11-v1/run",
    "hybrid-source":base/"entity-hybrid-ar11-v1/run",
    "ar11-compare":base/"entity-compare-ar11-v1/run",
    "ar12-source":base/"entity-confirm-ar12-v1/run",
    "fixed-source":base/"entity-fixed-ar13-v1/run",
    "project-source":base/"entity-project-ar13-v1/run",
    "ar13-compare":base/"entity-compare-ar13-v1/run",
    "ar14-source":base/"entity-confirm-ar14-v1/run",
    "fixed15-source":base/"entity-fixed-ar15-v1/run",
    "balance15-source":base/"entity-balance-ar15-v1/run",
    "ar15-compare":base/"entity-compare-ar15-v1/run",
    "ar16-source":base/"entity-act1-diagnose-ar16-v1/run",
    "exact-source":base/"entity-exact-replay-ar16-v1/run",
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def active(root):
    path=root/"worker.lock"
    if not path.exists(): return False
    with path.open("a+b") as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
    return False

def tail(path,n=35):
    if path.exists():
        with path.open(encoding="utf-8",errors="replace") as f:
            print("".join(deque(f,maxlen=n)),end="")

def display(path):
    report=read(path)
    compact={k:v for k,v in report.items() if k!="plan"}
    print(json.dumps(compact,indent=2),flush=True)

if action=="HeaderAudit":
    import re

    run=job/"run"
    summary=read(run/"summary.json")
    if summary["status"]!="complete":
        raise RuntimeError("Input trace is incomplete")
    differences=summary["input_differences"]
    split=differences["first_choice_or_candidate_change"]
    sparse=read(run/"sparse-trace.json")["target_trace"]
    dense=read(run/"dense-trace.json")["target_trace"]
    # Column order used by the archived format-28 input trace (HEADER_NUM + HEADER_IDS).
    columns=(1,6,7,8,9,10,11,12,18,19,20,24,25,26,27,28,29,30,31,32,33,16,17,21,22)
    frames=[]
    end=split["step"]+1 if split else min(len(sparse),len(dense))
    for step,(left,right) in enumerate(zip(sparse[:end],dense[:end],strict=True)):
        changed=[dict(column=c,sparse=a,dense=b) for c,a,b in
                 zip(columns,left["policy_header_values"],right["policy_header_values"],strict=True) if a!=b]
        frames.append(dict(step=step,floor=left["floor"],combat=left["combat"],
                           sparse_action=left["action"],dense_action=right["action"],header_changes=changed,
                           other_policy_fields=[k for k,v in left["policy_fields"].items()
                                                if k!="policy_header" and v!=right["policy_fields"][k]]))
    first=differences["first_policy_header_change"]
    if first and frames[first["step"]]["header_changes"]!=[
        {k:entry[k] for k in ("column","sparse","dense")} for entry in first["columns"]
    ]:
        raise ValueError("Trace columns differ from the archived summary")

    upstream=home/"game-bin/game-v0.114.0"
    protocol=upstream/"python/sts2env/protocol.py"
    encoder=upstream/"engine/Sts2Headless/Engine"
    index_pattern=r"\b(?:header|hdr|h)\s*\[\s*12\s*\]"
    sources=[]
    for path in (protocol,*sorted((encoder/"Obs").rglob("*.cs")),encoder/"Observation.cs"):
        if not path.is_file():
            continue
        pattern=index_pattern+r"|\bblock\b" if path==protocol else index_pattern
        for line_number,line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(),1):
            if re.search(pattern,line,re.IGNORECASE):
                sources.append(dict(path=str(path.relative_to(upstream)),line=line_number,text=line.strip()))
    print(json.dumps(dict(seed=summary["probe"]["seed"],choice_boundary=split,frames=frames,
                          header12_source_matches=sources),indent=2,ensure_ascii=False))
    sys.exit(0)

if action=="TrialAudit":
    import re

    summary=read(job/"run/summary.json")
    upstream=home/"game-bin/game-v0.114.0"
    host=upstream/"engine/Sts2Headless"
    dll=host/"bin/Release/net9.0/Sts2Headless.dll"
    if summary["status"]!="complete" or digest(dll)!=summary["engine_sha256"]:
        raise ValueError("Trial audit requires the completed token check and matching engine")
    obs=host/"Engine/Obs"
    sources={}
    for path in sorted(obs.glob("*.cs")):
        lines=path.read_text(encoding="utf-8-sig").splitlines()
        pattern=r"\b(?:EntrantNumber|Trial)\b"
        if path.name=="Events.cs":
            pattern+=r"|\b(?:GetHashCode|GetInstanceId|DynamicVars)\b|\[\s*8\s*\]\s*=(?!=)"
        matches={i for i,line in enumerate(lines) if re.search(pattern,line,re.IGNORECASE)}
        if matches:
            selected=sorted({j for i in matches for j in range(max(0,i-3),min(len(lines),i+4))})
            sources[path.relative_to(upstream).as_posix()]=[f"{i+1}: {lines[i]}" for i in selected]
    if not sources:
        raise RuntimeError(f"Trial and option-feature source references not found in {obs}")
    print(json.dumps(dict(engine_sha256=summary["engine_sha256"],sources=sources),indent=2,ensure_ascii=False))
    sys.exit(0)

import fcntl

if action=="Status":
    print(label+(" running" if active(job) else " inactive"))
    if (job/"run/progress.json").exists():
        print("run/progress.json",(job/"run/progress.json").read_text())
    if (job/"run/summary.json").exists(): display(job/"run/summary.json")
    else: tail(job/"run.log")
    sys.exit(0)

if any(active(root.parent) for root in paths.values()):
    raise RuntimeError("Prior source experiment still active")
for name in ("fixed15-source","balance15-source","ar15-compare","ar16-source","exact-source"):
    if read(paths[name]/"summary.json")["status"]!="complete":
        raise RuntimeError(f"Source incomplete: {name}")
if probe=="input" and (active(context_job) or read(context_job/"run/summary.json")["status"]!="complete"):
    raise RuntimeError("Source context probe is incomplete")
if probe=="counter" and (active(input_trace_job) or read(input_trace_job/"run/summary.json")["status"]!="complete"):
    raise RuntimeError("Source input trace is incomplete")
if probe=="token" and (active(counter_job) or read(counter_job/"run/summary.json")["status"]!="complete"):
    raise RuntimeError("Source counter probe is incomplete")
if probe=="trial" and (active(token_job) or read(token_job/"run/summary.json")["status"]!="complete"):
    raise RuntimeError("Source token probe is incomplete")
if probe in ("reeval","holdout") and (active(trial_job) or not read(trial_job/"run/summary.json").get("qualification_passed")):
    raise RuntimeError("Source Trial engine qualification has not passed")
if probe=="holdout" and (active(stable_job) or read(stable_job/"run/summary.json")["status"]!="complete"):
    raise RuntimeError("Source AR17 evaluation is incomplete")

manifest=read(paths["source"]/"manifest.json")
payload=None
for candidate in sorted(paths["source"].parent.glob("payload-*")):
    if all((candidate/n).is_file() and digest(candidate/n)==h for n,h in manifest["code_hashes"].items()):
        if subprocess.run(["sha256sum","--check","--strict","--status","SHA256SUMS"],cwd=candidate).returncode==0:
            payload=candidate
            break
if payload is None: raise RuntimeError("Verified AR1 payload not found")
blob=base64.b64decode("__DRIVER__",validate=True)
compile(blob,"<AR16>","exec")
sha=hashlib.sha256(blob).hexdigest()
if sha!="__HASH__": raise RuntimeError("AR16 payload digest mismatch")
job.mkdir(parents=True,exist_ok=True)
with (job/"launch.lock").open("a+b") as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if active(job):
        print(label+" already running"); sys.exit(0)
    if action=="Launch" and (job/"run/summary.json").exists():
        display(job/"run/summary.json"); sys.exit(0)
    driver=job/f"driver-{sha}.py"
    if driver.exists():
        if digest(driver)!=sha: raise RuntimeError("Existing AR16 driver mismatch")
    else:
        tmp=driver.with_suffix(".partial")
        tmp.write_bytes(blob)
        tmp.replace(driver)
    argv=[str(python),"-u",str(driver)]
    for name,root in paths.items():
        argv.extend(["--"+name,str(root)])
    argv.extend(["--payload",str(payload),"--upstream",str(home/"game-bin/game-v0.114.0"),
                 "--game-bin",str(home/"game-bin/game-bin"),"--dotnet",str(home/".dotnet/dotnet"),
                 "--out",str(job/"run"),"--max-hours","__HOURS__"])
    if probe=="input":
        argv.extend(["--context-source",str(context_job/"run")])
    elif probe=="counter":
        argv.extend(["--input-trace-source",str(input_trace_job/"run")])
    elif probe=="token":
        argv.extend(["--counter-source",str(counter_job/"run")])
    elif probe=="trial":
        argv.extend(["--token-source",str(token_job/"run")])
    elif probe in ("reeval","holdout"):
        argv.extend(["--trial-source",str(trial_job/"run")])
        if probe=="holdout":
            argv.extend(["--stable-source",str(stable_job/"run")])
    env=dict(os.environ,PYTHONPATH=str(payload),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    with (job/"run.log").open("ab") as log:
        proc=subprocess.Popen(["flock","-n",str(job/"worker.lock"),*argv],cwd=payload,env=env,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=True,close_fds=True)
    (job/"worker.pid").write_text(f"{proc.pid}\n")
    print(f"{label} launched: PID={proc.pid}; driver_sha256={sha}",flush=True)
    for _ in range(15):
        if proc.poll() is not None:
            tail(job/"run.log",45); sys.exit(proc.returncode)
        if (job/"run/manifest.json").exists() and active(job): break
        time.sleep(1)
    print(label+" in progress. Use Status.",flush=True)
'@
$source=$source.Replace('__ACTION__',$action).Replace('__PROBE__',$probe).Replace('__DRIVER__',$blob).Replace('__HASH__',$hash).Replace('__HOURS__',[string]$MaxHours)
if($source -match '__[A-Z_]+__'){throw 'Unresolved launch placeholder.'}
$folder=Join-Path $repo 'data/runs/ppo-picker-6h-20261129'
[void][IO.Directory]::CreateDirectory($folder)
$fileName=if($action -eq 'TrialAudit'){'entity-trial-audit-ar16.py'}elseif($action -eq 'HeaderAudit'){'entity-header-audit-ar16.py'}elseif($probe -eq 'context'){'entity-context-ar16-launch.py'}elseif($probe -eq 'reeval'){'entity-stable-eval-ar17-launch.py'}elseif($probe -eq 'holdout'){'entity-stable-holdout-ar18-launch.py'}else{"entity-$(@{input='input-trace';counter='counter-check';token='token-check';trial='trial-check'}[$probe])-ar16-launch.py"}
$file=Join-Path $folder $fileName
[IO.File]::WriteAllText($file,($source -replace "`r`n","`n")+"`n",[Text.UTF8Encoding]::new($false))
Write-Host "Prepared: $file"
if($Mode -like '*Package'){return}
$target=(& (Join-Path $PSScriptRoot 'resolve-entity-ssh.ps1') -Server $Server -RemoteUser $RemoteUser).Target
$source | & ssh @options $target "~/Desktop/sts2-rl/.venv-ppo/bin/python -u -"
if($LASTEXITCODE -ne 0){throw "$Mode failed ($LASTEXITCODE). Prior experiment files are preserved."}
