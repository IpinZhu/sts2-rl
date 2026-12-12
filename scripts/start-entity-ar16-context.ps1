param(
    [ValidateSet('Launch','Status','Package','InputTrace','InputTraceStatus','InputTracePackage')][string]$Mode='Launch',
    [ValidateRange(1,24)][int]$MaxHours=1,
    [switch]$Password
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$inputTrace=$Mode -like 'InputTrace*'
$action=if($Mode -like '*Status'){'Status'}else{'Launch'}
$driverPath=Join-Path $PSScriptRoot 'study_entity_ar16_context.py'
$hash=(Get-FileHash -LiteralPath $driverPath -Algorithm SHA256).Hash.ToLowerInvariant()
$blob=[Convert]::ToBase64String([IO.File]::ReadAllBytes($driverPath))
$target='user@server.example'
$options=@('-T','-p','22','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12')
if($Password){
    $options+=@('-o','BatchMode=no','-o','PubkeyAuthentication=no','-o','PreferredAuthentications=keyboard-interactive,password')
}else{
    $options+=@('-i',(Join-Path $env:USERPROFILE '.ssh/id_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes')
}
$source=@'
import base64, fcntl, hashlib, json, os, subprocess, sys, time
from collections import deque
from pathlib import Path

home=Path.home()
base=home/"Desktop/sts2-rl/data/runs/ppo-picker-6h-20261129"
input_trace="__INPUT_TRACE__"=="yes"
context_job=base/"entity-context-ar16-v1"
job=base/"entity-input-trace-ar16-v1" if input_trace else context_job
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

if action=="Status":
    print("AR16 context probe"+(" running" if active(job) else " inactive"))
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
if input_trace and (active(context_job) or read(context_job/"run/summary.json")["status"]!="complete"):
    raise RuntimeError("Source context probe is incomplete")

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
        print("AR16 already running"); sys.exit(0)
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
    if input_trace:
        argv.extend(["--context-source",str(context_job/"run")])
    env=dict(os.environ,PYTHONPATH=str(payload),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    with (job/"run.log").open("ab") as log:
        proc=subprocess.Popen(["flock","-n",str(job/"worker.lock"),*argv],cwd=payload,env=env,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=True,close_fds=True)
    (job/"worker.pid").write_text(f"{proc.pid}\n")
    print(f"AR16 launched: PID={proc.pid}; driver_sha256={sha}",flush=True)
    for _ in range(15):
        if proc.poll() is not None:
            tail(job/"run.log",45); sys.exit(proc.returncode)
        if (job/"run/manifest.json").exists() and active(job): break
        time.sleep(1)
    print("AR16 context probe in progress. Use Status.",flush=True)
'@
$inputFlag=if($inputTrace){'yes'}else{'no'}
$source=$source.Replace('__ACTION__',$action).Replace('__INPUT_TRACE__',$inputFlag).Replace('__DRIVER__',$blob).Replace('__HASH__',$hash).Replace('__HOURS__',[string]$MaxHours)
if($source -match '__[A-Z_]+__'){throw 'Unresolved launch placeholder.'}
$folder=Join-Path $repo 'data/runs/ppo-picker-6h-20261129'
[void][IO.Directory]::CreateDirectory($folder)
$fileName=if($inputTrace){'entity-input-trace-ar16-launch.py'}else{'entity-context-ar16-launch.py'}
$file=Join-Path $folder $fileName
[IO.File]::WriteAllText($file,($source -replace "`r`n","`n")+"`n",[Text.UTF8Encoding]::new($false))
Write-Host "Prepared: $file"
if($Mode -like '*Package'){return}
$source | & ssh @options $target "~/Desktop/sts2-rl/.venv-ppo/bin/python -u -"
if($LASTEXITCODE -ne 0){throw "AR16 $Mode failed ($LASTEXITCODE). Prior experiment files are preserved."}
