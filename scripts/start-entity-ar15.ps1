param(
    [ValidateSet('Fixed','FixedStatus','FixedPreflight','FixedPackage','Balance','BalanceStatus','BalancePreflight','BalancePackage','Compare','ComparePackage')]
    [string]$Mode='Fixed',
    [ValidateRange(1,24)][int]$MaxHours=6,
    [switch]$Password,
    [switch]$AllowParallel
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$phase=if($Mode -like 'Compare*'){'compare'}elseif($Mode -like 'Balance*'){'balance'}else{'fixed'}
$action=if($phase -eq 'compare'){'Compare'}elseif($Mode -like '*Status'){'Status'}elseif($Mode -like '*Preflight'){'Preflight'}else{'Launch'}
$driverPath=Join-Path $PSScriptRoot 'study_entity_ar15.py'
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
phase="__PHASE__"
action="__ACTION__"
allow_parallel="__PARALLEL__"=="yes"
job=base/("entity-"+phase+"-ar15-v1")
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
}
fixed=base/"entity-fixed-ar15-v1/run"
balance=base/"entity-balance-ar15-v1/run"
others=[r.parent for r in (fixed,balance) if r.parent!=job]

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

def tail(path,n=30):
    if path.exists():
        with path.open(encoding="utf-8",errors="replace") as f:
            print("".join(deque(f,maxlen=n)),end="")

def display(path):
    report=read(path)
    compact={k:v for k,v in report.items() if k!="plan"}
    if "training" in compact:
        compact["training"]={arm:{k:v for k,v in fit.items() if k!="per_update"}
                             for arm,fit in compact["training"].items()}
    print(json.dumps(compact,indent=2),flush=True)

def parallel_resource_check():
    avail=next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    free=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                                 text=True,timeout=10)
    mib=int(free.strip().splitlines()[0])
    print(f"Parallel: RAM available={avail/1048576:.2f} GiB, GPU free={mib} MiB",flush=True)
    if avail<6*1024*1024 or mib<3072:
        raise RuntimeError("Insufficient memory headroom; run the arms sequentially")

if action=="Status":
    print("AR15 "+phase+(" running" if active(job) else " inactive"))
    if (job/"run/progress.json").exists():
        print("run/progress.json",(job/"run/progress.json").read_text())
    if (job/"run/summary.json").exists():display(job/"run/summary.json")
    else:tail(job/"run.log")
    sys.exit(0)

if any(active(root.parent) for root in paths.values()):
    raise RuntimeError("Prior source experiment still active")
for name in ("fixed-source","project-source","ar13-compare","ar14-source"):
    if read(paths[name]/"summary.json")["status"]!="complete":
        raise RuntimeError(f"Source incomplete: {name}")

manifest=read(paths["source"]/"manifest.json")
payload=None
for candidate in sorted(paths["source"].parent.glob("payload-*")):
    if all((candidate/n).is_file() and digest(candidate/n)==h for n,h in manifest["code_hashes"].items()):
        if subprocess.run(["sha256sum","--check","--strict","--status","SHA256SUMS"],cwd=candidate).returncode==0:
            payload=candidate
            break
if payload is None:raise RuntimeError("Verified AR1 payload not found")
blob=base64.b64decode("__DRIVER__",validate=True)
compile(blob,"<AR15>","exec")
sha=hashlib.sha256(blob).hexdigest()
if sha!="__HASH__":raise RuntimeError("AR15 payload digest mismatch")
job.mkdir(parents=True,exist_ok=True)
with (base/"entity-ar15-launch.lock").open("a+b") as gate,(job/"launch.lock").open("a+b") as guard:
    fcntl.flock(gate,fcntl.LOCK_EX)
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if active(job):print("AR15 already running");sys.exit(0)
    if action=="Launch" and (job/"run/summary.json").exists():
        display(job/"run/summary.json");sys.exit(0)
    if action=="Compare":
        if any(active(r.parent) for r in (fixed,balance)) or not all(
                (r/"summary.json").is_file() and read(r/"summary.json")["status"]=="complete" for r in (fixed,balance)):
            raise RuntimeError("Both AR15 arms must be complete before comparison")
    elif any(active(r) for r in others):
        if not allow_parallel:raise RuntimeError("Other AR15 branch running; wait or specify -AllowParallel")
        parallel_resource_check()
    driver=job/f"driver-{sha}.py"
    if driver.exists():
        if digest(driver)!=sha:raise RuntimeError("Existing AR15 driver mismatch")
    else:
        tmp=driver.with_suffix(".partial");tmp.write_bytes(blob);tmp.replace(driver)
    argv=[str(python),"-u",str(driver),"--mode",phase]
    for name,root in paths.items():argv.extend(["--"+name,str(root)])
    argv.extend(["--fixed15-source",str(fixed),"--balance15-source",str(balance),
                 "--payload",str(payload),"--upstream",str(home/"game-bin/game-v0.114.0"),
                 "--game-bin",str(home/"game-bin/game-bin"),"--dotnet",str(home/".dotnet/dotnet"),
                 "--out",str(job/"run"),"--max-hours","__HOURS__"])
    env=dict(os.environ,PYTHONPATH=str(payload),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    shared=[] if allow_parallel else ["flock","-n",str(base/"entity-ar15-gpu.lock")]
    worker=["flock","-n",str(job/"worker.lock")]
    if action=="Compare":sys.exit(subprocess.run(worker+argv,cwd=payload,env=env).returncode)
    if action=="Preflight":sys.exit(subprocess.run(shared+worker+argv+["--preflight"],cwd=payload,env=env).returncode)
    with (job/"run.log").open("ab") as log:
        proc=subprocess.Popen(shared+worker+argv,cwd=payload,env=env,stdin=subprocess.DEVNULL,
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    (job/"worker.pid").write_text(f"{proc.pid}\n")
    print(f"AR15 {phase} launched: PID={proc.pid}; driver_sha256={sha}",flush=True)
    for _ in range(15):
        if proc.poll() is not None:
            tail(job/"run.log",45);sys.exit(proc.returncode)
        if (job/"run/manifest.json").exists() and active(job):break
        time.sleep(1)
    print("AR15 initialization/work in progress. Use matching Status.",flush=True)
'@
$source=$source.Replace('__ACTION__',$action).Replace('__PHASE__',$phase).Replace('__PARALLEL__',$(if($AllowParallel){'yes'}else{'no'})).Replace('__DRIVER__',$blob).Replace('__HASH__',$hash).Replace('__HOURS__',[string]$MaxHours)
if($source -match '__[A-Z_]+__'){throw 'Unresolved launch placeholder.'}
$folder=Join-Path $repo 'data/runs/ppo-picker-6h-20261129'
[void][IO.Directory]::CreateDirectory($folder)
$file=Join-Path $folder "entity-$phase-ar15-launch.py"
[IO.File]::WriteAllText($file,($source -replace "`r`n","`n")+"`n",[Text.UTF8Encoding]::new($false))
Write-Host "Prepared: $file"
if($Mode -like '*Package'){return}
$source | & ssh @options $target "~/Desktop/sts2-rl/.venv-ppo/bin/python -u -"
if($LASTEXITCODE -ne 0){throw "AR15 $Mode failed ($LASTEXITCODE). Prior experiment files are preserved."}
