param(
    [ValidateSet('Fixed','FixedStatus','FixedPackage','FixedPreflight','Project','ProjectStatus','ProjectPackage','ProjectPreflight','Compare')]
    [string]$Mode='Fixed',
    [ValidateRange(1,24)][int]$MaxHours=6,
    [switch]$Password,
    [switch]$AllowParallel
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$phase=if($Mode -eq 'Compare'){'compare'}elseif($Mode -like 'Project*'){'project'}else{'fixed'}
$action=if($Mode -eq 'Compare'){'Compare'}elseif($Mode -like '*Status'){'Status'}elseif($Mode -like '*Preflight'){'Preflight'}else{'Launch'}
$driverPath=Join-Path $PSScriptRoot 'study_entity_ar13.py'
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
from pathlib import Path
from collections import deque

home=Path.home()
base=home/"Desktop/sts2-rl/data/runs/ppo-picker-6h-20261129"
phase="__PHASE__"
action="__ACTION__"
allow_parallel="__PARALLEL__"=="yes"
job=base/("entity-"+phase+"-ar13-v1")
ar1=base/"entity-architecture-ar1-v1/run"
ar3=base/"entity-dagger-ar3-v4/run"
ar4=base/"entity-dagger-confirm-ar4-v1/run"
ar5=base/"entity-dagger-ar5-v1/run"
ar6=base/"entity-dagger-confirm-ar6-v1/run"
ar7d=base/"entity-dagger-ar7-v1/run"
ar7p=base/"entity-ppo-ar7-v1/run"
ar8c=base/"entity-confirm-ar8-v1/run"
ar8d=base/"entity-diagnose-ar8-v1/run"
low=base/"entity-low-ar9-v1/run"
high=base/"entity-high-ar9-v1/run"
python=home/"Desktop/sts2-rl/.venv-ppo/bin/python"
ar9c=base/"entity-compare-ar9-v1/run"
ar10=base/"entity-confirm-ar10-v1/run"
corpus=base/"entity-collect-ar11-v1/run"
ppo=base/"entity-ppo-ar11-v1/run"
replay=base/"entity-replay-ar11-v1/run"
hybrid=base/"entity-hybrid-ar11-v1/run"
ar11c=base/"entity-compare-ar11-v1/run"
ar12=base/"entity-confirm-ar12-v1/run"
fixed=base/"entity-fixed-ar13-v1/run"
project=base/"entity-project-ar13-v1/run"
others=[r.parent for r in (fixed,project) if r.parent!=job]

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

def tail(path,n=28):
    if path.exists():
        with path.open(encoding="utf-8",errors="replace") as f:
            print("".join(deque(f,maxlen=n)),end="")

def parallel_resource_check():
    # Snapshots only; later collection/fitting phases can consume more memory.
    # Keep a conservative minimum of RAM and GPU memory before opting in.
    available=next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemAvailable:"))
    free_vram=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free",
                                      "--format=csv,noheader,nounits"],text=True,timeout=10)
    free_mib=int(free_vram.strip().splitlines()[0])
    print(f"Parallel launch resource check: RAM available={available/1048576:.2f} GiB, GPU free={free_mib} MiB",flush=True)
    if available < 6*1024*1024 or free_mib < 3072:
        raise RuntimeError("Insufficient memory headroom for a second AR13 job; wait for the first job")

if action=="Status":
    print("AR13 "+phase+(" running" if active(job) else " inactive"))
    for p in (job/"run/progress.json",):
        if p.exists(): print(str(p.relative_to(job)),p.read_text())
    if (job/"run/summary.json").exists():
        report=read(job/"run/summary.json")
        compact={k:v for k,v in report.items() if k!="plan"}
        if "training" in compact:
            compact["training"]={arm:{k:v for k,v in fit.items() if k!="per_update"} for arm,fit in compact["training"].items()}
        print(json.dumps(compact,indent=2))
    else: tail(job/"run.log")
    sys.exit(0)

if any(active(p.parent) for p in (ar1,ar3,ar4,ar5,ar6,ar7d,ar7p,ar8c,ar8d,low,high,ar10,corpus,ppo,replay,hybrid,ar11c,ar12)):
    raise RuntimeError("Prior source experiment still active")
if any(read(root/"summary.json")["status"]!="complete" for root in (ar6,ar7d,ar7p,ar8c,ar8d,low,high,ar9c,ar10,corpus,ppo,replay,hybrid,ar11c,ar12)):
    raise RuntimeError("All prior source experiments must be complete")
if action=="Compare" and (any(active(r.parent) for r in (fixed,project)) or
        not all((r/"summary.json").is_file() and read(r/"summary.json")["status"]=="complete" for r in (fixed,project))):
    raise RuntimeError("Both AR13 arms must be complete before comparison")
manifest=read(ar1/"manifest.json")
payload=None
for candidate in sorted(ar1.parent.glob("payload-*")):
    if all((candidate/n).is_file() and digest(candidate/n)==h for n,h in manifest["code_hashes"].items()):
        if subprocess.run(["sha256sum","--check","--strict","--status","SHA256SUMS"],cwd=candidate).returncode==0:
            payload=candidate
            break
if payload is None: raise RuntimeError("Verified AR1 payload not found")
blob=base64.b64decode("__DRIVER__",validate=True)
compile(blob,"<AR13>","exec")
sha=hashlib.sha256(blob).hexdigest()
if sha!="__HASH__": raise RuntimeError("AR13 payload digest mismatch")
job.mkdir(parents=True,exist_ok=True)
with (base/"entity-ar13-launch.lock").open("a+b") as gate, (job/"launch.lock").open("a+b") as guard:
    fcntl.flock(gate,fcntl.LOCK_EX)
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if active(job):
        print("AR13 already running"); sys.exit(0)
    if action=="Launch" and (job/"run/summary.json").exists():
        print((job/"run/summary.json").read_text()); sys.exit(0)
    running=sum(active(r) for r in others)
    if running:
        if not allow_parallel:
            raise RuntimeError("Other AR13 branch still running; use -AllowParallel to opt in")
        if running>=2:
            raise RuntimeError("At most two concurrent AR13 GPU branches are allowed")
        parallel_resource_check()
    driver=job/f"driver-{sha}.py"
    if driver.exists():
        if digest(driver)!=sha: raise RuntimeError("Existing driver mismatch")
    else:
        tmp=driver.with_suffix(".partial")
        tmp.write_bytes(blob)
        tmp.replace(driver)
    argv=[str(python),"-u",str(driver),"--mode",phase,
          "--source",str(ar1),"--dagger-source",str(ar3),"--replication-source",str(ar4),
          "--ar5-source",str(ar5),"--ar6-source",str(ar6),
          "--ar7-dagger",str(ar7d),"--ar7-ppo",str(ar7p),
          "--ar8-confirm",str(ar8c),"--ar8-diagnose",str(ar8d),
          "--low-source",str(low),"--high-source",str(high),"--ar9-compare",str(ar9c),
          "--ar10-source",str(ar10),"--corpus-source",str(corpus),
          "--ppo-source",str(ppo),"--replay-source",str(replay),"--hybrid-source",str(hybrid),
          "--ar11-compare",str(ar11c),"--ar12-source",str(ar12),
          "--fixed-source",str(fixed),"--project-source",str(project),
          "--payload",str(payload),"--upstream",str(home/"game-bin/game-v0.114.0"),
          "--game-bin",str(home/"game-bin/game-bin"),"--dotnet",str(home/".dotnet/dotnet"),
          "--out",str(job/"run"),"--max-hours","__HOURS__"]
    env=dict(os.environ,PYTHONPATH=str(payload),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    # Only an explicit opt-in bypasses the inter-branch lock. The per-job
    # worker/launch locks and the frozen driver are unchanged.
    shared=[] if allow_parallel else ["flock","-n",str(base/"entity-ar13-gpu.lock")]
    if action=="Compare":
        sys.exit(subprocess.run(argv,cwd=payload,env=env).returncode)
    if action=="Preflight":
        sys.exit(subprocess.run(shared+argv+["--preflight"],cwd=payload,env=env).returncode)
    with (job/"run.log").open("ab") as log:
        p=subprocess.Popen(shared+["flock","-n",str(job/"worker.lock")]+argv,cwd=payload,env=env,
                           stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                           start_new_session=True,close_fds=True)
    (job/"worker.pid").write_text(f"{p.pid}\n")
    print(f"AR13 {phase} launched, PID={p.pid}, driver_sha256={sha}",flush=True)
    for _ in range(15):
        if p.poll() is not None:
            tail(job/"run.log",45); sys.exit(p.returncode)
        if (job/"run/manifest.json").exists() and active(job): break
        time.sleep(1)
    print("AR13 initialization/work is in progress. Use the matching Status mode.",flush=True)
'@
$source=$source.Replace('__PHASE__',$phase).Replace('__ACTION__',$action).
    Replace('__PARALLEL__',$(if($AllowParallel){'yes'}else{'no'})).
    Replace('__DRIVER__',$blob).Replace('__HASH__',$hash).Replace('__HOURS__',[string]$MaxHours)
if($source -match '__[A-Z_]+__'){throw 'Unresolved launch placeholder.'}
$folder=Join-Path $repo 'data/runs/ppo-picker-6h-20261129'
$file=Join-Path $folder "entity-$phase-ar13-launch.py"
[IO.File]::WriteAllText($file,($source -replace "`r`n","`n")+"`n",[Text.UTF8Encoding]::new($false))
Write-Host "Prepared: $file"
if($Mode -like '*Package'){return}
$source | & ssh @options $target "~/Desktop/sts2-rl/.venv-ppo/bin/python -u -"
if($LASTEXITCODE -ne 0){throw "AR13 $Mode failed ($LASTEXITCODE). Prior experiment files are preserved."}
