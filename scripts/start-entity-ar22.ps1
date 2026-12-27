param(
    [ValidateSet('Launch','Status','Package')][string]$Mode='Launch',
    [ValidateRange(1,24)][int]$MaxHours=6,
    [switch]$Password,
    [string]$Server,
    [string]$RemoteUser
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$action=if($Mode -eq 'Package'){'Launch'}else{$Mode}
$driverPath=Join-Path $PSScriptRoot 'study_entity_ar22.py'
$hash=(Get-FileHash -LiteralPath $driverPath -Algorithm SHA256).Hash.ToLowerInvariant()
$blob=[Convert]::ToBase64String([IO.File]::ReadAllBytes($driverPath))
$options=@('-T','-p','22','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=25','-o','ServerAliveCountMax=4')
if($Password){
    $options+=@('-o','BatchMode=no','-o','PubkeyAuthentication=no','-o','PreferredAuthentications=keyboard-interactive,password')
}else{
    $options+=@('-i',(Join-Path $env:USERPROFILE '.ssh/id_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes')
}
$source=@'
import base64, fcntl, hashlib, json, os, subprocess, sys, time, uuid
from collections import deque
from pathlib import Path

home=Path.home()
base=home/"Desktop/sts2-rl/data/runs/ppo-picker-6h-20261129"
job=base/"entity-act2-actions-ar22-v1"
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
    "trial-source":base/"entity-trial-check-ar16-v1/run",
    "holdout-source":base/"entity-stable-holdout-ar18-v1/run",
    "ar19-source":base/"entity-act2-teacher-ar19-paired-v3/run",
    "ar20-source":base/"entity-act2-distill-ar20-v1/run",
    "ar21-source":base/"entity-act2-frozen-ar21-v1/run",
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
    report.pop("plan",None)
    print(json.dumps(report,indent=2),flush=True)

def status():
    running=active(job)
    print("AR22 Act 2 single action comparison"+(" running" if running else " inactive"))
    root=job/"run"
    latest=(job/"attempt").read_text().strip() if (job/"attempt").exists() else ""
    if (root/"progress.json").exists():
        state=read(root/"progress.json")
        if state.get("attempt")==latest:
            print(json.dumps(state,indent=2),flush=True)
    if (root/"summary.json").exists():
        display(root/"summary.json")
        return
    if running and latest and (root/f"ready-{latest}.json").exists():
        print("AR22 READY - pilot reproduced G2 and applied both single-action interventions")
    if not running: tail(job/f"worker-{latest}.log",45)

if action=="Status":
    status()
    sys.exit(0)

for old in ("entity-act2-teacher-ar19-v1","entity-act2-teacher-ar19-night-v2"):
    if active(base/old): raise RuntimeError(f"An earlier experiment is running: {old}")
if any(active(root.parent) for root in paths.values()):
    raise RuntimeError("Prior source experiment still active")
for name in ("fixed15-source","balance15-source","ar15-compare","ar16-source","exact-source","trial-source","holdout-source","ar19-source","corpus-source","ar20-source","ar21-source"):
    if read(paths[name]/"summary.json")["status"]!="complete":
        raise RuntimeError(f"Source incomplete: {name}")

manifest=read(paths["source"]/"manifest.json")
payload=None
for candidate in sorted(paths["source"].parent.glob("payload-*")):
    if all((candidate/n).is_file() and digest(candidate/n)==h for n,h in manifest["code_hashes"].items()):
        if subprocess.run(["sha256sum","--check","--strict","--status","SHA256SUMS"],cwd=candidate).returncode==0:
            payload=candidate
            break
if payload is None: raise RuntimeError("Verified AR1 payload not found")
blob=base64.b64decode("__DRIVER__",validate=True)
compile(blob,"<AR22>","exec")
sha=hashlib.sha256(blob).hexdigest()
if sha!="__HASH__": raise RuntimeError("AR22 payload digest mismatch")
job.mkdir(parents=True,exist_ok=True)
with (job/"launch.lock").open("a+b") as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if active(job):
        status(); sys.exit(0)
    if action=="Launch" and (job/"run/summary.json").exists():
        display(job/"run/summary.json"); sys.exit(0)
    driver=job/f"driver-{sha}.py"
    if driver.exists():
        if digest(driver)!=sha: raise RuntimeError("Existing AR22 driver mismatch")
    else:
        tmp=driver.with_suffix(".partial")
        tmp.write_bytes(blob)
        tmp.replace(driver)
    attempt=uuid.uuid4().hex
    (job/"attempt").write_text(attempt)
    ready=job/"run"/f"ready-{attempt}.json"
    logpath=job/f"worker-{attempt}.log"
    argv=[str(python),"-u",str(driver),"--attempt",attempt]
    for name,root in paths.items():
        argv.extend(["--"+name,str(root)])
    argv.extend(["--payload",str(payload),"--upstream",str(home/"game-bin/game-v0.114.0"),
                 "--game-bin",str(home/"game-bin/game-bin"),"--dotnet",str(home/".dotnet/dotnet"),
                 "--out",str(job/"run"),"--max-hours","__HOURS__"])
    env=dict(os.environ,PYTHONPATH=str(payload),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    with logpath.open("ab") as log:
        proc=subprocess.Popen(["flock","-n",str(job/"worker.lock"),*argv],cwd=payload,env=env,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=True,close_fds=True)
    (job/"worker.pid").write_text(f"{proc.pid}\n")
    print(f"AR22 launched: PID={proc.pid}; driver_sha256={sha}",flush=True)
    for _ in range(240):
        if proc.poll() is not None:
            if proc.returncode:
                tail(logpath,45)
                sys.exit(proc.returncode)
            status()
            sys.exit(0)
        if ready.is_file() and active(job):
            receipt=read(ready)
            if receipt.get("attempt")==attempt:
                print("AR22 READY - pilot reproduced G2 and applied both single-action interventions",flush=True)
                print(json.dumps(receipt),flush=True)
                break
        time.sleep(1)
    else:
        print("AR22 preflight pending. Use Status. Do not relaunch.",flush=True)
'@
$source=$source.Replace('__ACTION__',$action).Replace('__DRIVER__',$blob).Replace('__HASH__',$hash).Replace('__HOURS__',[string]$MaxHours)
if($source -match '__[A-Z_]+__'){throw 'Unresolved launch placeholder.'}
$folder=Join-Path $repo 'data/runs/ppo-picker-6h-20261129'
[void][IO.Directory]::CreateDirectory($folder)
$file=Join-Path $folder "entity-act2-actions-ar22-$action.py"
[IO.File]::WriteAllText($file,($source -replace "`r`n","`n")+"`n",[Text.UTF8Encoding]::new($false))
Write-Host "Prepared: $file"
if($Mode -eq 'Package'){return}
$target=(& (Join-Path $PSScriptRoot 'resolve-entity-ssh.ps1') -Server $Server -RemoteUser $RemoteUser).Target
$source | & ssh @options $target "~/Desktop/sts2-rl/.venv-ppo/bin/python -u -"
if($LASTEXITCODE -ne 0){throw "AR22 $Mode failed ($LASTEXITCODE). Prior experiment files are preserved."}
