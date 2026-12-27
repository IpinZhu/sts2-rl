[CmdletBinding()]
param(
    [ValidateSet('Launch', 'Status', 'ReplayStatus', 'ConfirmStatus', 'Act2Status', 'SplitStatus', 'CombatStatus', 'CombatConfirmStatus', 'ResourcesStatus', 'BossStatus', 'DistillStatus', 'DistillConfirmStatus', 'BossPPOStatus', 'EarlyBossStatus', 'Act2BossStatus', 'Act2BossConfirmStatus', 'Act1BossStatus', 'Act1BossConfirmStatus', 'EliteCardsStatus', 'EliteStatus')]
    [string]$Mode = 'Status',
    [ValidateSet('cuda', 'cpu')]
    [string]$Device = 'cuda',
    [switch]$Smoke,
    [double]$MaxHours = 6
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$kind = if ($Smoke) { 'smoke' } else { 'train' }
if ($Device -eq 'cuda') { $kind += '-gpu' }
$out = Join-Path $root "data\runs\local-a3-v115-$kind"
$record = Join-Path $out 'launcher.json'
$progress = Join-Path $out 'progress.json'
$summary = Join-Path $out 'summary.json'

function Read-LocalTrainingSnapshot([string]$Path) {
    # Allow the trainer to atomically replace the file while we read this version.
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = [IO.File]::Open($Path, 'Open', 'Read', $share)
    try {
        $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8)
        try { return $reader.ReadToEnd() }
        finally { $reader.Dispose() }
    } finally {
        $stream.Dispose()
    }
}

function Test-LocalTrainingLock([string]$Directory = $out) {
    # Windows run_lock() in train_alphadefect_ppo.py locks byte zero.
    $path = Join-Path $Directory '.training.lock'
    if (!(Test-Path -LiteralPath $path)) { return $false }
    $stream = [IO.File]::Open($path, 'Open', 'ReadWrite', 'ReadWrite')
    try {
        $stream.Lock(0, 1)
        $stream.Unlock(0, 1)
        return $false
    } catch [IO.IOException] {
        if (($_.Exception.HResult -band 65535) -eq 33) { return $true }
        throw
    } finally {
        $stream.Dispose()
    }
}

if ($Mode -in 'CombatStatus', 'CombatConfirmStatus', 'ResourcesStatus', 'BossStatus', 'DistillStatus', 'DistillConfirmStatus', 'BossPPOStatus', 'EarlyBossStatus', 'Act2BossStatus', 'Act2BossConfirmStatus', 'Act1BossStatus', 'Act1BossConfirmStatus', 'EliteCardsStatus', 'EliteStatus') {
    if ($Mode -eq 'EliteStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-elite-distill-v1'
        $names = 'data0','data1','training','pilot\part0','pilot\part1','pilot\part2'
        if (Test-Path -LiteralPath (Join-Path $study 'confirm')) {
            $names += 'confirm\part0','confirm\part1','confirm\part2'
        }
    } elseif ($Mode -eq 'EliteCardsStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-elite-cards-v1'
        $names = 'part0', 'part1', 'part2'
    } elseif ($Mode -eq 'Act1BossConfirmStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-act1-boss-confirm-v1'
        $names = 'part0', 'part1', 'part2'
    } elseif ($Mode -eq 'Act1BossStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-act1-boss-distill-v1'
        $names = 'data0', 'data1', 'training', 'ref0', 'ref1', 'eval0', 'eval1', 'repeat'
    } elseif ($Mode -eq 'Act2BossConfirmStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-act2-boss-confirm-v1'
        $names = 'part0', 'part1', 'part2'
    } elseif ($Mode -eq 'Act2BossStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-act2-boss-distill-v1'
        $names = 'data0', 'data1', 'training', 'ref0', 'ref1', 'eval0', 'eval1', 'repeat'
    } elseif ($Mode -eq 'EarlyBossStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-early-boss-v1'
        $names = 'part0', 'part1', 'direct'
    } elseif ($Mode -eq 'BossPPOStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-boss-ppo-v1'
        $names = 'training', 'ref0', 'ref1', 'eval0', 'eval1', 'loss-audit'
    } elseif ($Mode -eq 'DistillConfirmStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-boss-distill-confirm-v1'
        $names = 'part0', 'part1', 'part2'
    } elseif ($Mode -eq 'DistillStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-boss-distill-v1'
        $names = 'data0', 'data1', 'reference', 'training', 'evaluation', 'direct'
    } elseif ($Mode -eq 'BossStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-boss-v1'
        $names = 'G2', 'Combat', 'shop', 'boss', 'opening-verified'
    } elseif ($Mode -eq 'ResourcesStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-act3-resources-v1'
        $names = 'part0', 'part1', 'part2'
    } elseif ($Mode -eq 'CombatConfirmStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-combat-confirm-v1'
        $names = 'part0', 'part1', 'part2'
    } else {
        $study = Join-Path $root 'data\runs\local-g2-v115-combat-v1'
        $names = 'stability', 'training', 'evaluation\G2', 'evaluation\Combat0', 'evaluation\Combat1', 'evaluation\Combat2', 'recheck'
    }
    $total = 0
    foreach ($name in $names) {
        $dir = Join-Path $study $name
        $path = Join-Path $dir 'progress.json'
        $status = 'pending'
        $count = ''
        if (Test-Path -LiteralPath $path) {
            $state = Read-LocalTrainingSnapshot $path | ConvertFrom-Json
            $status = $state.status
            if ($status -eq 'running' -and !(Test-LocalTrainingLock $dir)) { $status = 'inactive' }
            if ($state.planned) {
                $count = "$($state.completed)/$($state.planned) $($state.phase)"
                if (($Mode -ne 'EarlyBossStatus' -or ($name -ne 'direct' -and $state.phase -ne 'audit')) -and
                    ($Mode -ne 'EliteCardsStatus' -or $state.phase -ne 'audit')) {
                    $total += [int]$state.completed
                }
            }
        }
        '{0,-20} {1,-10} {2}' -f $name, $status, $count
    }
    if ($Mode -eq 'EliteStatus') {
        foreach ($phase in 'pilot','confirm') {
            $report = Join-Path $study "$phase\summary.json"
            if (Test-Path -LiteralPath $report) {
                $r = (Read-LocalTrainingSnapshot $report | ConvertFrom-Json).full
                '{0}: baseline {1} vs Elite {2}, {3} pairs, {4:+0.00;-0.00;0.00} pp, {5} excluded' -f $phase, $r.control, $r.treatment, $r.complete_pairs, $r.delta_pp, $r.unknown_pairs
            }
        }
        return
    }
    if ($Mode -eq 'BossStatus') {
        foreach ($trial in 'shop','boss','opening-verified') {
            $path = Join-Path $study "$trial\summary.json"
            if (Test-Path -LiteralPath $path) {
                $s = (Read-LocalTrainingSnapshot $path | ConvertFrom-Json).total
                "$trial G2 $($s.baseline) vs variant $($s.variant) wins in $($s.complete_pairs) pairs"
            }
        }
        return
    }
    if ($Mode -eq 'CombatConfirmStatus') { "Total: $total/8192 episodes" }
    $result = Join-Path $study 'summary.json'
    if ($Mode -eq 'EliteCardsStatus') {
        "Total: $total/2048 seed triples ($($total * 3)/6144 episodes)"
        if (Test-Path -LiteralPath $result) {
            $final = Read-LocalTrainingSnapshot $result | ConvertFrom-Json
            foreach ($arm in 'Elite','Cards') {
                $r = $final.full.$arm
                '{0}: baseline {1} vs teacher {2}, {3} complete triples, {4:+0.00;-0.00;0.00} pp, {5} excluded' -f $arm, $r.control, $r.treatment, $r.complete_pairs, $r.delta_pp, $r.unknown_pairs
            }
        }
        return
    }
    if ($Mode -in 'Act2BossStatus', 'Act2BossConfirmStatus', 'Act1BossStatus', 'Act1BossConfirmStatus') {
        if ($Mode -in 'Act1BossConfirmStatus', 'Act2BossConfirmStatus') { "Total: $total/4096 seed pairs" }
        if (Test-Path -LiteralPath $result) {
            $final = Read-LocalTrainingSnapshot $result | ConvertFrom-Json
            $candidate = if ($Mode -in 'Act1BossStatus','Act1BossConfirmStatus') { 'Act1Boss' } else { 'Act2Boss' }
            $measures = if ($candidate -eq 'Act1Boss') { 'full','act2','act3' } else { 'full','act3' }
            foreach ($name in $measures) {
                $r = $final.$name
                '{0}: baseline {1} vs {6} {2}, {3} pairs, {4:+0.00;-0.00;0.00} pp, {5} unknown' -f $name, $r.control, $r.treatment, $r.complete_pairs, $r.delta_pp, $r.unknown_pairs, $candidate
            }
        }
        return
    }
    if ($Mode -eq 'EarlyBossStatus') {
        "Total: $total/2048 seeds (four arms)"
        $checkPath = Join-Path $study 'direct\summary.json'
        if (Test-Path -LiteralPath $checkPath) {
            $check = Read-LocalTrainingSnapshot $checkPath | ConvertFrom-Json
            $flips = @($check.differences | Where-Object { $_.changed_outcome }).Count
            "Direct check: $($check.games) games, $($check.differences.Count) differing traces, $flips changed outcomes"
        }
        $fixedPath = Join-Path $study 'fixed\summary.json'
        if (Test-Path -LiteralPath $fixedPath) {
            $fixed = Read-LocalTrainingSnapshot $fixedPath | ConvertFrom-Json
            "Fixed teacher: $($fixed.games) exact matches, $($fixed.same_features)/$($fixed.first_changes) first differences with identical public candidate features"
        }
        if (Test-Path -LiteralPath $result) {
            $final = Read-LocalTrainingSnapshot $result | ConvertFrom-Json
            foreach ($name in 'Act1','Act2','Both') {
                $r = $final.comparisons.$name
                '{0}: base {1} vs teacher {2} wins, {3} pairs, {4:+0.00;-0.00;0.00} pp, {5} unknown' -f $name, $r.control, $r.treatment, $r.complete_pairs, $r.delta_pp, $r.unknown_pairs
            }
        }
        return
    }
    if ($Mode -eq 'BossPPOStatus') {
        if (Test-Path -LiteralPath $result) {
            $final = Read-LocalTrainingSnapshot $result | ConvertFrom-Json
            foreach ($metric in 'full','final_fights') {
                $r = $final.$metric
                '{0}: distilled {1} vs PPO {2} wins, {3} pairs, {4:+0.00;-0.00;0.00} pp, {5} unknown' -f $metric, $r.Distilled, $r.PPO, $r.complete_pairs, $r.delta_pp, $r.unknown_pairs
            }
        }
        return
    }
    if ($Mode -eq 'DistillConfirmStatus') { "Total: $total/4096 seed pairs" }
    if ($Mode -in 'DistillStatus', 'DistillConfirmStatus') {
        if (Test-Path -LiteralPath $result) {
            $final = Read-LocalTrainingSnapshot $result | ConvertFrom-Json
            foreach ($metric in 'full','final_fights') {
                $r = $final.$metric
                '{0}: G2 {1} vs Boss {2} wins, {3} pairs, {4:+0.00;-0.00;0.00} pp, {5} unknown' -f $metric, $r.G2, $r.Boss, $r.complete_pairs, $r.delta_pp, $r.unknown_pairs
            }
        }
        return
    }
    if ($Mode -eq 'ResourcesStatus') {
        "Verified: $total/5679 replays"
        if (Test-Path -LiteralPath $result) {
            $final = Read-LocalTrainingSnapshot $result | ConvertFrom-Json
            "Both entered Act 3: $($final.common.n) pairs. Combat net wins: $($final.common.net)"
        }
        return
    }
    if (Test-Path -LiteralPath $result) {
        $final = Read-LocalTrainingSnapshot $result | ConvertFrom-Json
        foreach ($arm in 'G2','Combat') {
            $r = $final.evaluation.$arm
            '{0,-8} {1}/{2} wins ({3:F2}%), {4} unknown' -f $arm, ([int]$r.outcomes.won), $r.complete, $r.win_rate_pp, $r.unknown
        }
        $w = $final.strict.wins
        if ($w.complete_pairs) {
            'Combat - G2: {0:+0.00;-0.00;0.00} pp, {1} gained, {2} lost, {3} pairs, p={4:F3}' -f $w.delta_pp, $w.gained, $w.lost, $w.complete_pairs, $w.exact_p_two_sided
        }
    }
    return
}

if ($Mode -in 'ReplayStatus', 'ConfirmStatus', 'Act2Status', 'SplitStatus') {
    if ($Mode -eq 'SplitStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-act2-split-v1'
        $names = 'previous', 'new0', 'new1'
    } elseif ($Mode -eq 'Act2Status') {
        $study = Join-Path $root 'data\runs\local-g2-v115-act2-ppo-v1'
        $names = 'G2', 'Act2'
        $diagnostic = Join-Path $root 'data\runs\local-g2-v115-act3-switch-v1'
        if (Test-Path -LiteralPath $diagnostic) { $names += 'MixedAct3' }
    } elseif ($Mode -eq 'ConfirmStatus') {
        $study = Join-Path $root 'data\runs\local-g2-v115-confirm-v1'
        $names = 'G2', 'Control', 'Mixed'
    } else {
        $study = Join-Path $root 'data\runs\local-g2-v115-replay-v1'
        $names = 'source', 'Control', 'Mixed'
    }
    foreach ($name in $names) {
        $dir = if ($name -eq 'MixedAct3') { $diagnostic } else { Join-Path $study $name }
        $path = Join-Path $dir 'progress.json'
        $held = Test-LocalTrainingLock $dir
        $state = if (Test-Path -LiteralPath $path) {
            Read-LocalTrainingSnapshot $path | ConvertFrom-Json
        } else { $null }
        $status = if (!$state) { 'pending' }
                  elseif (!$held -and $state.status -eq 'running') { 'inactive' }
                  else { $state.status }
        $label = if ($name -eq 'source') { 'G2' } else { $name }
        $count = if ($state.planned) { "$($state.completed)/$($state.planned)" } else { '' }
        $report = Join-Path $dir 'summary.json'
        if ($Mode -ne 'SplitStatus' -and $status -eq 'complete' -and (Test-Path -LiteralPath $report)) {
            $stats = (Read-LocalTrainingSnapshot $report | ConvertFrom-Json).evaluation.$label
            $rate = if ($stats.complete) { '{0:F2}%' -f $stats.win_rate_pp } else { 'n/a' }
            $count = '{0}/{1} wins ({2}), {3} unknown' -f ([int]$stats.outcomes.won), $stats.complete, $rate, $stats.unknown
        }
        '{0,-9} {1,-9} {2} {3}' -f $label, $status, $state.phase, $count
    }
    $reports = @(Join-Path $study 'summary.json')
    if ($Mode -eq 'Act2Status') { $reports += Join-Path $diagnostic 'summary.json' }
    foreach ($result in $reports) {
        if (!(Test-Path -LiteralPath $result)) { continue }
        $final = Read-LocalTrainingSnapshot $result | ConvertFrom-Json
        if ($Mode -eq 'SplitStatus') {
            $final = $final.fresh
            foreach ($arm in 'G2', 'Combat', 'Noncombat', 'Both') {
                $stats = $final.evaluation.$arm
                '{0,-10} {1}/{2} wins, {3} unknown' -f $arm, $stats.wins, $stats.complete, $stats.unknown
            }
        }
        foreach ($comparison in $final.comparisons.PSObject.Properties.Name) {
            $wins = $final.comparisons.$comparison.wins
            if ($wins.complete_pairs) {
                '{0}: {1:+0.00;-0.00;0.00} pp, {2} gained, {3} lost, p={4:F3}' -f ($comparison -replace '_minus_', ' - '), $wins.delta_pp, $wins.gained, $wins.lost, $wins.exact_p_two_sided
            }
        }
    }
    return
}

function Get-LocalTrainer {
    if (Test-Path -LiteralPath $record) {
        $info = Get-Content -LiteralPath $record -Raw | ConvertFrom-Json
        $job = Get-Process -Id $info.pid -ErrorAction SilentlyContinue
        if ($job -and $job.StartTime.ToUniversalTime().Ticks.ToString() -eq $info.started) {
            return $job
        }
    }
}

$active = Get-LocalTrainer
$locked = Test-LocalTrainingLock
if ($Mode -eq 'Launch' -and !$active -and !$locked -and !(Test-Path -LiteralPath $summary)) {
    if ($MaxHours -le 0 -or [double]::IsInfinity($MaxHours) -or [double]::IsNaN($MaxHours)) {
        throw 'MaxHours must be finite and positive.'
    }
    $null = New-Item -ItemType Directory -Path $out -Force
    $run = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $arguments = @('-X', 'utf8', '-u', '-m', 'scripts.train_entity_local',
                   '--device', $Device.ToLowerInvariant(), '--max-hours', $MaxHours.ToString([cultureinfo]::InvariantCulture))
    if ($Smoke) { $arguments += '--smoke' }
    $active = Start-Process -FilePath $python -WorkingDirectory $root -ArgumentList $arguments `
        -WindowStyle Hidden -RedirectStandardOutput "$out\$run.log" `
        -RedirectStandardError "$out\$run.err" -PassThru
    @{pid=$active.Id; started=$active.StartTime.ToUniversalTime().Ticks.ToString(); run=$run} |
        ConvertTo-Json | Set-Content -LiteralPath $record -Encoding UTF8
    if ($active.WaitForExit(3500)) {
        if ($active.ExitCode -ne 0) {
            Get-Content -LiteralPath "$out\$run.err" -Encoding UTF8 -Tail 20
            throw "Local A3 exited with code $($active.ExitCode)."
        }
        $active = $null
    }
}
if ($active) { "Local A3 $kind running (PID $($active.Id))" }
elseif ($locked) { "Local A3 $kind running (training lock held)" }
else { "Local A3 $kind inactive" }
if (Test-Path -LiteralPath $summary) {
    Read-LocalTrainingSnapshot $summary
} else {
    if (Test-Path -LiteralPath $progress) {
        $state = Read-LocalTrainingSnapshot $progress | ConvertFrom-Json
        if (!$active -and !$locked -and $state.status -eq 'running') {
            Write-Warning 'Last recorded progress only. No active launcher detected.'
        }
        $state | ConvertTo-Json
    }
    if (Test-Path -LiteralPath $record) {
        $run = (Get-Content -LiteralPath $record -Raw | ConvertFrom-Json).run
        Get-Content -LiteralPath "$out\$run.log" -Tail 4 -Encoding UTF8
        if (!$active -and !$locked) { Get-Content -LiteralPath "$out\$run.err" -Tail 15 -Encoding UTF8 }
    }
}
