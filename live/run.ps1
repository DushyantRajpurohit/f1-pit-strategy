# Live pit calls for the 2026 Qatar GP weekend.
#
#   powershell -ExecutionPolicy Bypass -File live\run.ps1 -Session fp3     # rehearsal, Sat 28 Nov 20:00 IST
#   powershell -ExecutionPolicy Bypass -File live\run.ps1 -Session race    # the test,  Sun 29 Nov 21:30 IST
#   powershell -ExecutionPolicy Bypass -File live\run.ps1 -Session race -Check   # check setup, start nothing
#
# Start it 15-30 minutes before the session. It opens two windows (recorder,
# converter) and runs the scorer in this one. Stop with Ctrl+C in each window
# after the chequered flag. Keep the PC awake for the whole session.

param(
    [ValidateSet("fp3", "race")] [string]$Session = "race",
    [switch]$NoPush,
    [switch]$Check
)
$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $PSScriptRoot
$openf1 = Join-Path (Split-Path -Parent $repo) "openf1"
$pyLive = Join-Path $repo ".venv\Scripts\python.exe"
$pyOpenf1 = Join-Path $openf1 ".venv\Scripts\python.exe"

$sessions = @{
    fp3  = @{ Key = 11423; Date = "2026-11-28"; Name = "2026-qatar-fp3-rehearsal" }
    race = @{ Key = 11428; Date = "2026-11-29"; Name = "2026-qatar-race" }
}
$s = $sessions[$Session]
$raceLaps = 57  # Lusail race distance (FP3 only rehearses the pipeline)

$work = Join-Path $repo "live\_work\$($s.Name)"
$recording = Join-Path $work "recording.txt"
$raw = Join-Path $work "raw"
$out = Join-Path $repo "live\$($s.Name)"

# --- checks ------------------------------------------------------------------
foreach ($p in @($pyLive, $pyOpenf1, (Join-Path $repo "models\three_lap.txt"), (Join-Path $repo "models\safety_car.txt"))) {
    if (-not (Test-Path $p)) { throw "Missing: $p" }
}
& $pyOpenf1 -c "import fastf1_livetiming.signalrcore.client" ; if (-not $?) { throw "openf1 venv lacks fastf1_livetiming" }
$env:PYTHONPATH = Join-Path $openf1 "src"
& $pyOpenf1 -c "from openf1.services.ingestor_livetiming.core.processing.main import process_message" ; if (-not $?) { throw "openf1 source not importable" }
Remove-Item Env:PYTHONPATH
& $pyLive -c "import pitstrat.live" ; if (-not $?) { throw "pitstrat not importable" }

if (-not $NoPush) {
    # Push as DushyantRajpurohit from this window only; gh's active account is not changed.
    $env:GH_TOKEN = (gh auth token -u DushyantRajpurohit)
    if (-not $env:GH_TOKEN) { throw "No gh token for DushyantRajpurohit" }
    $who = (gh api user --jq .login)
    if ($who -ne "DushyantRajpurohit") { throw "Token belongs to $who" }
    git -C $repo ls-remote --exit-code origin HEAD | Out-Null
    if (-not $?) { throw "Can't reach the GitHub repo" }
}
Write-Host "OK: $Session -> session $($s.Key), predictions to $out$(if ($NoPush) {' (no push)'} else {', pushed as DushyantRajpurohit'})"
if ($Check) { return }

# --- run ---------------------------------------------------------------------
New-Item -ItemType Directory -Force $raw | Out-Null

Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "`$host.UI.RawUI.WindowTitle = 'F1 recorder'; & '$pyOpenf1' '$repo\live\record.py' '$recording' 7200"
)
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "`$host.UI.RawUI.WindowTitle = 'F1 converter'; `$env:PYTHONPATH = '$openf1\src'; & '$pyOpenf1' '$repo\live\convert.py' '$recording' '$raw' $($s.Key)"
)

$host.UI.RawUI.WindowTitle = "F1 pit calls"
$runArgs = @("-m", "pitstrat.live", "run", "--raw", $raw, "--session-key", $s.Key, "--circuit", "Lusail",
          "--date", $s.Date, "--race-laps", $raceLaps, "--out", $out, "--commit")
if (-not $NoPush) { $runArgs += "--push" }
Set-Location $repo
& $pyLive -u @runArgs
