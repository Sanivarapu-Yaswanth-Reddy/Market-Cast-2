<#
MarketCast on Google Cloud Vertex AI: upload, train, monitor, fetch.  Run from the project folder in PowerShell.

  .\scripts\cloud_vertex.ps1 setup                      # once: project, bucket
  .\scripts\cloud_vertex.ps1 upload-data                # once per data rebuild (~1.8 GB: targets, features, graph)
  .\scripts\cloud_vertex.ps1 upload-code                # after every code change (small)
  .\scripts\cloud_vertex.ps1 submit -Config model/p4_gen.yaml -Name p4-gen -Fold F4 -Hours 6
  .\scripts\cloud_vertex.ps1 status                     # recent jobs and their state
  .\scripts\cloud_vertex.ps1 logs -Job <id>             # the job's console output
  .\scripts\cloud_vertex.ps1 fetch                      # copy runs/ and reports/scores/ back to this PC
  .\scripts\cloud_vertex.ps1 fetch-registry             # only the cloud run registry (multiple-testing count)
  .\scripts\cloud_vertex.ps1 cancel -Job <id>

COST GUARDS (owner ceiling: US$290 in total, decided 2026-11-26)
  * Every job has a hard TIMEOUT (-Hours, default 6, maximum 12 here): Google stops it at that point.
  * Budget "MarketCast cap" = hard spend cap of Rs 20,000 / month on Vertex AI for this project (pauses the
    service when reached; resets monthly). Budget "All services alert" e-mails at 10/25/50/90/100% of Rs 24,000.
  * One GPU (g2-standard-8 + 1 NVIDIA L4). No VM is left running: a custom job releases its machine on exit.
  * Checkpoints are copied to the bucket every 10 minutes, so re-submitting the same command RESUMES.
Data never goes to git; the bucket is private to the project.
#>
param(
  [Parameter(Position = 0, Mandatory = $true)]
  [ValidateSet("setup", "upload-data", "upload-code", "submit", "status", "logs", "fetch", "fetch-registry", "cancel", "images")]
  [string]$Action,
  [string]$Config = "model/p4_gen.yaml",
  [string]$Name = "p4-gen",
  [string]$Fold = "F4",
  [int]$Seed = 0,
  [ValidateRange(0.25, 12)][double]$Hours = 6,
  [string[]]$Set = @(),
  [string]$Score = "",                 # e.g. "val:16:5" = after training, score split val with 16 paths, every 5th date;
                                       # several specs joined by "+", optional 4th field = fold layout horizon (D-37)
  [switch]$Smoke,
  # How Google finds the GPU: OnDemand (start now or fail), Flex (Dynamic Workload Scheduler: queue until an L4
  # frees up, at most -WaitHours; same machine), Spot (cheaper, can be stopped at any time; re-submit resumes)
  [ValidateSet("OnDemand", "Flex", "Spot")][string]$Strategy = "Flex",
  [ValidateRange(0.5, 24)][double]$WaitHours = 8,
  # L4 = g2-standard-8 + NVIDIA L4 (bf16, faster); T4 = n1-standard-8 + NVIDIA T4 (no bf16: mixed precision off).
  # Flex and Spot jobs count against the PREEMPTIBLE GPU quota of that type, on-demand against the normal quota.
  [ValidateSet("L4", "T4")][string]$Gpu = "L4",
  [string]$Job = "",
  [string]$Image = "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest"
)
# "Continue", not "Stop": Windows PowerShell 5.1 turns ANY stderr text of a native program into an error when
# redirected, so an expected "not found" from an existence check would abort the script. Real failures are caught
# by checking the exit code (gc_ below) and by explicit `throw`.
$ErrorActionPreference = "Continue"
$Project = "market-cast-515916"
$Region = "us-central1"
$Bucket = "$Project-marketcast"
$Root = Split-Path -Parent $PSScriptRoot
$G = "$env:USERPROFILE\google-cloud-sdk\bin\gcloud.cmd"
if (-not (Test-Path $G)) { throw "Google Cloud CLI not found at $G" }
# --quiet everywhere: gcloud otherwise stops to ask questions (e.g. "enable this API?"), which hangs an unattended call
function gc_ { & $G --quiet @args; if ($LASTEXITCODE -ne 0) { throw "gcloud $($args -join ' ') failed ($LASTEXITCODE)" } }

# Where the data caches live on this PC: same rule as marketcast/__init__.py (env var, then <project>\data, then ..\data)
function Get-DataRoot {
  if ($env:MARKETCAST_DATA) { return $env:MARKETCAST_DATA }
  $inside = Join-Path $Root "data"
  if ((Test-Path $inside) -and (Get-ChildItem $inside -Force | Select-Object -First 1)) { return $inside }
  return (Join-Path (Split-Path -Parent $Root) "data")
}

switch ($Action) {
  "setup" {
    gc_ config set project $Project
    gc_ services enable aiplatform.googleapis.com storage.googleapis.com logging.googleapis.com
    cmd /c "`"$G`" storage buckets describe gs://$Bucket --format=value(name) >nul 2>nul"
    if ($LASTEXITCODE -ne 0) {
      gc_ storage buckets create "gs://$Bucket" --location=$Region --uniform-bucket-level-access --public-access-prevention
    }
    "bucket gs://$Bucket ready"
  }
  "upload-data" {
    $d = Get-DataRoot
    foreach ($s in "targets", "features", "graph") {
      if (-not (Test-Path "$d\$s")) { throw "missing $d\$s; build it first (python -m marketcast targets build / features build / graph build)" }
      gc_ storage rsync "$d\$s" "gs://$Bucket/data/$s" --recursive --delete-unmatched-destination-objects
    }
    "data uploaded from $d"
  }
  "upload-code" {
    $tmp = Join-Path $env:TEMP "mc_code"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    New-Item -ItemType Directory $tmp | Out-Null
    # Linux line endings for the shell script, whatever git or the editor did on Windows
    $sh = [IO.File]::ReadAllText("$Root\cloud\job_entry.sh") -replace "`r`n", "`n"
    [IO.File]::WriteAllText("$tmp\job_entry.sh", $sh, (New-Object Text.UTF8Encoding($false)))
    & tar.exe -czf "$tmp\marketcast_code.tgz" -C $Root --exclude="__pycache__" src configs pyproject.toml
    if ($LASTEXITCODE -ne 0) { throw "tar failed" }
    gc_ storage cp "$tmp\marketcast_code.tgz" "gs://$Bucket/code/"
    # job_entry.sh only when it changed: running jobs read it lazily through the bucket mount, and replacing it
    # under them kills them with "Stale file handle" before their final sync (b6-tft-long-F4-s0, 2026-11-29)
    $cur = Join-Path $tmp "job_entry.bucket.sh"
    gc_ storage cp "gs://$Bucket/code/job_entry.sh" $cur 2>$null
    if (-not (Test-Path $cur) -or (Get-FileHash $cur).Hash -ne (Get-FileHash "$tmp\job_entry.sh").Hash) {
      # poka-yoke (workforce audit B4): a warning was not enough, so refuse while any job could still read it
      $live = & $G --quiet ai custom-jobs list --project=$Project --region=$Region --limit=20 --format="value(displayName,state)" 2>$null |
        Where-Object { $_ -match "JOB_STATE_(RUNNING|PENDING|QUEUED)" }
      if ($live) {
        "job_entry.sh changed but these jobs are still live, so it was NOT uploaded (code bundle was):"
        $live
        "re-run upload-code once they have finished"
      } else {
        "job_entry.sh changed and no job is live: uploading it"
        gc_ storage cp "$tmp\job_entry.sh" "gs://$Bucket/code/"
      }
    }
    "code uploaded ({0:N1} MB)" -f ((Get-Item "$tmp\marketcast_code.tgz").Length / 1MB)
  }
  "submit" {
    $run = "$Name-$Fold-s$Seed" + ($(if ($Smoke) { "-smoke" } else { "" }))
    $machine, $accel = $(if ($Gpu -eq "T4") { "n1-standard-8", "NVIDIA_TESLA_T4" } else { "g2-standard-8", "NVIDIA_L4" })
    $train = "python -m marketcast train --config $Config --fold $Fold --seed $Seed --resume --set name=$Name --set train.allow_before_g2=true"
    if ($Gpu -eq "T4") { $train += " --set train.amp=false" }       # T4 has no native bfloat16
    if ($Smoke) { $train += " --smoke" }
    foreach ($s in $Set) { $train += " --set $s" }
    $cmd = $train
    if ($Score) {
      # one or more "split:paths:every[:horizon]" specs joined by "+" (D-37: e.g. val:16:5+val:16:5:252 scores the
      # short layout and the long layout, ids <run> and <run>_L252)
      foreach ($spec in $Score.Split("+")) {
        $p = $spec.Split(":")
        $cmd += " && python -m marketcast eval score --run $run --split $($p[0]) --paths $($p[1]) --every $($p[2])"
        if ($p.Count -gt 3) { $cmd += " --horizon $($p[3])" }
      }
    }
    $secs = [int]($Hours * 3600)
    $yaml = @"
workerPoolSpecs:
  - machineSpec:
      machineType: $machine
      acceleratorType: $accel
      acceleratorCount: 1
    replicaCount: 1
    diskSpec:
      bootDiskType: pd-ssd
      bootDiskSizeGb: 100
    containerSpec:
      imageUri: $Image
      command: ["bash", "/gcs/$Bucket/code/job_entry.sh"]
      args: ["$Bucket", "$run", "--", "bash", "-c", "$cmd"]
scheduling:
  timeout: ${secs}s
"@
    # 2026-11-26: on-demand L4s in us-central1 were exhausted ("Resources are insufficient in region"); the job sat
    # 36 min and failed. Flex-start queues for capacity instead; the timeout still bounds the RUNNING time.
    if ($Strategy -eq "Flex") { $yaml += "`n  strategy: FLEX_START`n  maxWaitDuration: $([int]($WaitHours * 3600))s" }
    if ($Strategy -eq "Spot") { $yaml += "`n  strategy: SPOT" }
    $cfgFile = Join-Path $env:TEMP "mc_job_$run.yaml"
    [IO.File]::WriteAllText($cfgFile, $yaml, (New-Object Text.UTF8Encoding($false)))
    "submitting $run  (timeout $Hours h, $machine + 1x $accel, strategy $Strategy)"
    "  $cmd"
    gc_ ai custom-jobs create --project=$Project --region=$Region --display-name="mc-$run" --config=$cfgFile
  }
  "status" {
    gc_ ai custom-jobs list --project=$Project --region=$Region --limit=8 --sort-by=~createTime `
      --format="table(name.basename():label=JOB,displayName,state,createTime.date('%m-%d %H:%M'),endTime.date('%m-%d %H:%M'),error.message)"
  }
  "logs" {
    # last 200 lines of the job's console output (newest last); pending jobs have none yet
    if (-not $Job) { throw "pass -Job <id> (see: status)" }
    # gcloud lists newest first; reverse so the newest line is printed last. The provisioning heartbeat
    # ("Vertex AI is provisioning job running framework", every 5 s) is filtered out.
    # (single-word filter terms: Windows PowerShell 5.1 strips quotes inside arguments to native programs)
    $lines = & $G --quiet logging read ("resource.type=ml_job AND resource.labels.job_id=$Job AND " +
      "NOT textPayload:provisioning AND NOT jsonPayload.message:provisioning") `
      --project=$Project --limit=120 --freshness=2d --format="value(timestamp.date('%H:%M:%S'),jsonPayload.message,textPayload)"
    if ($lines) { [array]::Reverse($lines); $lines }
  }
  "fetch" {
    foreach ($s in "runs", "reports/scores") {
      $dst = Join-Path $Root ($s -replace "/", "\")
      New-Item -ItemType Directory -Force $dst | Out-Null
      # the cloud keeps its own run registry; never let it overwrite this PC's (both count as trials)
      & $G storage rsync "gs://$Bucket/$s" $dst --recursive --exclude="registry\.jsonl$" 2>$null
    }
    & $G storage cp "gs://$Bucket/runs/registry.jsonl" (Join-Path $Root "runs\registry_cloud.jsonl") 2>$null
    "fetched runs\ and reports\scores\ from gs://$Bucket (cloud registry -> runs\registry_cloud.jsonl)"
  }
  "fetch-registry" {
    # only the cloud run registry (workforce audit A5): a selective fetch of a few run / score files must still
    # refresh the multiple-testing count; runs\registry_cloud.jsonl is read by count_runs and eval compare
    gc_ storage cp "gs://$Bucket/runs/registry.jsonl" (Join-Path $Root "runs\registry_cloud.jsonl")
    "cloud registry -> runs\registry_cloud.jsonl"
  }
  "images" {
    # Google's prebuilt PyTorch GPU training images that exist right now (pick one for -Image)
    gc_ artifacts docker images list us-docker.pkg.dev/vertex-ai/training --include-tags `
      --filter="package~pytorch-gpu AND tags~latest" --format="table(package.basename(),tags,updateTime.date('%Y-%m-%d'))" --limit=100
  }
  "cancel" {
    if (-not $Job) { throw "pass -Job <id> (see: status)" }
    gc_ ai custom-jobs cancel $Job --project=$Project --region=$Region
  }
}
