# Two Vertex AI jobs queued for the same work on different GPUs: when one starts RUNNING, cancel the other,
# so only one GPU is ever billed. Stops when one runs or both have ended.
#   powershell -ExecutionPolicy Bypass -File cloud\race_jobs.ps1 -A <job id> -B <job id>
param([Parameter(Mandatory = $true)][string]$A, [Parameter(Mandatory = $true)][string]$B,
      [string]$Project = "market-cast-515916", [string]$Region = "us-central1", [int]$EverySeconds = 180)
$ErrorActionPreference = "Continue"
$gc = "$env:USERPROFILE\google-cloud-sdk\bin\gcloud.cmd"
function Get-JobState([string]$id) {
  $s = & cmd /c "`"$gc`" ai custom-jobs describe $id --project=$Project --region=$Region --format=value(state) --quiet 2>nul"
  return "$s".Trim()
}
$ended = "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_SUCCEEDED", "JOB_STATE_EXPIRED"
while ($true) {
  $sa, $sb = (Get-JobState $A), (Get-JobState $B)
  Write-Host "$((Get-Date).ToUniversalTime().ToString('HH:mm')) UTC  $A=$sa  $B=$sb"
  if ($sa -eq "JOB_STATE_RUNNING" -and $ended -notcontains $sb) { & $gc ai custom-jobs cancel $B --project=$Project --region=$Region --quiet; Write-Host "cancelled $B"; break }
  if ($sb -eq "JOB_STATE_RUNNING" -and $ended -notcontains $sa) { & $gc ai custom-jobs cancel $A --project=$Project --region=$Region --quiet; Write-Host "cancelled $A"; break }
  if (($ended -contains $sa) -and ($ended -contains $sb)) { Write-Host "both ended"; break }
  if (($sa -eq "JOB_STATE_RUNNING") -or ($sb -eq "JOB_STATE_RUNNING")) { Write-Host "one is running, the other has ended"; break }
  Start-Sleep -Seconds $EverySeconds
}
