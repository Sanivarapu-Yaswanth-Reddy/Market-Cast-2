# MarketCast nightly data update (Task Scheduler entry point). Logs to reports/nightly/<date>.log.
Set-Location "C:\Users\PC\OneDrive\Desktop\Market Cast"
$env:PYTHONPATH = "src"; $env:PYTHONUNBUFFERED = "1"
$py = "$env:USERPROFILE\.conda\envs\marketcast-data\python.exe"
New-Item -ItemType Directory -Force "reports\nightly" | Out-Null
$log = "reports\nightly\$(Get-Date -Format yyyy-MM-dd).log"
& $py -m marketcast nightly *>> $log
exit $LASTEXITCODE
