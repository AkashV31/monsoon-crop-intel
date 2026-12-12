# Registers a Windows scheduled task that runs the weekly refresh every Monday at 06:00.
# Run once from the project folder:   powershell -ExecutionPolicy Bypass -File scripts\schedule_weekly_refresh.ps1
# Remove it again with:               Unregister-ScheduledTask -TaskName "MonsoonCropRefresh" -Confirm:$false
# Linux/macOS equivalent (crontab -e):  0 6 * * 1  cd /path/to/project && .venv/bin/python -m pipelines.refresh >> logs/refresh.log 2>&1
param(
    [string]$TaskName = "MonsoonCropRefresh",
    [string]$At = "06:00"
)
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Virtual environment not found at $python. Run the setup step first." }
$action = New-ScheduledTaskAction -Execute $python -Argument "-m pipelines.refresh" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "Weekly data refresh + monitoring for the Monsoon & Crop Yield platform" -Force | Out-Null
Write-Host "Registered '$TaskName': every Monday at $At (runs as the current user, only when logged on)."
