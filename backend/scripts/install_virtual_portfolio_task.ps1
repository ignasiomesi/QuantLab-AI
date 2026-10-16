[CmdletBinding()]
param(
    [string]$TaskName = "QuantLabAI-VirtualPortfolioCycle",
    [ValidatePattern("^([01][0-9]|2[0-3]):[0-5][0-9]$")]
    [string]$StartTime = "20:00",
    [ValidateSet("PAPER_ONLY")]
    [string]$Mode = "PAPER_ONLY"
)

$ErrorActionPreference = "Stop"
$backendRoot = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $backendRoot
$pythonPath = Join-Path $backendRoot ".venv\Scripts\python.exe"
$cyclePath = Join-Path $backendRoot "scripts\run_scheduled_cycle.py"
$envPath = Join-Path $backendRoot ".env.local"
$markerPath = Join-Path $backendRoot "data\virtual-portfolio-automation-task.json"

if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw "No se encontró el intérprete del entorno virtual: $pythonPath"
}
if (-not (Test-Path -LiteralPath $cyclePath -PathType Leaf)) {
    throw "No se encontró el ciclo autónomo de carteras: $cyclePath"
}
if (-not (Test-Path -LiteralPath $envPath -PathType Leaf)) {
    throw "Falta backend\.env.local. Configura OHLC_API_KEY antes de instalar la tarea."
}

$time = [DateTime]::ParseExact($StartTime, "HH:mm", [Globalization.CultureInfo]::InvariantCulture)
$action = New-ScheduledTaskAction `
    -Execute $pythonPath `
    -Argument "-u `"$cyclePath`" --target virtual --mode PAPER_ONLY --task-name `"$TaskName`"" `
    -WorkingDirectory $backendRoot
$trigger = New-ScheduledTaskTrigger -Daily -At $time
$settings = New-ScheduledTaskSettingsSet `
    -MultipleInstances IgnoreNew `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 10)
$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Principal $principal `
    -Description "QuantLab AI: autonomía de carteras exclusivamente virtual" `
    -Force | Out-Null

New-Item -ItemType Directory -Path (Split-Path -Parent $markerPath) -Force | Out-Null
$marker = [ordered]@{
    task_name = $TaskName
    status = "registered"
    frequency = "daily"
    schedule_time = $StartTime
    configured_at_utc = [DateTime]::UtcNow.ToString("o")
    project_root = $projectRoot
    mode = $Mode
    timezone = [TimeZoneInfo]::Local.Id
    execution_wrapper = "run_scheduled_cycle.py"
    observability = "persistent_jsonl_journal_and_separate_stdout_stderr"
}
$marker | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $markerPath -Encoding UTF8

Write-Output "Tarea registrada: $TaskName"
Write-Output "Horario configurado: $StartTime (hora local de Windows; zona: $([TimeZoneInfo]::Local.Id))."
Write-Output "Modo configurado: $Mode (solo capital virtual; no existe ejecución real)."
Write-Output "No se ejecutó el ciclo durante la instalación."
