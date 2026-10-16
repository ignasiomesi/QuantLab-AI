[CmdletBinding()]
param(
    [string]$TaskName = "QuantLabAI-VirtualPortfolioCycle"
)

$ErrorActionPreference = "Stop"
$backendRoot = Split-Path -Parent $PSScriptRoot
$markerPath = Join-Path $backendRoot "data\virtual-portfolio-automation-task.json"

$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -ne $task) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Tarea eliminada: $TaskName"
} else {
    Write-Output "La tarea no estaba registrada: $TaskName"
}

if (Test-Path -LiteralPath $markerPath -PathType Leaf) {
    Remove-Item -LiteralPath $markerPath -Force
}
Write-Output "No se modificaron bases de datos, experimentos ni datasets."
