$ErrorActionPreference = 'Stop'
$taskRepo = 'C:\Users\86138\Desktop\MaleCNS\malecns_fusion_nav\malecns_fusion_nav'
Set-Location -LiteralPath $taskRepo
$taskOutput = 'research/dna_steering/results/go2_e0_20261103_01'
$taskStatus = Join-Path $taskRepo "$taskOutput/training_status.json"
function Write-TrainingStatus([string]$phase, [string]$detail) {
    $taskRecord = [ordered]@{ phase = $phase; detail = $detail; target_rounds = 128; timestamp = (Get-Date).ToString('o'); confirmation_started = $false }
    [System.IO.File]::WriteAllText($taskStatus, ($taskRecord | ConvertTo-Json), [System.Text.UTF8Encoding]::new($false))
}
Write-TrainingStatus 'waiting_for_initial_training' 'Initial 64-round training remains active; automatic common-budget continuation is queued.'
Wait-Process -Id 126256 -ErrorAction SilentlyContinue
if (-not (Test-Path -LiteralPath "$taskOutput/formal_training_complete.json")) {
    Write-TrainingStatus 'initial_training_failed' 'Initial process exited without its completion record. Inspect its saved checkpoints before resuming.'
    exit 1
}
Write-TrainingStatus 'training_extension' 'Continuing every matched method from round64 to round128 with16 CPU workers. Independent confirmation remains unopened.'
& '.\.venv-go2\Scripts\python.exe' -u -m research.dna_steering.go2.e0_run finalize $taskOutput --workers 16 --device cpu
if ($LASTEXITCODE -ne 0) {
    Write-TrainingStatus 'extension_failed' 'Continuation returned a nonzero exit code; see background_training.err.log and saved checkpoints.'
    exit $LASTEXITCODE
}
Write-TrainingStatus 'training_complete' 'All matched128-round training is finished. Await user notification before independent confirmation and scientific analysis.'
