param(
    [ValidateSet('all', 'mnist', 'car', 'donkeycar')][string]$Dataset = 'all',
    [string]$MnistData = 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\code\tests\testdata\MNIST_data\mnist.pkl',
    [string]$CarData = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data',
    [string]$DonkeyData = 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $repo '.pytest_cache'
New-Item -ItemType Directory -Path $cache -Force | Out-Null
$output = Join-Path $cache "agent-course-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $output | Out-Null

$csvPath = Join-Path $CarData 'driving_log.csv'
if (!(Test-Path -LiteralPath $csvPath -PathType Leaf)) {
    $nested = Join-Path $CarData 'data'
    if (Test-Path -LiteralPath (Join-Path $nested 'driving_log.csv') -PathType Leaf) {
        $CarData = $nested
    }
}

$datasets = @{
    mnist = @('--data', $MnistData, '--train-samples', '64', '--val-samples', '32', '--test-samples', '32')
    car = @('--data-dir', $CarData, '--max-samples', '24', '--image-width', '32', '--image-height', '32', '--refit-epochs', '1')
    donkeycar = @('--data-dir', $DonkeyData, '--max-samples', '24', '--image-width', '32', '--image-height', '32', '--refit-epochs', '1')
}

$inbox = Join-Path $output 'inbox.jsonl'
$snapshot = Join-Path $output 'status.json'
$message = @{
    event_id = 'course-smoke'
    source = 'training_monitor'
    type = 'anomaly'
    object = @{ experiment_id = 'external-training' }
    summary = 'Course event intake smoke test'
} | ConvertTo-Json -Compress
Set-Content -LiteralPath $inbox -Value $message -Encoding utf8
Set-Content -LiteralPath $snapshot -Value $message -Encoding utf8

$selected = if ($Dataset -eq 'all') { @('mnist', 'car', 'donkeycar') } else { @($Dataset) }
Push-Location -LiteralPath $repo
try {
    foreach ($name in $selected) {
        $dataArgs = $datasets[$name]
        $datasetOutput = Join-Path $output $name
        python -u "demos/automl_${name}_cuda.py" @dataArgs --critic --trials 1 --epochs 1 --budget-minutes 2 `
            --event-inbox $inbox --experiment-status $snapshot --event-polls 1 --event-max-runs 2 --output $datasetOutput
        if ($LASTEXITCODE -ne 0) { throw "Agent CUDA verification failed for $name. Output directory $output" }

        $runs = @(Get-ChildItem -Directory -LiteralPath $datasetOutput)
        if ($runs.Count -ne 1) { throw "Expected one run after event deduplication for $name" }
        $reportPath = Join-Path $runs[0].FullName 'report.json'
        $report = Get-Content -Raw -LiteralPath $reportPath | ConvertFrom-Json
        $history = Get-Content -Raw -LiteralPath $report.critic.history | ConvertFrom-Json
        if ($report.trigger.event_id -ne 'course-smoke' -or $report.outer_test.status -ne 'completed' -or
            $history.decision.status -ne 'passed' -or $report.critic.replay_completed_epochs -ne 1 -or
            !(Test-Path -LiteralPath $report.critic.active.checkpoint -PathType Leaf)) {
            throw "Expected verified candidate, replay, and outer test for $name. Report $reportPath"
        }
        Write-Output $reportPath
    }
} finally {
    Pop-Location
}
