param(
    [string]$MnistData,
    [string]$GpuReport,
    [string]$OperatorBenchmark,
    [string]$PsResults,
    [string]$TransferReport
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $repo '.pytest_cache'
New-Item -ItemType Directory -Path $cache -Force | Out-Null
$output = Join-Path $cache "agent-experts-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $output | Out-Null

if (!$GpuReport) {
    $GpuReport = (Get-ChildItem -File -LiteralPath (Join-Path $repo 'tmp/profile-smoke-cuda-live') `
        -Filter '*.samples.jsonl' | Select-Object -First 1).FullName
}
if (!$OperatorBenchmark) { $OperatorBenchmark = Join-Path $repo 'tests/artifacts/m1_09_benchmark.csv' }
if (!$PsResults) { $PsResults = Join-Path $repo 'doc/M2_MNIST_PS结果/results.csv' }
if (!$TransferReport) {
    $TransferReport = Join-Path $output 'transfer-fixture.json'
    @{
        protocol = @{ dataset = 'smoke_fixture'; model = 'classifier'; split = 'fixed'; epochs = 1
                      validation_metric = 'accuracy'; direction = 'maximize' }
        runs = @(@{ initialization = 'scratch'; seed = 42; validation_value = 0.5 },
                 @{ initialization = 'pretrained'; seed = 42; validation_value = 0.6 })
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $TransferReport -Encoding utf8
}

$prior = Join-Path $output 'prior'
$run = Join-Path $output 'with-experts'
$demo = Join-Path $repo 'demos/automl_mnist_agent.py'
$demoArgs = @('--trials', '2', '--epochs', '1', '--seed', '42', '--train-samples', '64',
              '--val-samples', '32', '--test-samples', '32')
if ($MnistData) { $demoArgs += @('--data', $MnistData) }

python $demo @demoArgs --output $prior
if ($LASTEXITCODE -ne 0) { throw "Failed to generate the reference Benchmark report. Output $output" }
python $demo @demoArgs --output $run `
    --expert-report "gpu_monitor=$GpuReport" `
    --expert-report "operator_optimization=$OperatorBenchmark" `
    --expert-report "ps_training=$PsResults" `
    --expert-report "transfer_learning=$TransferReport" `
    --expert-report "benchmark=$(Join-Path $prior 'evaluation.json')"
if ($LASTEXITCODE -ne 0) { throw "Agent run with experts failed. Output $output" }

$reportPath = Join-Path $run 'report.json'
$report = Get-Content -Raw -LiteralPath $reportPath | ConvertFrom-Json
$ready = @($report.experts.consultations | Where-Object status -eq 'ready')
$chosen = @($report.experts.applications | Where-Object expert -eq 'benchmark')
if ($ready.Count -ne 5 -or $chosen.Count -ne 1 -or $chosen[0].trial_id -ne 0) {
    throw "Expected feedback from all five experts and a Benchmark-guided first trial. Report $reportPath"
}
$actual = $report.trials[0].config
$candidate = $chosen[0].candidate
if ($actual.lr -ne $candidate.lr -or $actual.batch_size -ne $candidate.batch_size -or
    $actual.optimizer -ne $candidate.optimizer) {
    throw "First trial did not execute the reported expert-guided candidate. Report $reportPath"
}
Write-Output $reportPath
