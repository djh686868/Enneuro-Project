$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$cacheDir = Join-Path $repo '.pytest_cache'
$testTemp = Join-Path $cacheDir "agent-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $cacheDir -Force | Out-Null

Push-Location -LiteralPath $repo
try {
    python -m pytest --basetemp $testTemp -q `
        tests/test_agent_pruning.py tests/test_agent_pruner_comparison.py `
        tests/test_agent_automl.py tests/test_agent_search_strategies.py tests/test_agent_gp_kernels.py `
        tests/test_agent_event_sources.py tests/test_agent_critic.py `
        tests/test_agent_executor_evidence.py tests/test_agent_verified_workflow.py `
        tests/test_agent_system_experts.py tests/test_agent_training_experts.py `
        tests/test_agent_benchmark_expert.py tests/test_agent_expert_workflow.py
    $testExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}

exit $testExitCode
