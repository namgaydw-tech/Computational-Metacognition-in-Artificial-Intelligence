param([int]$DownloadProcessId = 0)

$ErrorActionPreference = 'Stop'
if ($DownloadProcessId) {
    $download = Get-Process -Id $DownloadProcessId -ErrorAction SilentlyContinue
    if ($download) { $download.WaitForExit() }
}

$gpuPython = '.venv-gpu/Scripts/python.exe'
$revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
$modelCache = 'data/cache/models/Qwen2.5-1.5B-Instruct'
$modelFile = Join-Path $modelCache 'model.safetensors'
$expectedHash = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
if (!(Test-Path -LiteralPath $modelFile) -or
    (Get-FileHash -LiteralPath $modelFile -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'Pinned exact Qwen weights are absent or failed the integrity check.'
}

& $gpuPython -m scripts.check_phase3_cuda
if ($LASTEXITCODE) { throw 'CUDA or NF4 smoke test failed.' }
foreach ($objective in 'FT01','FT02') {
    $output = "checkpoints/qwen-phase3/$objective"
    if (Test-Path -LiteralPath $output) {
        throw "The output already exists. Inspect the saved checkpoint before repeating $objective."
    }
    $arguments = @(
        '-m', 'scripts.train_qlora', '--model', $modelCache, '--revision', $revision,
        '--train', "data/processed/phase3_qlora/${objective}_train.jsonl",
        '--validation', "data/processed/phase3_qlora/${objective}_development.jsonl",
        '--max-length', '768', '--max-steps', '4', '--output', $output
    )
    & $gpuPython @arguments
    if ($LASTEXITCODE) { throw "$objective QLoRA failed. Inspect the training log." }
}
