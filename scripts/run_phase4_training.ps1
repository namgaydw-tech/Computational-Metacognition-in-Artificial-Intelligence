param([int]$DownloadProcessId = 0)

$ErrorActionPreference = 'Stop'
Remove-Item Env:GIT_CONFIG_COUNT -ErrorAction SilentlyContinue
if ($DownloadProcessId) {
    $download = Get-Process -Id $DownloadProcessId -ErrorAction SilentlyContinue
    if ($download) { $download.WaitForExit() }
}
$gpuPython = '.venv-gpu/Scripts/python.exe'
$model = 'data/cache/models/Qwen2.5-1.5B-Instruct'
$weights = Join-Path $model 'model.safetensors'
$revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
$sha256 = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
if (!(Test-Path -LiteralPath $weights) -or (Get-FileHash -LiteralPath $weights).Hash -ne $sha256) {
    throw 'Exact pinned weights failed the integrity gate.'
}
$metadata = @{
    'config.json' = 'f81ead14ab072d65a07817f83a3ee0e5a1890d10'
    'generation_config.json' = 'dfc11073787daf1b0f9c0f1499487ab5f4c93738'
    'merges.txt' = '20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0'
    'tokenizer.json' = '443909a61d429dff23010e5bddd28ff530edda00'
    'tokenizer_config.json' = '07bfe0640cb5a0037f9322287fbfc682806cf672'
    'vocab.json' = '4783fe10ac3adce15ac8f358ef5462739852c569'
}
foreach ($file in $metadata.Keys) {
    if ((git hash-object --no-filters (Join-Path $model $file)) -ne $metadata[$file]) {
        throw "The pinned metadata file $file failed verification."
    }
}
$env:PYTHONPATH = 'src'
& $gpuPython -m scripts.check_phase3_cuda
if ($LASTEXITCODE) { throw 'CUDA/NF4 smoke test failed.' }
python -m scripts.prepare_phase4_qlora
if ($LASTEXITCODE) { throw 'Data preparation failed.' }
foreach ($objective in 'FT01','FT02') {
    $output = "checkpoints/qwen-phase4/$objective"
    if (Test-Path -LiteralPath "$output/run_summary.json") { continue }
    if (Test-Path -LiteralPath $output) { throw "Inspect partial training output at $output." }
    $arguments = @(
        '-m', 'scripts.train_qlora', '--model', $model, '--revision', $revision,
        '--train', "data/processed/phase4_qlora/$($objective)_train.jsonl",
        '--validation', "data/processed/phase4_qlora/$($objective)_development.jsonl",
        '--max-length', '640', '--max-steps', '4', '--accumulation', '4',
        '--max-eval-examples', '12', '--output', $output
    )
    & $gpuPython @arguments
    if ($LASTEXITCODE) { throw "$objective training failed." }
}
& $gpuPython -m scripts.evaluate_phase4_adapters --model $model
if ($LASTEXITCODE) { throw 'E09 development evaluation failed.' }
