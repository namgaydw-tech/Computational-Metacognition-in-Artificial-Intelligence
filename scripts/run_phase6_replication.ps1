param(
    [int[]]$Seeds = @(20261218, 20261219, 20261220)
)
$ErrorActionPreference = 'Stop'
Remove-Item Env:GIT_CONFIG_COUNT -ErrorAction SilentlyContinue
$env:PYTHONPATH = 'src'
$gpu = '.venv-gpu/Scripts/python.exe'
$data = 'data/processed/phase5'
$model = 'data/cache/models/Qwen2.5-1.5B-Instruct'
$revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
New-Item -Path 'results/runs/phase6' -ItemType Directory -Force | Out-Null
$base = (Get-FileHash -LiteralPath "$model/model.safetensors").Hash
if($base -ne 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'){
    throw 'Pinned Qwen checkpoint hash differs.'
}
foreach($seed in $Seeds){
    foreach($name in 'FT01-V2','FT02-V2','FT03'){
        $train = "$data/${name}_train.jsonl"
        $validation = "$data/${name}_development.jsonl"
        $reference = Get-Content -Raw "checkpoints/qwen-phase5/$name/run_summary.json" | ConvertFrom-Json
        if((Get-FileHash -LiteralPath $train).Hash -ne $reference.train_sha256 -or
           (Get-FileHash -LiteralPath $validation).Hash -ne $reference.validation_sha256){
            throw "Unexpected reference corpus for $name."
        }
        $out = "checkpoints/qwen-phase6/$name/$seed"
        if(Test-Path "$out/run_summary.json"){ continue }
        $resume = @()
        if(Test-Path $out){
            $saved = Get-ChildItem -Directory -LiteralPath $out |
                Where-Object {$_.Name -match '^checkpoint-(8|16)$' -and
                    (Test-Path (Join-Path $_.FullName 'trainer_state.json'))} |
                Sort-Object { [int]($_.Name -replace '^checkpoint-','') } -Descending |
                Select-Object -First 1
            if(!$saved){ throw "Inspect incomplete run $out before retrying." }
            $resume = @('--resume-from-checkpoint', $saved.FullName)
        }
        & $gpu -m scripts.train_qlora --model $model --revision $revision --train $train --validation $validation --max-length 768 --max-steps 24 --accumulation 4 --max-eval-examples 24 --validation-steps 8 --seed $seed --seed-initialization --output $out @resume *>&1 |
            Tee-Object -FilePath "results/runs/phase6/$name-$seed.log" -Append
        if($LASTEXITCODE){ throw "$name seed $seed failed." }
    }
}
