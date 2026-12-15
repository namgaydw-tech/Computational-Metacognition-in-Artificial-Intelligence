param([switch]$Joint)
$ErrorActionPreference = 'Stop'
Remove-Item Env:GIT_CONFIG_COUNT -ErrorAction SilentlyContinue
$env:PYTHONPATH = 'src'
if($Joint){ python -m scripts.phase5_data --joint }
else { python -m scripts.phase5_data }
if($LASTEXITCODE){throw 'Candidate audit or training-data construction failed.'}
$gpu = '.venv-gpu/Scripts/python.exe'
$data = 'data/processed/phase5'
$model = 'data/cache/models/Qwen2.5-1.5B-Instruct'
$variants = if($Joint){ @('FT03') } else { @('FT01-V2','FT02-V2') }
foreach($name in $variants){
    $out = "checkpoints/qwen-phase5/$name"
    if(Test-Path "$out/run_summary.json"){ continue }
    if(Test-Path $out){throw "Inspect partial artifacts in $out before retrying."}
    $train = Join-Path $data ($name + '_train.jsonl')
    $validation = Join-Path $data ($name + '_development.jsonl')
    & $gpu -m scripts.train_qlora --model $model --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --train $train --validation $validation --max-length 768 --max-steps 24 --accumulation 4 --max-eval-examples 24 --validation-steps 8 --output $out
    if($LASTEXITCODE){throw "$name training failed."}
}
