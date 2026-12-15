param([int]$TimeLimitSeconds = 0)

$ErrorActionPreference = 'Stop'
$revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
$expectedHash = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
$expectedSize = 3087467144
$cache = 'data/cache/models/Qwen2.5-1.5B-Instruct'
$target = Join-Path $cache 'model.safetensors'
$partial = Join-Path $cache 'pinned-model.safetensors.partial'
$source = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/$revision/model.safetensors"
New-Item -ItemType Directory -Path $cache -Force | Out-Null
if (Test-Path -LiteralPath $target) {
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $expectedHash) {
        throw 'Existing model file has the wrong SHA-256.'
    }
    Get-Item -LiteralPath $target
    return
}

$partialSize = if (Test-Path -LiteralPath $partial) { (Get-Item -LiteralPath $partial).Length } else { 0 }
if ($partialSize -lt $expectedSize) {
    curl.exe --location --fail --silent --show-error --continue-at - --output $partial --max-time $TimeLimitSeconds --connect-timeout 20 --speed-time 30 --speed-limit 1024 $source
    if ($LASTEXITCODE -ne 0) {
        $length = if (Test-Path -LiteralPath $partial) { (Get-Item -LiteralPath $partial).Length } else { 0 }
        throw "Download interrupted. Retained $length bytes for resumption. curl exit: $LASTEXITCODE."
    }
}
if ((Get-Item -LiteralPath $partial).Length -ne $expectedSize -or
    (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'The downloaded file does not match the pinned size and SHA-256.'
}
Move-Item -LiteralPath $partial -Destination $target
Get-Item -LiteralPath $target
