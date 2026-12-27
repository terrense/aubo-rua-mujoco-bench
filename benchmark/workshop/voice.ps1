# Render spoken simulation events offline. No speaker playback.
param([Parameter(Mandatory=$true)][string]$Folder)
$ErrorActionPreference='Stop'
$directory = [IO.Path]::GetFullPath($Folder)
[IO.Directory]::CreateDirectory($directory) | Out-Null
$voice = New-Object -ComObject SAPI.SpVoice
$chinese = $voice.GetVoices() | Where-Object { $_.GetDescription() -match "Huihui" } | Select-Object -First 1
if (-not $chinese) {throw "Chinese SAPI voice not installed"}
$voice.Voice=$chinese
$voice.Rate=2
$phrases = @{
    jam='注意，输送带卡滞。请停机检查。'
    parking='车辆越界，请重新泊车。'
    signal='到位信号丢失，请复核。'
    return_miss='返程未启动，请检查按钮。'
}
foreach ($label in $phrases.Keys) {
    $target=[IO.Path]::Combine($directory, $label+'.wav')
    $stream = New-Object -ComObject SAPI.SpFileStream
    $stream.Format.Type=22
    $stream.Open($target,3,$false)
    try {
        $voice.AudioOutputStream=$stream
        $null=$voice.Speak($phrases[$label],0)
    } finally { $stream.Close() }
}
