# Records each line of dev/video/script.json with the built-in Windows voice into dev/video/out/audio/<id>.wav
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$out = Join-Path $here "out\audio"
New-Item -ItemType Directory -Force $out | Out-Null
Add-Type -AssemblyName System.Speech
$lines = Get-Content (Join-Path $here "script.json") -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($l in $lines) {
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $s.SelectVoice("Microsoft Zira Desktop")
    $s.Rate = 1
    $s.SetOutputToWaveFile((Join-Path $out ($l.id + ".wav")))
    $s.Speak($l.say)
    $s.Dispose()
}
Get-ChildItem $out -Filter *.wav | ForEach-Object { $_.Name }
