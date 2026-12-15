# Assembles the MarketCast video in PowerPoint: one slide per scene with its clip (out/clips/<id>.webm), subtitle
# overlay (out/scenes/<id>_sub.png) and narration (out/audio/<id>.wav); saves MarketCast_video.pptx and exports
# MarketCast_video.mp4 (1080p, 25 fps) into reports/project_report.
param([switch]$NoSubtitles, [int]$Limit = 0, [string]$Name = "MarketCast_video")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$dest = Resolve-Path (Join-Path $here "..\..\reports\project_report")
$ids = @((Get-Content (Join-Path $here "script.json") -Raw -Encoding UTF8 | ConvertFrom-Json) | ForEach-Object { $_.id })
if ($Limit -gt 0) { $ids = $ids[0..($Limit - 1)] }
Add-Type -AssemblyName System.Speech
$pp = New-Object -ComObject PowerPoint.Application
try {
    $pres = $pp.Presentations.Add(0)
    $pres.PageSetup.SlideWidth = 960; $pres.PageSetup.SlideHeight = 540
    $i = 0
    foreach ($id in $ids) {
        $i++
        $clip = Join-Path $here "out\clips\$id.webm"
        $wav = Join-Path $here "out\audio\$id.wav"
        $sub = Join-Path $here "out\scenes\${id}_sub.png"
        if (-not (Test-Path $clip)) { throw "missing clip $clip" }
        $s = $pres.Slides.Add($i, 12)
        $v = $s.Shapes.AddMediaObject2($clip, 0, -1, 0, 0, 960, 540)
        $a = $s.Shapes.AddMediaObject2($wav, 0, -1, 1000, 520, 16, 16)  # narration; icon sits off the slide
        $ev = $s.TimeLine.MainSequence.AddEffect($v, 83, 0, 2)          # both start with the slide, together
        $ea = $s.TimeLine.MainSequence.AddEffect($a, 83, 0, 2)
        $ea.Timing.Duration = 0.01   # otherwise the export plays the clip, then the narration, doubling the slide
        if (-not $NoSubtitles -and (Test-Path $sub)) { $null = $s.Shapes.AddPicture($sub, 0, -1, 0, 0, 960, 540) }
        # slide length = narration + 0.6 s (the clip is rendered to the same length)
        $r = New-Object System.IO.BinaryReader([System.IO.File]::OpenRead($wav))
        $r.BaseStream.Seek(28, 0) | Out-Null; $bps = $r.ReadInt32(); $r.BaseStream.Seek(12, 0) | Out-Null; $len = 0
        while ($r.BaseStream.Position -lt $r.BaseStream.Length - 8) {      # walk the chunks to the 'data' one
            $tag = [System.Text.Encoding]::ASCII.GetString($r.ReadBytes(4)); $size = $r.ReadInt32()
            if ($tag -eq "data") { $len = $size; break }
            $r.BaseStream.Seek($size + ($size % 2), 1) | Out-Null
        }
        $r.Close()
        $secs = [math]::Round($len / $bps + 0.6, 2)
        $t = $s.SlideShowTransition
        $t.AdvanceOnClick = 0; $t.AdvanceOnTime = -1; $t.AdvanceTime = $secs
        if ($i -gt 1) { $t.EntryEffect = 3849; $t.Duration = 0.4 }
        "{0} {1}s" -f $id, $secs
    }
    $pptx = Join-Path $dest "$Name.pptx"; $mp4 = Join-Path $dest "$Name.mp4"
    $pres.SaveAs($pptx)
    $pres.CreateVideo($mp4, $true, 5, 1080, 25, 90)
    while ($pres.CreateVideoStatus -eq 1 -or $pres.CreateVideoStatus -eq 2) { Start-Sleep -Seconds 2 }
    "video status: " + $pres.CreateVideoStatus + " (3 = done)"
    $pres.Close()
} finally { $pp.Quit() }
Get-Item $mp4 | Select-Object Name, Length
