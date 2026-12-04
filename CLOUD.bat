@echo off
REM Google Cloud (Vertex AI) helper for MarketCast. Runs scripts\cloud_vertex.ps1 for this one call only
REM (Windows blocks .ps1 files by default; this does not change that system setting).
REM   CLOUD setup | upload-data | upload-code | status | fetch
REM   CLOUD submit -Config model/p4_gen.yaml -Name p4-gen -Fold F4 -Hours 6
REM   CLOUD logs -Job <id>      CLOUD cancel -Job <id>
REM Cost guards and details: see the header of scripts\cloud_vertex.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\cloud_vertex.ps1" %*
