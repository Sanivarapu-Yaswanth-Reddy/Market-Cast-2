@echo off
cd /d "%~dp0.."
set PYTHONPATH=%CD%\src
set OMP_NUM_THREADS=8
"%USERPROFILE%\.conda\envs\marketcast-data\python.exe" -m marketcast eval score --run p4-gen3-F4-s0 --split val --paths 16 --every 5

