@echo off
REM Re-evaluate p4-gen4's best checkpoint with the D-35 yardsticks (CPU-sized: 48 dates x 8 scenarios).
cd /d "%~dp0.."
set PYTHONPATH=%CD%\src
set OMP_NUM_THREADS=8
"%USERPROFILE%\.conda\envs\marketcast-data\python.exe" scripts\reeval_yardsticks.py p4-gen4-F4-s0 model/p4_gen4.yaml train.eval_dates=48 train.eval_samples=8 > logs\reeval_p4gen4.log 2>&1
