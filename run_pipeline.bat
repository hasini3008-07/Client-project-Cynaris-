@echo off
cd /d "%~dp0"
python run_full_pipeline.py > pipeline_output.txt 2>&1
echo Exit code: %errorlevel%
type pipeline_output.txt
pause
