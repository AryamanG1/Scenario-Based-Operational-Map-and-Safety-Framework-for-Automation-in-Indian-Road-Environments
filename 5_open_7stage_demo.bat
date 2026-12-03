@echo off
cd /d "%~dp0"
echo Starting 7-Stage ODD Safety Pipeline Demo Server...
start "" "http://127.0.0.1:8765/demo.html"
".venv\Scripts\python.exe" demo_server.py
pause
