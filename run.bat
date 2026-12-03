@echo off
cd /d "%~dp0"
echo === Satellite change detection website ===
if not exist venv (
  echo Creating virtual environment, first time only...
  python -m venv venv
)
call venv\Scripts\activate
echo Installing packages, first time only. This can take 5 to 10 minutes...
pip install -r requirements.txt
echo Starting the server. Keep this window open. Press Ctrl+C to stop.
start "" cmd /c "timeout /t 12 >nul & start http://127.0.0.1:5000"
python server.py
pause
