@echo off
REM Double-click to start the Sign Language Recognition GUI (Windows).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating a virtual environment...
  python -m venv .venv || (echo [X] Python not found. Install it from python.org and tick "Add python.exe to PATH". & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
python -c "import cv2, mediapipe, numpy, sklearn, PySide6" 2>nul
if errorlevel 1 (
  echo Installing packages - first run takes 2-5 minutes, please wait...
  python -m pip install --upgrade pip
  pip install -r requirements.txt || (echo. & echo [X] Installing packages failed - send a photo of the error above to Claude. & pause & exit /b 1)
)
python gui_app.py %*
if errorlevel 1 pause
