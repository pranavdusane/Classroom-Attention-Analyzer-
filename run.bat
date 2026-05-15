@echo off
title Classroom Attention Analyzer - Web App
echo ============================================
echo   Classroom Attention Analyzer (Full-Stack)
echo ============================================
echo.

:: Activate the virtual environment
call "%~dp0venv\Scripts\activate.bat"

:: Install/Upgrade requirements
echo Installing requirements...
pip install -r "%~dp0backend\requirements.txt"

:: Run FastAPI backend
echo.
echo Starting FastAPI server...
echo The app will be available at: http://localhost:8000
echo Press Ctrl+C to stop.
echo.

cd "%~dp0backend"
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
pause
