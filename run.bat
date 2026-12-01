@echo off
REM FairLens launcher for Windows: starts the Streamlit dashboard.
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
  echo Virtual environment not found.
  echo Create it first:  python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
  pause
  exit /b 1
)
".venv\Scripts\streamlit.exe" run app.py
pause
