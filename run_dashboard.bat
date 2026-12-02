@echo off
rem Double-click this file to start the dashboard (after the one-time setup in README.md).
cd /d "%~dp0"
call venv\Scripts\activate.bat
streamlit run app.py
pause
