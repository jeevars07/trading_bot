@echo off
rem Starts the paper-trading automation bot. Close the window or create a file named STOP to stop it.
cd /d "%~dp0"
call venv\Scripts\activate.bat
python bot.py
pause
