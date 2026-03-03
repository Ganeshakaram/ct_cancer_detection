@echo off
cd /d "%~dp0"
echo ============================================
echo  Colorectal Cancer Detection - Do All
echo ============================================
python --version 2>nul || (
    echo.
    echo Python not found. Install from https://www.python.org/
    echo Check "Add Python to PATH" then run this again.
    pause
    exit /b 1
)
echo.
echo Installing/updating dependencies...
pip install -q -r requirements.txt
echo.
python do_all.py
pause
