@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [PWcam] Python was not found. Install Python 3.10+ and enable "Add to PATH".
    goto :error
)

if not exist ".venv\Scripts\python.exe" (
    echo [PWcam] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 goto :error
)

echo [PWcam] Installing dependencies...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --quiet -r requirements.txt
if errorlevel 1 goto :error

if not exist "models\face_detection_yunet_2023mar.onnx" (
    echo [PWcam] Downloading the YuNet face model...
    ".venv\Scripts\python.exe" tools\download_models.py
)

if not exist ".env" (
    echo [PWcam] Creating .env from .env.example...
    copy /Y ".env.example" ".env" >nul
)

findstr /R /C:"^BOT_TOKEN=." ".env" >nul
if errorlevel 1 goto :need_token
findstr /C:"BOT_TOKEN=123456789:AAExampleTokenFromBotFather" ".env" >nul
if not errorlevel 1 goto :need_token

echo [PWcam] Starting bot... Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m pwcam.bot
if errorlevel 1 (
    echo.
    echo [PWcam] Bot stopped with an error. See the messages above.
    pause
)
exit /b 0

:need_token
echo.
echo [PWcam] BOT_TOKEN is missing or still the placeholder.
echo [PWcam] Get a token from @BotFather in Telegram and put it into .env:
echo         BOT_TOKEN=123456789:AA...
notepad ".env"
echo [PWcam] Save the file, then run run.bat again.
pause
exit /b 0

:error
echo.
echo [PWcam] Setup failed. Make sure Python 3.10+ is installed.
pause
exit /b 1
