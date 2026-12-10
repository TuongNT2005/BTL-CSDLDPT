@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -X utf8 code\remove_background.py %*
if errorlevel 1 (
    echo.
    echo Co loi khi tach nen. Xem thong bao o tren.
)
echo.
pause
