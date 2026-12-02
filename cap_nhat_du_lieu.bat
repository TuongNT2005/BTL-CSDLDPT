@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
echo Cap nhat toan bo dac trung va cum TP...
python -u -B -X utf8 "%~dp0code\build_database.py"
set "update_exit=%errorlevel%"
if "%update_exit%"=="0" (
    echo Cap nhat thanh cong. Ban co the mo lai demo.
) else (
    echo Cap nhat that bai. Hay xem thong bao loi o tren.
)
if /I not "%~1"=="--no-pause" pause
popd
exit /b %update_exit%
