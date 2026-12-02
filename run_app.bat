@echo off
chcp 65001 > nul
echo =======================================================================
echo   HỆ CSDL TÌM KIẾM ẢNH CHAI RƯỢU - BÀI TẬP LỚN CSDL ĐA PHƯƠNG TIỆN
echo   Nhóm 26 - TS. Nguyễn Đình Hóa
echo =======================================================================
echo.
echo Đang mở ứng dụng demo Streamlit...
echo Nếu trình duyệt chưa tự bật, bạn hãy mở trình duyệt và gõ: http://localhost:8501
echo.
cd /d "%~dp0code" 2>nul || cd /d "%~dp0"
echo Sau khi doi anh hoac cau hinh, hay chay cap_nhat_du_lieu.bat o thu muc goc truoc.
python -X utf8 -m streamlit run app.py
pause

