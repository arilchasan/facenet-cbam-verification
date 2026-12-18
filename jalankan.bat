@echo off
echo Menjalankan Server Verifikasi Wajah (Model 1 & Model 2)...
echo Buka di browser laptop: http://localhost:8000
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
pause