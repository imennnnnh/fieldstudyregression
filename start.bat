@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 桌球發球機落點預測系統
if not exist ".venv\Scripts\python.exe" (
  echo 找不到 .venv，請先依照 README 建立虛擬環境。
  pause
  exit /b 1
)
echo 系統啟動中……
echo 電腦：http://127.0.0.1:8000
echo 手機：https://lg.taila2d422.ts.net/ （手機要先打開 Tailscale）
echo 這個視窗不要關；要停止系統時，在這裡按 Ctrl+C。
echo.
".venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --workers 1
echo.
echo 系統已停止。
echo 如果上面出現 10048 或 address already in use，代表系統已經在執行中，不用再啟動一次。
pause
