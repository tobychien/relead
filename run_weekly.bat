@echo off
rem ReLead 每週代理：由 Windows 工作排程器每週一 08:00 執行
rem 註冊（只要做一次，路徑換成實際位置）：
rem   schtasks /Create /SC WEEKLY /D MON /ST 08:00 /TN "ReLead weekly" /TR "C:\relead\run_weekly.bat"
rem 本週名單放 data\inbox\leads.csv；上週撥打結果放 data\inbox\feedback.csv（沒有就跳過）
cd /d %~dp0
set PY=python
if exist .venv\Scripts\python.exe set PY=.venv\Scripts\python.exe
if not exist runs mkdir runs
if not exist data\inbox mkdir data\inbox
if not exist data\inbox\leads.csv (
  echo [%date% %time%] leads.csv not found, skipped this week >> runs\agent.log
  exit /b 1
)
set FB=
if exist data\inbox\feedback.csv set FB=--feedback data\inbox\feedback.csv
echo [%date% %time%] start >> runs\agent.log
%PY% src\agent.py --run --leads data\inbox\leads.csv %FB% >> runs\agent.log 2>&1
