@echo off
cd /d %~dp0
powershell -ExecutionPolicy Bypass -File "%~dp0start_airplane_rag.ps1"

