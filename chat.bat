@echo off
rem Korean chat with Solar-Open-100B on the sx engine
chcp 65001 >nul
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\chat.py" %*
