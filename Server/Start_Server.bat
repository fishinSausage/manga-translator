@echo off
setlocal
cd /d "%~dp0"
title Manga Catalog API
set "PYTHONIOENCODING=utf-8"
".venv\Scripts\python.exe" scripts\serve_api.py
if errorlevel 1 pause
