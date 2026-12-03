@echo off
rem Start SeeLab with the virtual environment inside the project (full development environment: all feature packs included).
rem To try it on an image: change the last line to  ".venv\Scripts\python.exe" main.py --demo-image IMAGE_PATH
cd /d "%~dp0"
".venv\Scripts\python.exe" main.py
if errorlevel 1 pause
