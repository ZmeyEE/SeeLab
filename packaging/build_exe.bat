@echo off
rem Build the folder-style exe (core only; other feature packs are downloaded from the Extension Center).
rem Uses the project virtual environment; build scratch goes to the system temp folder, output is in dist\SeeLab\
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --distpath dist --workpath "%TEMP%\seelab_pyi_build" packaging\SeeLab.spec
if errorlevel 1 (echo Build failed & pause) else (echo Done: dist\SeeLab\SeeLab.exe)
