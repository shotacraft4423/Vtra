@echo off
chcp 65001 > nul 2>&1
cd /d "%~dp0"
python install_packages.py
pause
