@echo off
rem Double-click to start the Gela website on this computer. Close this window (or press Ctrl+C) to stop it.
cd /d "%~dp0"
title Gela - plant leaf checker
echo Starting Gela, your browser will open in a few seconds...
".venv\Scripts\python.exe" website\server.py --open
pause
