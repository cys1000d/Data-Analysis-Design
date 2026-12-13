@echo off
cd /d "%~dp0"
rem Launcher for the movie recommender. All messages are printed by scripts\launch.py in Chinese.
title Movie Data Analysis and Recommender System

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Please install Python 3.12 and tick 'Add Python to PATH'.
    pause
    exit /b 1
)

python scripts\launch.py
if errorlevel 1 pause
