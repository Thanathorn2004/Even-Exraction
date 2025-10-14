@echo off
title MAVEN Event Extraction Web
echo ===========================================
echo 🚀 Starting MAVEN Web Application
echo ===========================================
cd /d "%~dp0"
call .venv310\Scripts\activate
echo ✅ Environment activated.
echo.
echo 🌐 Launching Streamlit web app...
streamlit run src/app_event_extraction.py
pause
