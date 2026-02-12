@echo off
TITLE Deepfake Detector
echo ========================================
echo Starting AI Deepfake Video Detector...
echo ========================================
echo.
cd /d "D:\new project - Copy"
echo Activating virtual environment...
call .\deepfake_env\Scripts\activate.bat
echo Starting Streamlit app...
echo.
echo The app will be available at: http://localhost:8501
echo.
echo To stop the app, close this window or press Ctrl+C
echo.
.\deepfake_env\Scripts\python.exe -m streamlit run ui/app.py
pause