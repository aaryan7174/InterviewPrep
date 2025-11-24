@echo off
echo Starting AI Interview Partner...
echo.

REM Check if virtual environment exists
if not exist "venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Check if .env exists
if not exist ".env" (
    echo.
    echo WARNING: .env file not found!
    echo Please create .env file with your GROQ_API_KEY
    echo You can copy .env.example to .env and add your keys
    echo.
    pause
)

REM Install/update dependencies
echo Installing dependencies...
pip install -r requirements.txt --quiet

REM Create necessary directories
if not exist "memory\chroma_store" mkdir memory\chroma_store

REM Run Streamlit
echo.
echo Starting Streamlit application...
echo.
streamlit run app.py

pause


