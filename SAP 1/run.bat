@echo off
REM Adoption Simulation Backend - Startup Script for Windows

echo.
echo ╔════════════════════════════════════════════════════════════════════════════════╗
echo ║ Persona-Based Adoption Simulation Backend                                      ║
echo ║ Enterprise-Grade Two-Phase Probabilistic Adoption Simulation                   ║
echo ╚════════════════════════════════════════════════════════════════════════════════╝
echo.

REM Check if venv exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    call venv\Scripts\activate.bat
    echo Installing dependencies...
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate.bat
)

echo.
echo Available commands:
echo   1. python main.py              - Start FastAPI server
echo   2. python test_integration.py  - Run integration tests
echo   3. python example_client.py    - Run example API client
echo.
echo Starting FastAPI server...
echo Server will be available at: http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo.

python main.py
