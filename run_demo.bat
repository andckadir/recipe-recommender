@echo off
rem Starts the API (port 8000) in a separate window and the Streamlit UI (port 8501).
rem On first run it creates .venv and installs requirements.txt into it; later runs just activate it.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" goto activate

echo ^>^>^> .venv not found, creating it
python -m venv .venv
if errorlevel 1 (
    py -3 -m venv .venv
    if errorlevel 1 (
        echo Python not found. Install Python 3 and tick "Add python.exe to PATH".
        pause
        exit /b 1
    )
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installing requirements failed.
    pause
    exit /b 1
)
goto run

:activate
call ".venv\Scripts\activate.bat"

:run
rem skip Streamlit's first-run e-mail prompt (it blocks start-up otherwise)
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    > "%USERPROFILE%\.streamlit\credentials.toml" (
        echo [general]
        echo email = ""
    )
)

start "RecipeAPI" python -m uvicorn app.api:app --port 8000
timeout /t 15 /nobreak >nul
echo ^>^>^> Open http://localhost:8501
python -m streamlit run app/streamlit_app.py --server.port 8501

rem Streamlit stopped (Ctrl+C): close the API window too
taskkill /fi "WINDOWTITLE eq RecipeAPI*" /t /f >nul 2>&1
endlocal
