@echo off
title 🚀 MAVEN Event Extraction - Auto Runner
chcp 65001 >nul

echo ==============================================
echo 🚀 MAVEN Event Extraction - Auto Runner
echo ==============================================
echo.

:: Step 1: Activate environment
echo 🔹 Activating Python environment...
call .\.venv310\Scripts\activate
if errorlevel 1 (
    echo ❌ Failed to activate environment.
    pause
    exit /b
)
echo ✅ Environment activated.
echo.

:: Step 2: Run mini training
echo 🔹 Starting mini training (approx. 3–5 minutes)...
python src/train_generator_mini.py --config config/config_maven_seq2seq.json > run_log.txt 2>&1
if errorlevel 1 (
    echo ❌ Training failed. Check run_log.txt for details.
    pause
    exit /b
)
echo ✅ Mini training finished successfully.
echo.

:: Step 3: Run inference
set /p sentence=🧩 Enter your sentence to test: 
if "%sentence%"=="" set sentence=A massive fire broke out in the city center last night.

echo 🔹 Running inference...
python src/inference_generator.py --config config/config_maven_seq2seq.json --sentence "%sentence%"
if errorlevel 1 (
    echo ❌ Inference failed.
    pause
    exit /b
)
echo.
echo ✅ Inference complete!
echo ----------------------------------------------
echo 🧠 Check prediction above for result.
echo ----------------------------------------------
pause
