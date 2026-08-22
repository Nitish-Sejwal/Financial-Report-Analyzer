@echo off
REM ============================================
REM Build Windows EXE for Financial Report Analyzer
REM Run this on Windows machine only
REM ============================================

echo ==========================================
echo Financial Report Analyzer - Windows Build
echo ==========================================

REM Install dependencies
echo Installing build dependencies...
pip install pyinstaller==6.7.0 pywin32==306

REM Build the EXE
echo Building EXE...
pyinstaller --onefile --windowed --name FinancialReportAnalyzer --clean --noconfirm --add-data "ui;ui" --add-data "ingestion;ingestion" --add-data "retrieval;retrieval" --add-data "llm;llm" --hidden-import streamlit --hidden-import chromadb --hidden-import sentence_transformers --hidden-import camelot --collect-all streamlit run_app.py

REM Check if build succeeded
if exist "dist\FinancialReportAnalyzer.exe" (
    echo.
    echo ==========================================
    echo ✅ Build successful!
    echo ==========================================
    echo EXE location: dist\FinancialReportAnalyzer.exe
    echo.
    echo 📋 Next steps:
    echo 1. Copy dist\FinancialReportAnalyzer.exe to USB drive
    echo 2. Copy keys.txt to same folder
    echo 3. Run on any Windows machine
    echo.
    echo ⚠️  First run may trigger Windows Defender
    echo    Click "More info -> Run anyway"
) else (
    echo.
    echo ❌ Build failed!
    echo Check the error messages above.
)
pause