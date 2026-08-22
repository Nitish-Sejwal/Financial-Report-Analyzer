#!/usr/bin/env python3
"""
Build script for Financial Report Analyzer.
Runs on Linux to prepare, but requires Windows to build the EXE.
"""

import os
import sys
import shutil
from pathlib import Path
import subprocess
import platform

PROJECT_ROOT = Path(__file__).parent.parent
DIST_DIR = PROJECT_ROOT / "dist"
BUILD_DIR = PROJECT_ROOT / "build"
KEYS_TEMPLATE = PROJECT_ROOT / "packaging" / "keys.txt.example"


def check_platform():
    """Check if we're on Windows (required for EXE build)."""
    if platform.system() != "Windows":
        print("⚠️  WARNING: PyInstaller cannot cross-compile!")
        print("   You must run this script on Windows to build the EXE.")
        print("   On Linux, you can only prepare files.")
        response = input("   Continue preparing files? (y/N): ")
        if response.lower() != 'y':
            sys.exit(0)
        return False
    return True


def install_dependencies():
    """Install required packages for building."""
    print("📦 Installing build dependencies...")
    subprocess.run([
        sys.executable, "-m", "pip", "install",
        "pyinstaller==6.7.0", "pywin32==306"
    ])


def prepare_keys_file():
    """Copy keys.txt.example to keys.txt if it doesn't exist."""
    keys_file = PROJECT_ROOT / "keys.txt"
    if not keys_file.exists():
        if KEYS_TEMPLATE.exists():
            shutil.copy(KEYS_TEMPLATE, keys_file)
            print(f"✅ Created {keys_file} from template")
            print("   Edit this file to add your API keys")
        else:
            print("⚠️  keys.txt.example not found, creating empty keys.txt")
            keys_file.write_text("# Add your API keys here\n")


def build_exe_windows():
    """Build Windows EXE using PyInstaller."""
    print("🏗️  Building Windows EXE...")
    
    # Clean previous builds
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    
    # PyInstaller command
    cmd = [
        "pyinstaller",
        "--onefile",  # Single executable
        "--windowed",  # No console window (optional)
        "--name", "FinancialReportAnalyzer",
        "--clean",
        "--noconfirm",
        "--add-data", f"ui{os.pathsep}ui",  # Include UI files
        "--add-data", f"ingestion{os.pathsep}ingestion",
        "--add-data", f"retrieval{os.pathsep}retrieval",
        "--add-data", f"llm{os.pathsep}llm",
        "--hidden-import", "streamlit",
        "--hidden-import", "chromadb",
        "--hidden-import", "sentence_transformers",
        "--hidden-import", "camelot",
        "--collect-all", "streamlit",  # Bundle streamlit
        "run_app.py",  # Entry point
    ]
    
    # Run PyInstaller
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print("❌ Build failed!")
        sys.exit(1)
    
    # Create distribution folder
    dist_exe = DIST_DIR / "FinancialReportAnalyzer.exe"
    if dist_exe.exists():
        print(f"✅ EXE built: {dist_exe}")
        
        # Copy keys.txt template
        shutil.copy(KEYS_TEMPLATE, DIST_DIR / "keys.txt.example")
        
        # Create README for distribution
        readme_text = """
=========================================
Financial Report Analyzer - Windows App
=========================================

📋 Instructions:
1. Copy this folder to your USB drive
2. Run FinancialReportAnalyzer.exe
3. Edit keys.txt with your API keys
4. The app will open in your browser

🔑 Required API Keys:
- GROQ_API_KEY: Get from https://console.groq.com
- GEMINI_API_KEY: Get from https://ai.google.dev

📁 Data Storage:
- Data is stored in ./data/ folder
- Delete this folder to reset the app

⚠️  First Run:
- Models will download (may take a few minutes)
- Windows Defender may show a warning (click "More info -> Run anyway")
"""
        (DIST_DIR / "README.txt").write_text(readme_text)
        
        print("\n✅ Build complete!")
        print(f"   EXE location: {dist_exe}")
        print("   Ready for USB deployment!")
    else:
        print("❌ EXE not found - build may have failed")


def prepare_linux():
    """Prepare files for Windows build (run on Linux)."""
    print("🐧 Preparing files for Windows build...")
    
    # Create keys.txt if needed
    prepare_keys_file()
    
    # Package everything into a zip for transfer
    import zipfile
    zip_path = PROJECT_ROOT / "financial_analyzer_source.zip"
    
    # Files to include
    include_extensions = ['.py', '.txt', '.md', '.json', '.bat', '.ps1']
    exclude_dirs = ['__pycache__', '.git', 'venv', 'env', 'dist', 'build', '.pytest_cache']
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(PROJECT_ROOT):
            # Skip excluded directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            
            for file in files:
                if any(file.endswith(ext) for ext in include_extensions):
                    file_path = Path(root) / file
                    arcname = file_path.relative_to(PROJECT_ROOT)
                    zipf.write(file_path, arcname)
    
    print(f"✅ Source packaged: {zip_path}")
    print("\n📦 Next steps on Windows:")
    print("1. Copy financial_analyzer_source.zip to Windows machine")
    print("2. Extract the files")
    print("3. Install Python 3.9+ on Windows")
    print("4. Run: pip install -r requirements.txt")
    print("5. Run: python packaging/build_exe.py")


def main():
    """Main build function."""
    print("=" * 50)
    print("Financial Report Analyzer - Build Script")
    print("=" * 50)
    
    # Parse arguments
    if "--prepare" in sys.argv:
        prepare_linux()
        return
    
    # Prepare keys file
    prepare_keys_file()
    
    # Check platform
    is_windows = check_platform()
    
    if is_windows:
        install_dependencies()
        build_exe_windows()
    else:
        print("\n🐧 Running on Linux - Preparing for Windows build...")
        prepare_linux()


if __name__ == "__main__":
    main()