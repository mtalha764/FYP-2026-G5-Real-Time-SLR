@echo off
rem Builds the Windows program and installer.
rem Result: dist\SignLanguage\SignLanguage.exe  and  dist\SignLanguage_Setup.exe
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating the Python environment...
  python -m venv .venv || goto :error
)
call ".venv\Scripts\activate.bat"
echo.
echo [1/4] Installing packages...
pip install --only-binary=:all: --timeout 120 --retries 10 -r requirements.txt pyinstaller || goto :error
echo.
echo [2/4] Getting the hand model so the app works offline...
python -c "import sign_engine as se; print(se.ensure_hand_model())" || goto :error
echo.
echo [3/4] Building SignLanguage.exe (this takes a few minutes)...
pyinstaller packaging\SignLanguage.spec --noconfirm --clean || goto :error
echo.
echo [4/4] Building the installer...
set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if exist "%ISCC%" (
  "%ISCC%" packaging\installer.iss || goto :error
  echo.
  echo Done! Installer: dist\SignLanguage_Setup.exe
) else (
  echo Inno Setup 6 is not installed, so only the program folder was built.
  echo Program: dist\SignLanguage\SignLanguage.exe
  echo To get a one-file installer, install Inno Setup 6 from https://jrsoftware.org/isdl.php and run this again.
)
pause
exit /b 0
:error
echo.
echo Something went wrong. Scroll up to see the error, or send a photo of it.
pause
exit /b 1
