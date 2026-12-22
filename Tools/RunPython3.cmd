@echo off
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"
set "PYTHON_CMD="

call :try_python "%REPO_ROOT%\.venv\Scripts\python.exe"
if defined PYTHON_CMD goto :run

for %%C in (python3 python) do (
    if not defined PYTHON_CMD (
        for /f "delims=" %%P in ('where %%C ^<nul 2^>nul') do (
            if not defined PYTHON_CMD call :try_python "%%P"
        )
    )
)
if defined PYTHON_CMD goto :run

where py <nul >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" ^<nul 2^>nul') do (
        if not defined PYTHON_CMD call :try_python "%%P"
    )
)
if defined PYTHON_CMD goto :run

where uv <nul >nul 2>&1
if not errorlevel 1 (
    for /f "delims=" %%P in ('uv python find --no-python-downloads ^<nul 2^>nul') do (
        if not defined PYTHON_CMD call :try_python "%%P"
    )
)
if defined PYTHON_CMD goto :run

>&2 echo ERROR: A working Python 3 interpreter is required.
>&2 echo Hint: ensure python3/python is on PATH ^(not the Windows Store stub^), create .venv, or install Python via uv.
exit /b 1

:try_python
if "%~1"=="" exit /b 1
if not exist "%~1" exit /b 1
if /i "%~x1"==".cmd" (
    call "%~1" -c "import sys; raise SystemExit(0 if sys.version_info[0] >= 3 else 1)" <nul >nul 2>&1
) else if /i "%~x1"==".bat" (
    call "%~1" -c "import sys; raise SystemExit(0 if sys.version_info[0] >= 3 else 1)" <nul >nul 2>&1
) else (
    "%~1" -c "import sys; raise SystemExit(0 if sys.version_info[0] >= 3 else 1)" <nul >nul 2>&1
)
if errorlevel 1 exit /b 1
set "PYTHON_CMD=%~1"
exit /b 0

:run
"%PYTHON_CMD%" %*
exit /b %ERRORLEVEL%
