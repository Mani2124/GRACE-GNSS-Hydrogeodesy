Set-Location $PSScriptRoot
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
if (!(Test-Path '.venv\Scripts\python.exe')) { throw 'Copy or retain your existing .venv in this project folder.' }
& '.\.venv\Scripts\python.exe' -E launch.py
