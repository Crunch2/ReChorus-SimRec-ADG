$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path (Split-Path -Parent (Split-Path -Parent $projectRoot)) '.venvs\simrec310\Scripts\python.exe'
& $python -X utf8 (Join-Path $projectRoot 'ReChorus_控制.py') resume
exit $LASTEXITCODE
