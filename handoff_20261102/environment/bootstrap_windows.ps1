# Handoff bootstrap: Windows PowerShell
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

if (-not (Test-Path ".venv")) {
    py -3.12 -m venv .venv
}
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m unittest research.dna_steering.test_replication research.dna_steering.test_coordination -v
python tools\verify_handoff.py
