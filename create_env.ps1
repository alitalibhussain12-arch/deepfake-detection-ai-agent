#!/usr/bin/env pwsh
# Setup PowerShell script: create venv and install requirements
param(
    [string]$venvPath = ".venv"
)

Write-Host "Creating virtual environment at $venvPath..."
python -m venv $venvPath

Write-Host "Activating venv and installing requirements..."
& "$venvPath/Scripts/Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')

Write-Host "Done. Activate the environment with:`n.\$venvPath\Scripts\Activate.ps1"