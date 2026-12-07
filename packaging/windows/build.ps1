# SPDX-License-Identifier: AGPL-3.0-or-later
# Build a standalone single-file StasisKit.exe on Windows.
# Usage:
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1

$ErrorActionPreference = "Stop"
$Repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Push-Location $Repo
try {
    $Python = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
    $PyArgs = if ($Python -eq "py") { @("-3") } else { @() }

    Write-Host "==> Checking Python & build dependencies..." -ForegroundColor Cyan
    & $Python @PyArgs --version
    & $Python @PyArgs -m pip install --upgrade pip
    & $Python @PyArgs -m pip install numpy pillow pyinstaller

    Write-Host "==> Preparing bundled Hack font and Windows icon..." -ForegroundColor Cyan
    & $Python @PyArgs packaging\windows\fetch_font.py
    & $Python @PyArgs packaging\windows\make_icon.py

    Write-Host "==> Building single-file StasisKit.exe..." -ForegroundColor Cyan
    & $Python @PyArgs -m PyInstaller --clean --noconfirm packaging\windows\stasiskit.spec

    Write-Host "==> Running smoke tests on dist\StasisKit.exe..." -ForegroundColor Cyan
    & $Python @PyArgs packaging\windows\smoke_test.py dist\StasisKit.exe

    $Hash = (Get-FileHash dist\StasisKit.exe -Algorithm SHA256).Hash.ToLower()
    "$Hash  StasisKit.exe" | Set-Content -Encoding ascii dist\SHA256SUMS.txt
    Write-Host ""
    Write-Host "Built: $Repo\dist\StasisKit.exe" -ForegroundColor Green
    Write-Host "SHA256: $Hash"
} finally {
    Pop-Location
}
