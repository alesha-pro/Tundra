# SPDX-License-Identifier: MIT
# Tundra setup wizard for Windows: looks at this computer, offers the models that fit, downloads the
# weights (with the image file), writes the profile and starts the server.
#
#   .\start.ps1            ask a few questions (Enter takes the recommended answer)
#   .\start.ps1 --plan     only show the computer and the offers
#   .\start.ps1 --yes      take the recommended offer without questions
#
# Every option of configs\wizard.py works here too. Needs Python 3.10 or newer, nothing else.
# The .venv folder from the install steps is used when it is there.
# If Windows refuses to run the script, start it this way:
#   powershell -ExecutionPolicy Bypass -File .\start.ps1
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = "1"
$check = "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
$found = $null
$candidates = ".\.venv\Scripts\python.exe", ".\terminal\.venv\Scripts\python.exe", "python", "py -3", "python3"
foreach ($candidate in $candidates) {
    $words = $candidate.Split(" ")
    $program = $words[0]
    $before = @($words | Select-Object -Skip 1)
    if ($program.StartsWith(".\")) {
        if (-not (Test-Path -LiteralPath $program)) { continue }
    } elseif (-not (Get-Command $program -ErrorAction SilentlyContinue)) { continue }
    try {
        & $program @before -c $check 2>$null
        if ($LASTEXITCODE -eq 0) { $found = $words; break }
    } catch { }
}
if (-not $found) {
    Write-Host "Python 3.10 or newer was not found."
    Write-Host "Install it with:  winget install -e --id Python.Python.3.12"
    Write-Host "Then open a new PowerShell window and run .\start.ps1 again."
    exit 1
}
$program = $found[0]
$before = @($found | Select-Object -Skip 1)
& $program @before "configs\wizard.py" @args
exit $LASTEXITCODE
