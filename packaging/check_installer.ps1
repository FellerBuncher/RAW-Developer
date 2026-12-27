# Installs dist\RAWDeveloper-Setup.exe, develops test photos with it, updates it while it runs, and uninstalls it.
# Made for GitHub Actions. On your own PC it would replace and then remove an installed RAW Developer.
$ErrorActionPreference = "Stop"
if (-not $env:CI) { throw "This is meant for the build server" }
Set-Location (Split-Path $PSScriptRoot)
$setup = "dist\RAWDeveloper-Setup.exe"
$app = "$pwd\installed\RAWDeveloper.exe"
$env:RAW_DEVELOPER_HOME = "$pwd\smoke-home"

function Invoke-Program($file, $arguments, $what) {
    $process = Start-Process -PassThru -FilePath $file -ArgumentList $arguments
    $null = $process.Handle                    # without this PowerShell forgets the exit code
    if (-not $process.WaitForExit(300000)) { throw "$what hangs" }
    if ($process.ExitCode -ne 0) { throw "$what failed with exit code $($process.ExitCode)" }
}

Write-Host "Install"
Invoke-Program $setup "/VERYSILENT /SUPPRESSMSGBOXES /CURRENTUSER /DIR=`"$pwd\installed`"" "The installer"
if (-not (Test-Path installed\unins000.exe)) { throw "No uninstaller" }
Invoke-Program $app "check" "RAWDeveloper.exe check"

Write-Host "Develop RAW files"
python -c "from pathlib import Path; from tests.conftest import picture, write_dng; f = Path('smoke'); f.mkdir(); [write_dng(f / f'IMG_{i}.dng', picture((640, 428), 0.6, i)) for i in range(3)]"
Invoke-Program $app "export smoke -o smoke-out" "Export"
$made = @(Get-ChildItem smoke-out -Filter *.jpg).Count
if ($made -ne 3) { throw "Expected 3 photos, got $made" }

Write-Host "Update while the app is open; it closes while the installer is already waiting"
$window = Start-Process -PassThru -FilePath $app -ArgumentList "smoke"
Start-Sleep 15
$window.Refresh()
if ($window.HasExited -or -not $window.MainWindowHandle) { throw "The window did not open" }
$marker = "installed\_internal\raw_developer\models\README.md"
Remove-Item $marker
$update = Start-Process -PassThru -FilePath $setup -ArgumentList "/SILENT /SUPPRESSMSGBOXES /NORESTART /CLOSEAPPLICATIONS /LOG=`"$pwd\update.log`" /UPDATE=1 /RELAUNCH=1"
$null = $update.Handle
Start-Sleep 4
$null = $window.CloseMainWindow()
if (-not $update.WaitForExit(300000)) { throw "The update hangs" }
Get-Content update.log -Tail 15
if ($update.ExitCode -ne 0) { throw "The update failed with exit code $($update.ExitCode)" }
if (-not (Test-Path $marker)) { throw "The update did not replace the files" }
Start-Sleep 8
$new = Get-Process RAWDeveloper -ErrorAction SilentlyContinue
if (-not $new) { throw "The new version was not started" }
$new | Stop-Process -Force
Start-Sleep 2

Write-Host "Uninstall"
Start-Process -Wait -FilePath installed\unins000.exe -ArgumentList "/VERYSILENT /SUPPRESSMSGBOXES"
Start-Sleep 3
if (Test-Path $app) { throw "The program is still there after uninstalling" }
Write-Host "All good"
