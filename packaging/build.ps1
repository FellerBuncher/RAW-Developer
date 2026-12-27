# Builds dist\RAWDeveloper-Setup.exe: one file with the app, Python, the AI models and an installer.
# GitHub Actions runs this; to do it yourself:  powershell -ExecutionPolicy Bypass -File packaging\build.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)
$version = python -c "import raw_developer; print(raw_developer.__version__)"
if ($LASTEXITCODE) { throw "Install the app first: python -m pip install -e .[dev]" }

# The scene model comes from Hugging Face at a fixed revision; its hash is checked.
python -c "from raw_developer import vision; t = vision.MODELS / vision.CLIP_NAME; t.exists() or vision.download(t)"
if ($LASTEXITCODE) { throw "Could not fetch the AI model" }
python packaging\make_icon.py packaging\icon.ico
if ($LASTEXITCODE) { throw "Could not draw the icon" }

python -m PyInstaller --noconfirm --clean --windowed --name RAWDeveloper --icon packaging\icon.ico `
    --collect-all rawpy --collect-binaries lensfunpy --add-data "raw_developer/models:raw_developer/models" `
    --exclude-module tkinter --exclude-module matplotlib packaging\launcher.py
if ($LASTEXITCODE) { throw "PyInstaller failed" }

# Parts of the libraries that the app never uses: video, face cascades, Lensfun's own database, the C version of
# ONNX Runtime (the Python one is complete), software OpenGL, translations of Qt, AVIF.
$inside = "dist\RAWDeveloper\_internal"
foreach ($part in "cv2\opencv_videoio_ffmpeg*.dll", "cv2\data", "lensfunpy\db_files", "onnxruntime\capi\onnxruntime.dll",
        "PySide6\opengl32sw.dll", "PySide6\translations", "PIL\_avif*.pyd") {
    Remove-Item -Recurse -Force -ErrorAction Ignore "$inside\$part"
}

$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) {
    if (-not (Get-Command choco -ErrorAction SilentlyContinue)) { throw "Inno Setup 6 is needed: https://jrsoftware.org/isdl.php" }
    choco install innosetup --no-progress -y
}
& $iscc /Qp "/DAppVersion=$version" packaging\installer.iss
if ($LASTEXITCODE) { throw "Inno Setup failed" }
Write-Host "Built dist\RAWDeveloper-Setup.exe ($version)"
