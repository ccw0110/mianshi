param(
    [string]$IndexUrl = "https://pypi.tuna.tsinghua.edu.cn/simple",
    [string]$OutputDirectory = "dist"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRootFull = [System.IO.Path]::GetFullPath($ProjectRoot)
$BuildEnvironment = Join-Path $ProjectRoot ".build-cloud"
$BuildPython = Join-Path $BuildEnvironment "Scripts\python.exe"
$StageParent = Join-Path $ProjectRoot "build\cloud-portable"
$StageRoot = Join-Path $StageParent "InterviewAssistant"
$WorkPath = Join-Path $ProjectRoot "build\pyinstaller-cloud"
$OutputRoot = if ([System.IO.Path]::IsPathRooted($OutputDirectory)) {
    [System.IO.Path]::GetFullPath($OutputDirectory)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $OutputDirectory))
}

function New-BuildEnvironment {
    $Candidates = New-Object System.Collections.Generic.List[object]
    $PyLauncher = Get-Command "py.exe" -ErrorAction SilentlyContinue
    if ($null -ne $PyLauncher) {
        foreach ($Selector in @("-3.12", "-3.11", "-3.10", "-3")) {
            $Candidates.Add([pscustomobject]@{
                Executable = $PyLauncher.Source
                Prefix = @($Selector)
            })
        }
    }
    $PythonCommand = Get-Command "python.exe" -ErrorAction SilentlyContinue
    if ($null -ne $PythonCommand) {
        $Candidates.Add([pscustomobject]@{
            Executable = $PythonCommand.Source
            Prefix = @()
        })
    }

    $VersionCheck = "import struct,sys; raise SystemExit(0 if sys.version_info >= (3,10) and struct.calcsize('P') == 8 else 1)"
    foreach ($Candidate in $Candidates) {
        $CheckArguments = @($Candidate.Prefix) + @("-c", $VersionCheck)
        & $Candidate.Executable @CheckArguments 1>$null 2>$null
        if ($LASTEXITCODE -ne 0) {
            continue
        }
        Write-Host "Creating an isolated cloud build environment..." -ForegroundColor Cyan
        $VenvArguments = @($Candidate.Prefix) + @("-m", "venv", $BuildEnvironment)
        & $Candidate.Executable @VenvArguments
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create the cloud build environment."
        }
        return
    }
    throw "No compatible 64-bit Python was found on the build computer."
}

function Remove-ValidatedBuildDirectory {
    param([string]$Target, [string]$ExpectedLeaf)

    if (-not (Test-Path -LiteralPath $Target)) {
        return
    }
    $Resolved = [System.IO.Path]::GetFullPath($Target)
    $InsideProject = $Resolved.StartsWith(
        $ProjectRootFull + [System.IO.Path]::DirectorySeparatorChar,
        [System.StringComparison]::OrdinalIgnoreCase
    )
    if (-not $InsideProject -or (Split-Path -Leaf $Resolved) -ne $ExpectedLeaf) {
        throw "Refusing to clean an unexpected build path: $Resolved"
    }
    Remove-Item -LiteralPath $Resolved -Recurse -Force
}

Set-Location $ProjectRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"

if (-not (Test-Path -LiteralPath $BuildPython -PathType Leaf)) {
    New-BuildEnvironment
}

$BuildVersionCheck = "import struct,sys; raise SystemExit(0 if sys.version_info >= (3,10) and struct.calcsize('P') == 8 else 1)"
& $BuildPython -c $BuildVersionCheck 1>$null 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "The existing .build-cloud environment is not a compatible 64-bit Python 3.10+ environment. Delete only .build-cloud and run this script again."
}

Write-Host "Installing or validating cloud build dependencies..." -ForegroundColor Cyan
& $BuildPython -m pip install `
    --index-url $IndexUrl `
    --timeout 300 `
    --retries 10 `
    --prefer-binary `
    --disable-pip-version-check `
    -r requirements-build.txt
if ($LASTEXITCODE -ne 0 -and $IndexUrl -ne "https://pypi.org/simple") {
    Write-Host "The selected mirror is missing a package; retrying with official PyPI..." -ForegroundColor Yellow
    & $BuildPython -m pip install `
        --index-url "https://pypi.org/simple" `
        --timeout 300 `
        --retries 10 `
        --prefer-binary `
        --disable-pip-version-check `
        -r requirements-build.txt
}
if ($LASTEXITCODE -ne 0) {
    throw "Cloud build dependency installation failed."
}

Remove-ValidatedBuildDirectory -Target $StageRoot -ExpectedLeaf "InterviewAssistant"
Remove-ValidatedBuildDirectory -Target $WorkPath -ExpectedLeaf "pyinstaller-cloud"
New-Item -ItemType Directory -Path $StageParent -Force | Out-Null
New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null

Write-Host "Building the Windows 64-bit portable directory..." -ForegroundColor Green
& $BuildPython -m PyInstaller `
    --noconfirm `
    --clean `
    --distpath $StageParent `
    --workpath $WorkPath `
    cloud_portable.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed to build the cloud portable release."
}

if (-not (Test-Path -LiteralPath (Join-Path $StageRoot "InterviewAssistant.exe") -PathType Leaf)) {
    throw "Portable validation failed: InterviewAssistant.exe is missing."
}

Copy-Item -LiteralPath ".env.example" -Destination (Join-Path $StageRoot ".env.example") -Force
Copy-Item -LiteralPath "PORTABLE_README.txt" -Destination (Join-Path $StageRoot "README.txt") -Force
New-Item -ItemType Directory -Path (Join-Path $StageRoot ".streamlit") -Force | Out-Null
Copy-Item -LiteralPath ".streamlit\config.toml" -Destination (Join-Path $StageRoot ".streamlit\config.toml") -Force
New-Item -ItemType Directory -Path (Join-Path $StageRoot "data") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $StageRoot "logs") -Force | Out-Null

$ForbiddenNames = @("faster_whisper", "ctranslate2", "soundcard", "webrtcvad", "scipy")
$Unexpected = Get-ChildItem -LiteralPath $StageRoot -Recurse -Force | Where-Object {
    $LowerName = $_.Name.ToLowerInvariant()
    $CandidateName = $_
    $ForbiddenNames | Where-Object {
        $LowerName -eq $_ -or
        $LowerName -eq "$_.libs" -or
        $LowerName.StartsWith("$_-") -or
        $CandidateName.BaseName.ToLowerInvariant() -eq $_
    }
} | Select-Object -First 1
if ($null -ne $Unexpected) {
    throw "Cloud-only validation failed; local ASR artifact found: $($Unexpected.FullName)"
}
if (Test-Path -LiteralPath (Join-Path $StageRoot ".env")) {
    throw "Cloud-only validation failed: plaintext .env must not be included."
}

$Timestamp = Get-Date -Format "yyyyMMdd-HHmmssfff"
$ArchiveName = "interview-assistant-cloud-win64-$Timestamp.zip"
$ArchivePath = Join-Path $OutputRoot $ArchiveName
Compress-Archive -LiteralPath $StageRoot -DestinationPath $ArchivePath -CompressionLevel Optimal -Force

$ArchiveHash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
$ChecksumPath = "$ArchivePath.sha256"
[System.IO.File]::WriteAllText(
    $ChecksumPath,
    "$ArchiveHash *$ArchiveName`r`n",
    [System.Text.Encoding]::ASCII
)

Write-Host ""
Write-Host "Cloud portable package created:" -ForegroundColor Green
Write-Host $ArchivePath -ForegroundColor Cyan
Write-Host "SHA256: $ArchiveHash" -ForegroundColor DarkGray
Write-Host "The target PC does not need Python or pip." -ForegroundColor Green
Write-Host "The package intentionally excludes .env and your API keys." -ForegroundColor Yellow
