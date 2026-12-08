param(
    [string]$IndexUrl = "https://pypi.tuna.tsinghua.edu.cn/simple",
    [ValidateRange(1, 65535)]
    [int]$Port = 8501,
    [switch]$NoOverlay
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$ExitCode = 0
$StartupMutex = $null
$MutexOwned = $false
$OverlayProcess = $null
$BrowserOpenerProcess = $null
$TranscriptStarted = $false
$LogDirectory = Join-Path $ProjectRoot "logs"
$LogPath = Join-Path $LogDirectory ("startup-" + (Get-Date -Format "yyyy-MM-dd") + ".log")

function New-ProjectVirtualEnvironment {
    param([string]$Destination)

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

        Write-Host "Creating the Python virtual environment..." -ForegroundColor Cyan
        $VenvArguments = @($Candidate.Prefix) + @("-m", "venv", $Destination)
        & $Candidate.Executable @VenvArguments
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create the Python virtual environment."
        }
        return
    }

    throw "No compatible 64-bit Python was found. Install Python 3.10 or newer, then run start.bat again."
}

function Stop-ChildProcess {
    param([System.Diagnostics.Process]$Process)
    if ($null -eq $Process) {
        return
    }
    try {
        if (-not $Process.HasExited) {
            Stop-Process -Id $Process.Id -ErrorAction SilentlyContinue
        }
    }
    catch {
        # The process already exited between the status check and cleanup.
    }
}

try {
    try {
        New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
        Start-Transcript -Path $LogPath -Append | Out-Null
        $TranscriptStarted = $true
        Write-Host "Startup log: $LogPath" -ForegroundColor DarkGray
    }
    catch {
        Write-Host "Warning: the persistent startup log could not be opened. Startup will continue." -ForegroundColor Yellow
    }

    $CreatedNew = $false
    $MutexName = "Local\InterviewAssistant.Startup.Port$Port"
    $StartupMutex = [System.Threading.Mutex]::new($true, $MutexName, [ref]$CreatedNew)
    if (-not $CreatedNew) {
        Write-Host "The interview assistant is already being started or is already running on port $Port." -ForegroundColor Yellow
        Write-Host "No existing process was stopped. Open http://localhost:$Port in your browser." -ForegroundColor Cyan
        Start-Sleep -Milliseconds 1200
    }
    else {
        $MutexOwned = $true
        $StartupCheck = Join-Path $ProjectRoot "startup_check.py"
        if (-not (Test-Path -LiteralPath $StartupCheck -PathType Leaf)) {
            throw "startup_check.py is missing. Re-extract the complete package."
        }

        $VenvDirectory = Join-Path $ProjectRoot ".venv"
        $PythonExe = Join-Path $VenvDirectory "Scripts\python.exe"
        if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
            New-ProjectVirtualEnvironment -Destination $VenvDirectory
        }

        $RuntimeCheck = "import struct,sys; raise SystemExit(0 if sys.version_info >= (3,10) and struct.calcsize('P') == 8 else 1)"
        & $PythonExe -c $RuntimeCheck
        if ($LASTEXITCODE -ne 0) {
            throw "The .venv Python runtime is damaged or unsupported. Rename .venv and run start.bat again."
        }

        $env:PYTHONUTF8 = "1"
        $env:PYTHONUNBUFFERED = "1"
        $env:INTERVIEW_ASSISTANT_LOG_DIR = $LogDirectory

        & $PythonExe $StartupCheck --project-root $ProjectRoot --port $Port --mode startup
        if ($LASTEXITCODE -ne 0) {
            throw "Local startup preflight failed. Review the messages above; no existing process was stopped."
        }

        $FingerprintOutput = & $PythonExe $StartupCheck --project-root $ProjectRoot --fingerprint
        if ($LASTEXITCODE -ne 0) {
            throw "Could not calculate the requirements fingerprint."
        }
        $RequirementsFingerprint = (($FingerprintOutput | Out-String).Trim())
        $FingerprintMarker = Join-Path $VenvDirectory ".requirements.sha256"
        $RecordedFingerprint = ""
        if (Test-Path -LiteralPath $FingerprintMarker -PathType Leaf) {
            $RecordedFingerprint = (Get-Content -LiteralPath $FingerprintMarker -Raw).Trim()
        }

        $DependenciesReady = $false
        if ($RecordedFingerprint -eq $RequirementsFingerprint) {
            & $PythonExe $StartupCheck --project-root $ProjectRoot --mode dependencies
            $DependenciesReady = ($LASTEXITCODE -eq 0)
        }
        else {
            Write-Host "Dependency definition changed or has not been verified yet." -ForegroundColor DarkGray
        }

        if (-not $DependenciesReady) {
            $IndexLabel = "the configured Python package index"
            try {
                $ParsedIndex = [uri]$IndexUrl
                if ($ParsedIndex.Host) {
                    $IndexLabel = $ParsedIndex.Host
                }
            }
            catch {
                # Keep the URL out of logs; pip will validate it.
            }
            Write-Host "Installing or repairing dependencies from $IndexLabel ..." -ForegroundColor Cyan
            & $PythonExe -m pip install `
                --index-url $IndexUrl `
                --timeout 300 `
                --retries 10 `
                --prefer-binary `
                --disable-pip-version-check `
                -r requirements.txt

            if ($LASTEXITCODE -ne 0) {
                throw "Dependency installation failed. Check the network, then run start.bat again; the existing .venv can be reused."
            }

            & $PythonExe $StartupCheck --project-root $ProjectRoot --mode dependencies
            if ($LASTEXITCODE -ne 0) {
                throw "Dependencies were installed but failed the local import or consistency check."
            }
            [System.IO.File]::WriteAllText(
                $FingerprintMarker,
                $RequirementsFingerprint,
                [System.Text.Encoding]::ASCII
            )
        }
        else {
            Write-Host "Dependencies are ready; no package download is needed." -ForegroundColor DarkGray
        }

        $PythonwExe = Join-Path $VenvDirectory "Scripts\pythonw.exe"
        if (-not $NoOverlay) {
            if (Test-Path -LiteralPath $PythonwExe -PathType Leaf) {
                try {
                    $OverlayProcess = Start-Process `
                        -FilePath $PythonwExe `
                        -ArgumentList @("startup_check.py", "--run-overlay") `
                        -WorkingDirectory $ProjectRoot `
                        -WindowStyle Normal `
                        -PassThru
                    Start-Sleep -Milliseconds 450
                    if ($OverlayProcess.HasExited) {
                        $OverlayExitCode = $OverlayProcess.ExitCode
                        $OverlayProcess = $null
                        if ($OverlayExitCode -eq 0) {
                            Write-Host "An existing answer overlay will be reused." -ForegroundColor DarkGray
                        }
                        else {
                            Write-Host "Warning: the answer overlay could not start. The web answer view remains available." -ForegroundColor Yellow
                            Write-Host "Overlay details: $(Join-Path $LogDirectory 'overlay.log')" -ForegroundColor DarkGray
                        }
                    }
                }
                catch {
                    $OverlayProcess = $null
                    Write-Host "Warning: the answer overlay could not be launched. The web answer view remains available." -ForegroundColor Yellow
                }
            }
            else {
                Write-Host "Warning: pythonw.exe is unavailable. Starting with the web answer view only." -ForegroundColor Yellow
            }
        }

        if (Test-Path -LiteralPath $PythonwExe -PathType Leaf) {
            try {
                $BrowserOpenerProcess = Start-Process `
                    -FilePath $PythonwExe `
                    -ArgumentList @("startup_check.py", "--wait-and-open", "--port", $Port, "--timeout", "30") `
                    -WorkingDirectory $ProjectRoot `
                    -WindowStyle Hidden `
                    -PassThru
            }
            catch {
                $BrowserOpenerProcess = $null
                Write-Host "Open http://localhost:$Port manually after startup." -ForegroundColor Yellow
            }
        }
        else {
            Write-Host "Open http://localhost:$Port manually after startup." -ForegroundColor Yellow
        }

        Write-Host "Starting the interview assistant on http://localhost:$Port ..." -ForegroundColor Green
        & $PythonExe -m streamlit run app.py --server.port $Port
        $StreamlitExitCode = $LASTEXITCODE
        if ($StreamlitExitCode -ne 0) {
            throw "Streamlit stopped with exit code $StreamlitExitCode."
        }
    }
}
catch {
    $ExitCode = 1
    Write-Host ""
    Write-Host "STARTUP FAILED: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "No unrelated or pre-existing process was terminated." -ForegroundColor Yellow
    Write-Host "Startup log: $LogPath" -ForegroundColor Cyan
}
finally {
    Stop-ChildProcess -Process $BrowserOpenerProcess
    Stop-ChildProcess -Process $OverlayProcess
    if ($MutexOwned -and $null -ne $StartupMutex) {
        try {
            $StartupMutex.ReleaseMutex()
        }
        catch {
            # The operating system will release it when this process exits.
        }
    }
    if ($null -ne $StartupMutex) {
        $StartupMutex.Dispose()
    }
    if ($TranscriptStarted) {
        try {
            Stop-Transcript | Out-Null
        }
        catch {
            # Logging must never turn a clean shutdown into a failure.
        }
    }
}

exit $ExitCode
