param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$ExitCode = 0
$TranscriptStarted = $false
$LogDirectory = Join-Path $ProjectRoot "logs"
$LogPath = Join-Path $LogDirectory ("self-check-" + (Get-Date -Format "yyyy-MM-dd") + ".log")

try {
    try {
        New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
        Start-Transcript -Path $LogPath -Append | Out-Null
        $TranscriptStarted = $true
    }
    catch {
        Write-Host "Warning: the self-check log could not be opened." -ForegroundColor Yellow
    }

    Write-Host "Interview assistant offline self-check" -ForegroundColor Cyan
    Write-Host "No external network request will be made and credential values will not be printed." -ForegroundColor DarkGray

    $PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        throw ".venv is not installed yet. Run start.bat once to create it and install dependencies."
    }
    $StartupCheck = Join-Path $ProjectRoot "startup_check.py"
    if (-not (Test-Path -LiteralPath $StartupCheck -PathType Leaf)) {
        throw "startup_check.py is missing. Re-extract the complete package."
    }

    $env:PYTHONUTF8 = "1"
    & $PythonExe $StartupCheck --project-root $ProjectRoot --port $Port --mode diagnose
    if ($LASTEXITCODE -ne 0) {
        $ExitCode = 1
    }
}
catch {
    $ExitCode = 1
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
}
finally {
    Write-Host "Self-check log: $LogPath" -ForegroundColor DarkGray
    if ($TranscriptStarted) {
        try {
            Stop-Transcript | Out-Null
        }
        catch {
            # A logging failure must not hide the diagnostic result.
        }
    }
}

exit $ExitCode
