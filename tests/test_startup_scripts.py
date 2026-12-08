from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_runtime_is_stable_and_lan_bound() -> None:
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))

    assert config["server"]["address"] == "0.0.0.0"
    assert config["server"]["port"] == 8501
    assert config["server"]["headless"] is True
    assert config["server"]["fileWatcherType"] == "none"
    assert config["server"]["runOnSave"] is False
    assert config["browser"]["gatherUsageStats"] is False


def test_start_script_keeps_dependency_and_process_safety_contracts() -> None:
    script = (ROOT / "start.ps1").read_text(encoding="utf-8")

    assert ".requirements.sha256" in script
    assert "--fingerprint" in script
    assert "--mode startup" in script
    assert "--mode dependencies" in script
    assert "System.Threading.Mutex" in script
    assert "TCP port" not in script  # Port wording is centralized in the redacting checker.
    assert "Stop-Process -Id $Process.Id" in script
    assert "The web answer view remains available" in script
    assert "Start-Transcript" in script
    assert "INTERVIEW_ASSISTANT_LOG_DIR" in script


def test_cloud_release_is_portable_and_excludes_plaintext_secrets() -> None:
    script = (ROOT / "build_cloud_portable.ps1").read_text(encoding="utf-8")
    batch = (ROOT / "打包发布.bat").read_text(encoding="utf-8")

    assert "PyInstaller" in script
    assert "cloud_portable.spec" in script
    assert "struct.calcsize('P') == 8" in script
    assert 'Copy-Item -LiteralPath ".env.example"' in script
    assert 'Join-Path $StageRoot "README.txt"' in script
    assert 'Join-Path $StageRoot ".env"' in script
    assert "plaintext .env must not be included" in script
    assert "SHA256" in script
    assert "build_cloud_portable.ps1" in batch
    assert not (ROOT / "package.ps1").exists()


def test_batch_launchers_use_their_matching_powershell_entrypoints() -> None:
    start_batch = (ROOT / "start.bat").read_text(encoding="utf-8")
    check_batch = (ROOT / "check.bat").read_text(encoding="utf-8")

    assert 'start.ps1"' in start_batch
    assert 'check.ps1"' in check_batch
    assert "check.bat" in start_batch


def test_self_check_without_venv_stays_offline_and_explains_recovery() -> None:
    script = (ROOT / "check.ps1").read_text(encoding="utf-8")

    assert ".venv is not installed yet" in script
    assert "Run start.bat once" in script
    assert "-m pip" not in script
    assert "http://" not in script
    assert "https://" not in script
