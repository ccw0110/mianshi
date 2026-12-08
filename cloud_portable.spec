# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_submodules,
    copy_metadata,
)


project_root = Path(SPECPATH).resolve()

streamlit_data, streamlit_binaries, streamlit_hidden = collect_all("streamlit")
datas = [
    (str(project_root / "app.py"), "."),
    *streamlit_data,
    *copy_metadata("streamlit"),
    *collect_data_files("docx"),
]
binaries = [*streamlit_binaries]
hiddenimports = [
    *streamlit_hidden,
    *collect_submodules("interview_assistant"),
    *collect_submodules("socksio"),
    *collect_submodules("websockets"),
    "certifi",
    "docx",
    "pypdf",
]

# These packages belonged to the removed local Whisper/WASAPI path.  Keeping
# explicit exclusions prevents a transitive or optional import from silently
# bloating the cloud-only release in a developer environment that still has
# old packages installed.
cloud_excludes = [
    "av",
    "ctranslate2",
    "faster_whisper",
    "scipy",
    "soundcard",
    "webrtcvad",
]

a = Analysis(
    [str(project_root / "cloud_launcher.py")],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=cloud_excludes,
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="InterviewAssistant",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="InterviewAssistant",
)
