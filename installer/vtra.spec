# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for "Vtra" (ぶいとら！).
# Build with:  pyinstaller installer/vtra.spec --noconfirm
# Produces a one-folder app at dist/Vtra/Vtra.exe (packaged into an
# installer afterwards by installer/vtra.iss / Inno Setup).

import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(os.path.dirname(SPEC), ".."))
SRC = os.path.join(ROOT, "src")

datas = []
hiddenimports = []

for pkg in ("whisper", "sounddevice"):
    datas += collect_data_files(pkg)

for pkg in ("whisper", "tiktoken_ext"):
    hiddenimports += collect_submodules(pkg)

# Optional dependency: the app itself falls back gracefully if these are
# missing, but we bundle them when present at build time.
try:
    import PIL  # noqa: F401
    datas += collect_data_files("PIL")
    hiddenimports += ["PIL._tkinter_finder"]
except ImportError:
    pass

try:
    import pyaudiowpatch  # noqa: F401
    hiddenimports += ["pyaudiowpatch"]
except ImportError:
    pass

a = Analysis(
    [os.path.join(SRC, "vrc_translator.py")],
    pathex=[SRC],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "notebook", "IPython"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Vtra",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=os.path.join(ROOT, "installer", "assets", "vtra.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="Vtra",
)
