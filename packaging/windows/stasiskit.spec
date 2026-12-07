# -*- mode: python ; coding: utf-8 -*-
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PyInstaller spec for single-file Windows StasisKit.exe (--onefile --windowed)."""

import os
import re
import sys

SPEC_DIR = os.path.abspath(SPECPATH)
REPO = os.path.abspath(os.path.join(SPEC_DIR, "..", ".."))
BUILD_ASSETS = os.path.join(SPEC_DIR, "build")
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _discover_submodules(pkg_name, root_dir):
    """Walk the package tree directly so dynamically imported scenes/subjects are never missed."""
    mods = []
    pkg_dir = os.path.join(root_dir, pkg_name)
    for cur, dirs, files in os.walk(pkg_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        rel = os.path.relpath(cur, root_dir)
        base = rel.replace(os.sep, ".")
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            mod = base if fn == "__init__.py" else f"{base}.{fn[:-3]}"
            mods.append(mod)
    return mods

with open(os.path.join(REPO, "stasiskit", "__init__.py"), encoding="utf-8") as _f:
    _m = re.search(r'__version__\s*=\s*"([^"]+)"', _f.read())
VERSION = _m.group(1) if _m else "1.0.0"
_parts = [int(p) for p in re.findall(r"\d+", VERSION)[:4]]
VER_TUPLE = tuple((_parts + [0, 0, 0, 0])[:4])

# Windows PE version metadata (shows nicely in File Explorer Properties -> Details)
version_info = None
try:
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
    )
    version_info = VSVersionInfo(
        ffi=FixedFileInfo(
            filevers=VER_TUPLE,
            prodvers=VER_TUPLE,
            mask=0x3F,
            flags=0x0,
            OS=0x40004,
            fileType=0x1,
            subtype=0x0,
            date=(0, 0),
        ),
        kids=[
            StringFileInfo([
                StringTable(
                    "040904B0",
                    [
                        StringStruct("CompanyName", "StasisKit"),
                        StringStruct("FileDescription", "StasisKit - ASCII Hypersleep Companion"),
                        StringStruct("FileVersion", VERSION),
                        StringStruct("InternalName", "StasisKit"),
                        StringStruct("LegalCopyright", "Copyright (C) 2026 whp199 (AGPL-3.0-or-later)"),
                        StringStruct("OriginalFilename", "StasisKit.exe"),
                        StringStruct("ProductName", "StasisKit"),
                        StringStruct("ProductVersion", VERSION),
                    ],
                )
            ]),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )
except Exception:
    version_info = None

datas = [
    (os.path.join(REPO, "stasiskit", "companions", "*.toml"), os.path.join("stasiskit", "companions")),
    (os.path.join(REPO, "stasiskit", "data", "*.toml"), os.path.join("stasiskit", "data")),
    (os.path.join(REPO, "LICENSE"), "."),
]

font_ttf = os.path.join(BUILD_ASSETS, "fonts", "Hack-Regular.ttf")
if os.path.isfile(font_ttf):
    datas.append((font_ttf, os.path.join("stasiskit", "fonts")))
font_lic = os.path.join(BUILD_ASSETS, "fonts", "HACK_LICENSE.md")
if os.path.isfile(font_lic):
    datas.append((font_lic, os.path.join("stasiskit", "fonts")))

icon_ico = os.path.join(BUILD_ASSETS, "StasisKit.ico")
icon_arg = icon_ico if os.path.isfile(icon_ico) else None

# Collect every stasiskit submodule (scenes and Cathedral subjects are loaded via importlib)
_pkg_mods = _discover_submodules("stasiskit", REPO)
assert "stasiskit.scenes.cathedral.mary" in _pkg_mods, "missing Cathedral subject modules"
assert "stasiskit.audio.winmm" in _pkg_mods, "missing Windows audio backend"
assert "stasiskit.gui" in _pkg_mods, "missing Windows GUI module"

hiddenimports = _pkg_mods + [
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
    "PIL.JpegImagePlugin",
]

excludes = [
    "tkinter",
    "_tkinter",
    "matplotlib",
    "scipy",
    "pytest",
    "IPython",
    "notebook",
    "PyQt5",
    "PyQt6",
    "PySide6",
    "wx",
    "PIL.ImageTk",
    "PIL.ImageQt",
]

a = Analysis(
    [os.path.join(SPEC_DIR, "entry.py")],
    pathex=[REPO],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="StasisKit",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,             # UPX triggers AV false positives on Windows
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,         # native GUI window on double-click (use --console for terminal mode)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_arg,
    version=version_info,
)
