# PyInstaller recipe for the FairGauge desktop app on Windows.
#
# Build from the repository root in a clean environment with FairGauge installed
# (reinstall after changing the code, because the build reads the installed copy):
#     pip install . pyinstaller
#     pyinstaller packaging\FairGauge.spec --noconfirm
# writes the one-folder app to dist\FairGauge\. Share the whole folder, not only the .exe.
#     pyinstaller packaging\FairGauge.spec --noconfirm -- --onefile
# writes a single dist\FairGauge.exe. It unpacks itself to a temporary folder on
# every start, so it opens more slowly.
#
# Either way, model runtimes (.venv-model-<version>) go next to FairGauge.exe.

import argparse
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

options = argparse.ArgumentParser()
options.add_argument("--onefile", action="store_true", help="build a single FairGauge.exe")
ONEFILE = options.parse_args().onefile

ROOT = Path(SPECPATH).parent
PACKAGE = ROOT / "src" / "fair_gauge"

# CustomTkinter reads its themes, fonts and icons from disk.
datas = collect_data_files("customtkinter")

# Audits record the versions of these packages (fair_gauge.audit.ENVIRONMENT_PACKAGES)
# from their installed metadata, which PyInstaller leaves out unless asked.
for package in (
    "fair-gauge", "numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "fairlearn", "skops",
    "matplotlib", "reportlab",
):
    datas += copy_metadata(package)

# A model saved with another scikit-learn version runs in that version's own
# Python, which imports fair_gauge.model_worker from _internal\fair_gauge.
# That Python cannot read the bundled archive, so ship the source files too.
for source in PACKAGE.rglob("*.py"):
    datas.append((str(source), str(Path("fair_gauge") / source.parent.relative_to(PACKAGE))))

# skops imports its persistence modules by name. skops.io.old has no __init__.py,
# so collect_submodules misses it and its modules are listed by hand.
hiddenimports = collect_submodules("skops") + [
    "skops.io.old._general_v0",
    "skops.io.old._numpy_v0",
    "skops.io.old._numpy_v1",
]


a = Analysis(
    [str(ROOT / "packaging" / "launch_fairgauge.py")],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe_options = dict(
    name="FairGauge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

if ONEFILE:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], runtime_tmpdir=None, **exe_options)
else:
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, **exe_options)
    coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, upx_exclude=[], name="FairGauge")
