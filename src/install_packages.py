"""
install_packages.py
コンパイル環境不要でインストールできるパッケージ構成
PyAudio の代わりに sounddevice を使用（ビルド済みwheelのみ）
"""
import subprocess
import sys
import os
import platform


def install(pkg, quiet=True, extra_args=None):
    args = [sys.executable, "-m", "pip", "install", pkg]
    if quiet:
        args.append("--quiet")
    if extra_args:
        args.extend(extra_args)
    r = subprocess.run(args, capture_output=True, text=True)
    return r.returncode == 0


def check_import(module):
    r = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True
    )
    return r.returncode == 0


print("=" * 50)
print("  VRChat Translator - Package Installer")
print("=" * 50)
print(f"  Python: {sys.version.split()[0]}")
print(f"  OS: {platform.system()} {platform.machine()}")
print()

# 通常パッケージ（コンパイル不要）
packages = [
    ("numpy",      "numpy"),
    ("requests",   "requests"),
    ("python-osc", "pythonosc"),
    ("scipy",      "scipy"),
]

for pkg_name, import_name in packages:
    if check_import(import_name):
        print(f"  [OK] {pkg_name} already installed")
        continue
    print(f"  Installing {pkg_name}...", end="", flush=True)
    if install(pkg_name):
        print(" done")
    else:
        print(" FAILED")

# sounddevice（PyAudio代替・コンパイル不要）
print()
print("  Installing sounddevice (PyAudio alternative, no compiler needed)...")
if check_import("sounddevice"):
    print("  [OK] sounddevice already installed")
else:
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "sounddevice",
         "--only-binary=:all:", "--quiet"],
        capture_output=True, text=True
    )
    if r.returncode == 0 and check_import("sounddevice"):
        print("  [OK] sounddevice installed")
    else:
        if install("sounddevice"):
            print("  [OK] sounddevice installed")
        else:
            print("  [FAIL] sounddevice installation failed")
            print("  Try manually: pip install sounddevice")

# PyTorch
print()
print("  Installing PyTorch (CPU)...")
if check_import("torch"):
    print("  [OK] PyTorch already installed")
else:
    print("    This may take several minutes...", flush=True)
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "torch",
         "--index-url", "https://download.pytorch.org/whl/cpu", "--quiet"],
        capture_output=True, text=True
    )
    if r.returncode == 0:
        print("  [OK] PyTorch installed")
    else:
        print("  [FAIL] PyTorch installation failed:", r.stderr[:200])

# pyaudiowpatch（WASAPIループバック用・オプション）
print()
print("  Installing pyaudiowpatch (WASAPI loopback, optional)...")
if check_import("pyaudiowpatch"):
    print("  [OK] pyaudiowpatch already installed")
else:
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "pyaudiowpatch",
         "--only-binary=:all:", "--quiet"],
        capture_output=True, text=True
    )
    if r.returncode == 0 and check_import("pyaudiowpatch"):
        print("  [OK] pyaudiowpatch installed (WASAPIループバック有効)")
    else:
        print("  [INFO] pyaudiowpatch skipped - sounddeviceフォールバックで動作")
        print("         (相手の声はステレオミキサーモードになります)")

# Whisper
print()
print("  Installing OpenAI Whisper...")
if check_import("whisper"):
    print("  [OK] Whisper already installed")
else:
    if install("openai-whisper"):
        print("  [OK] Whisper installed")
    else:
        print("  [FAIL] Whisper installation failed")

print()
print("=" * 50)

required = ["sounddevice", "numpy", "requests", "pythonosc", "whisper"]
all_ok = all(check_import(m) for m in required)

if check_import("pyaudiowpatch"):
    print("  [OK] pyaudiowpatch: WASAPIループバック有効（相手の声を自動キャプチャ）")
else:
    print("  [INFO] pyaudiowpatch なし: sounddevice/ステレオミキサーモードで動作")

if all_ok:
    print("  All packages installed! Starting app...")
    print("=" * 50)
    os.system(f'"{sys.executable}" vrc_translator.py')
else:
    missing = [m for m in required if not check_import(m)]
    print(f"  Missing: {', '.join(missing)}")
    print("  Please fix the errors above and run start.bat again.")
    print("=" * 50)
    input("Press Enter to exit...")
