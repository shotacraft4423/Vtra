# Vtra installer build

This folder turns the Python source in `src/` into `VtraSetup.exe` — a normal
Windows installer that a user double-clicks, clicks through, and ends up
with "ぶいとら！" in their Start Menu / on their Desktop. No Python, no `pip
install`, no command prompt.

Pipeline:

```
src/vrc_translator.py  --(PyInstaller)-->  dist/Vtra/Vtra.exe (+ deps)
                        --(Inno Setup)-->  dist_installer/VtraSetup.exe
```

## Building automatically (recommended)

Building requires a real Windows machine (PyInstaller does not
cross-compile), so this repo builds it in CI instead:

- `.github/workflows/build-installer.yml` runs on `windows-latest`.
- Trigger it manually from the **Actions** tab ("Run workflow"), or push a
  tag like `v5.1.0` to also attach `VtraSetup.exe` to a GitHub Release.
- Download the `VtraSetup` artifact (or the release asset) — that file is
  what you upload to Booth / hand to users.

## Building locally on Windows

```powershell
py -m pip install --upgrade pip
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
py -m pip install -r src\requirements.txt
py -m pip install pyinstaller pyinstaller-hooks-contrib

pyinstaller installer\vtra.spec --noconfirm --clean

# Requires Inno Setup 6 installed (https://jrsoftware.org/isinfo.php)
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer\vtra.iss
```

The finished installer is written to `dist_installer\VtraSetup.exe`.

## Files

| File | Purpose |
|---|---|
| `vtra.spec` | PyInstaller build spec — bundles the app + Whisper/torch/sounddevice data files into `dist/Vtra/`. |
| `vtra.iss` | Inno Setup script — packages `dist/Vtra/` into a single-file installer with Start Menu/Desktop shortcuts and an uninstaller. Installs per-user (no admin prompt). |
| `assets/vtra.ico` | App/installer icon. |

## Notes

- The installer installs to `%LocalAppData%\Programs\Vtra` by default, so no
  administrator rights are needed to install or uninstall.
- Whisper/torch are bundled with the app; users still need their own API key
  for whichever translation engine they pick (DeepL/Gemini/Claude/OpenAI),
  entered in the app's Settings tab on first run.
- `src/start.bat` + `src/install_packages.py` are kept as a manual/dev
  fallback (useful if you're hacking on the source directly), but end users
  should just use `VtraSetup.exe`.
