# Installation and first start

Download the installer for your system from the
[releases page](https://github.com/maxmheinze/ibkwgcs/releases): the newest version is at the
top, the files are under *Assets*. To update, install the new version over the old one; your
games and settings stay. What changed: [CHANGELOG](../CHANGELOG.md).

## What computer you need

| Work | Computer |
|---|---|
| Processing a game (detection, tracking, identification, ball; the overnight run) | An **Apple Silicon Mac** (M1 or newer) or a PC with an **NVIDIA graphics card**. A 4K game takes 4–6 hours. Without one of these, detection runs on the processor: about **30 hours** per game, so in practice not usable |
| Checks, shot tagging, clip editing, exports, graphics | Any recent Mac, Windows or Linux computer (video exports are faster with a graphics card, but work without) |
| Disk space | 30–60 GB per 4K game (camera files, straightened video, viewing copy, caches); an external disk is fine |

Training the networks (*This computer → Networks*) needs the same GPU as processing.

## Mac (Apple Silicon or Intel)

1. Open `IBKW-Game-Center-Studio-<version>-mac-arm64.dmg` (Intel Macs: `-mac-x86_64.dmg`).
2. Drag **IBKW Game Center Studio** onto **Applications**.
3. Start it from Applications or Launchpad.

The app is not notarized by Apple, so the first start is blocked: *"Apple could not verify …"*.
Open **System Settings → Privacy & Security**, scroll down, click **Open Anyway** next to the
message about IBKW Game Center Studio, and confirm. This is needed once, and only for a downloaded
`.dmg`: an installer built on the same Mac opens without the question.

Detection uses the GPU of Apple Silicon Macs. On Intel Macs it runs on the processor and takes
much longer (*This computer* shows the estimate).

## Windows 10 / 11 (64 bit)

1. Run `IBKW-Game-Center-Studio-<version>-windows-x64.exe`. It installs for your user
   only, no administrator rights needed.
2. Options in the installer: a desktop icon, and **Add `gcs` to PATH** (for the command line).
3. Start it from the Start menu or the desktop icon.

The window uses Microsoft Edge WebView2, which Windows 10/11 already have. To play the 4K game
video (HEVC) inside the tools, Windows needs the **HEVC Video Extensions** from the Microsoft
Store; without them the editors show no picture (the exports still work, they use the bundled
ffmpeg). An NVIDIA graphics card makes detection fast; the processing module picks the right
PyTorch build automatically.

## Linux (x86_64 or arm64)

```bash
chmod +x IBKW-Game-Center-Studio-<version>-linux-x86_64.AppImage
./IBKW-Game-Center-Studio-<version>-linux-x86_64.AppImage
```

The Studio opens in Chrome / Chromium / Edge as an app window when one is installed, otherwise
in your default browser. The editors need a browser that plays HEVC video for 4K games (Chrome
on most systems with hardware decoding).

## The first start

The installer contains Python, ffmpeg and the `uv` package manager. On the first start a small
window *"Setting up the Studio"* appears and installs the Python packages the app needs (about
400 MB download, 1–3 minutes, internet required). Later starts skip this and open right away.
After an update of the Studio, the setup runs once more for the changed packages only.

Where things go:

| | Mac | Windows | Linux |
|---|---|---|---|
| App settings, game list, networks | `~/Library/Application Support/IBKW Game Center Studio` | `%APPDATA%\IBKW Game Center Studio` | `~/.config/ibkw-game-center-studio` |
| Python environment | `…/IBKW Game Center Studio/runtime` (in Application Support) | `%LOCALAPPDATA%\IBKW Game Center Studio\runtime` | `~/.local/share/ibkw-game-center-studio/runtime` |
| Videos and caches (default, changeable) | `~/Movies/IBKW Game Center Studio` | `Videos\IBKW Game Center Studio` | `~/Videos/IBKW Game Center Studio` |

If the setup fails (no internet, disk full), start the Studio again. To rebuild the environment
from scratch: Mac `"/Applications/IBKW Game Center Studio.app/Contents/MacOS/studio" --repair`,
Windows `"%LOCALAPPDATA%\Programs\IBKW Game Center Studio\python\pythonw.exe" "%LOCALAPPDATA%\Programs\IBKW Game Center Studio\app\gcs\bootstrap.py" --repair`,
Linux `./…AppImage --repair`.

## The processing module (once per computer)

Detection, identification and the ball need PyTorch and the detector libraries (1–3 GB). They
are not part of the first start, so a computer that only tags shots or makes exports stays
small. Install them in **Tools → This computer → Processing module → Install** (a few minutes),
or from the command line:

```bash
gcs install-compute
```

The networks it needs are described in [This computer](this-computer.md#networks).

## Uninstall

Mac: drag the app to the Bin. Windows: *Settings → Apps → IBKW Game Center Studio → Uninstall*.
Linux: delete the AppImage. The folders in the table above stay (your games and networks); delete
them by hand if you want everything gone. Game folders are wherever you created them and are
never deleted by the Studio.

## License

The Studio is free software under the GNU Affero General Public License v3 (`LICENSE`).
Third-party parts and their licenses: `NOTICE.md`. The IBKW name and logo are not covered by the
AGPL.
