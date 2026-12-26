# Licenses

**IBKW Game Center Studio** is free software: you can redistribute it and/or modify it under the
terms of the GNU Affero General Public License, version 3 (`LICENSE`). It comes with no warranty.

Copyright (C) 2026 the IBK Währing contributors.

Source code: https://github.com/maxmheinze/ibkwgcs

## Not covered by the AGPL

- **The IBK Währing name and logo** (`gcs/assets/logo.png`, `gcs/assets/logo_64.png`,
  `gcs/ui/web/assets/logo.png`, `gcs/assets/app_icon_mac.png`, the app icons) belong to
  Innebandyklub Währing. They are included with the club's permission so the Studio looks like
  the club's tool, and they may stay in the app, also in modified versions. **Publishing video
  or image content that shows the IBKW logo** (exported videos, graphics, screenshots) **needs
  the club's permission.** Any other use of the name or logo needs it too. Exports without the
  logo: switch the logo off in *Game settings → Export look*, or use the neutral look.

## Third-party parts shipped with the Studio

| Part | License | Where |
|---|---|---|
| League Spartan font | SIL Open Font License 1.1 | `gcs/assets/fonts/OFL.txt` |
| Bootstrap Icons | MIT | `gcs/ui/web/assets/bi/LICENSE` |
| Lens profiles from the Gyroflow database | CC0 1.0 | `gcs/assets/LENSES_LICENSE.txt` |
| OSNet network design (torchreid, Zhou et al. 2019) | MIT | `gcs/ids/osnet.py` |

## Installed or downloaded by the Studio

- Python packages from `requirements-core.txt` and `requirements-compute.txt`, each under its
  own license. Ultralytics (YOLO) is AGPL-3.0, which is why the Studio is AGPL as well.
- The installers bundle a standalone Python (python-build-standalone, PSF license), uv (MIT /
  Apache-2.0) and a static FFmpeg build (GPL). FFmpeg's source: https://ffmpeg.org.
- Network weights downloaded on first use: the YOLO detector (Ultralytics, AGPL-3.0) and, only
  for training a new identification network from scratch, OSNet weights pretrained on MSMT17
  (torchreid model zoo; the MSMT17 data set is for research use).
