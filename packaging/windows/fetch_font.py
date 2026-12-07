# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fetch Hack-Regular.ttf (v3.003, MIT / Bitstream Vera) for bundling into StasisKit.exe."""

import io
import os
import sys
import urllib.request
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

FONT_DIR = os.path.join(REPO, "packaging", "windows", "build", "fonts")
FONT_PATH = os.path.join(FONT_DIR, "Hack-Regular.ttf")
LICENSE_PATH = os.path.join(FONT_DIR, "HACK_LICENSE.md")

HACK_ZIP_URL = "https://github.com/source-foundry/Hack/releases/download/v3.003/Hack-v3.003-ttf.zip"
HACK_LICENSE_URL = "https://raw.githubusercontent.com/source-foundry/Hack/v3.003/LICENSE.md"
USER_AGENT = "StasisKit-Build/1.0"


def _download(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _verify_font(path):
    from stasiskit.gui import ttf_codepoints
    cps = ttf_codepoints(path)
    required = {ord("A"), ord("M"), 0x2500, 0x256D, 0x2580, 0x266A}
    if not required.issubset(cps):
        raise RuntimeError(f"{path} is missing expected glyphs ({required - cps})")


def main():
    os.makedirs(FONT_DIR, exist_ok=True)
    if os.path.isfile(FONT_PATH):
        _verify_font(FONT_PATH)
        print(f"using existing {FONT_PATH}")
    else:
        print(f"downloading {HACK_ZIP_URL} ...")
        raw = _download(HACK_ZIP_URL)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            member = next((n for n in zf.namelist() if n.endswith("Hack-Regular.ttf")), None)
            if member is None:
                raise RuntimeError("Hack-Regular.ttf not found in release archive")
            with open(FONT_PATH, "wb") as f:
                f.write(zf.read(member))
        _verify_font(FONT_PATH)
        print(f"wrote {FONT_PATH} ({os.path.getsize(FONT_PATH) // 1024} KB)")

    if not os.path.isfile(LICENSE_PATH):
        try:
            lic = _download(HACK_LICENSE_URL)
            with open(LICENSE_PATH, "wb") as f:
                f.write(lic)
            print(f"wrote {LICENSE_PATH}")
        except Exception as e:
            print(f"note: could not download Hack license ({e})", file=sys.stderr)


if __name__ == "__main__":
    main()
