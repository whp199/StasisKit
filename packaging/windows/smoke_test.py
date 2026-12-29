# SPDX-License-Identifier: AGPL-3.0-or-later
"""Smoke-test a built dist/StasisKit.exe without opening an interactive window."""

import os
import subprocess
import sys
import tempfile
import wave

from PIL import Image


def run_cmd(exe, args, env):
    proc = subprocess.run([exe, *args], env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {args}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout, proc.stderr


def main():
    exe = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join("dist", "StasisKit.exe"))
    if not os.path.isfile(exe):
        sys.exit(f"missing executable: {exe}")

    with tempfile.TemporaryDirectory(prefix="stasiskit-smoke-") as tmp:
        env = dict(os.environ)
        env["XDG_CONFIG_HOME"] = tmp
        env["XDG_CACHE_HOME"] = tmp
        env["STASISKIT_OFFLINE"] = "1"

        out, _ = run_cmd(exe, ["--version"], env)
        assert "StasisKit" in out, f"unexpected --version output: {out!r}"
        print(f"ok   --version -> {out.strip()}")

        out, _ = run_cmd(exe, ["--list"], env)
        for token in ("viewport", "abyss", "reef", "surf", "poolrooms",
                      "garden", "cards", "nails", "julia", "cathedral", "rainwindow", "voronoi",
                      "gemma", "neon", "miku", "claude", "mantle"):
            assert token in out, f"--list missing {token!r}"
        print("ok   --list (all 12 views + 4 bundled companions + mantle drone)")

        cathedral_png = os.path.join(tmp, "cathedral.png")
        run_cmd(exe, ["--snapshot", "cathedral", "--mode", "blocks",
                      "--size", "120x36", "--at", "2", "--out", cathedral_png], env)
        with Image.open(cathedral_png) as im:
            assert im.size[0] > 400 and im.size[1] > 200, f"tiny cathedral snapshot: {im.size}"
        print(f"ok   --snapshot cathedral ({os.path.getsize(cathedral_png) // 1024} KB)")

        cards_png = os.path.join(tmp, "cards.png")
        run_cmd(exe, ["--snapshot", "cards", "--mode", "ascii",
                      "--size", "120x36", "--at", "5", "--out", cards_png], env)
        with Image.open(cards_png) as im:
            assert im.size[0] > 400 and im.size[1] > 200, f"tiny cards snapshot: {im.size}"
        print(f"ok   --snapshot cards ({os.path.getsize(cards_png) // 1024} KB)")

        wav_path = os.path.join(tmp, "mix.wav")
        run_cmd(exe, ["--export-audio", wav_path, "--minutes", "0.05"], env)
        with wave.open(wav_path, "rb") as wf:
            assert wf.getnchannels() == 2 and wf.getframerate() == 48000 and wf.getnframes() > 48000
        print(f"ok   --export-audio ({os.path.getsize(wav_path) // 1024} KB WAV)")

    print(f"\nSmoke test passed: {exe} ({os.path.getsize(exe) / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
