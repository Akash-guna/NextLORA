"""
Record the opening animation as the README's GIFs, one per GitHub theme (GitHub runs no JavaScript
in a README). Steps the page of make_teaser_html.py through one loop in headless Chrome, so the
GIFs show the same figure as the blog post, without its play button. Needs Chrome and ffmpeg.

    uv run --with websocket-client python report/make_readme_gif.py [--chrome <path>]

Writes report/opening-light.gif and report/opening-dark.gif.
"""

import argparse
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

REPORT = Path(__file__).resolve().parent
BACKGROUND = {"light": "#ffffff", "dark": "#0d1117"}  # GitHub's page colors
WIDTH, HEIGHT = 1000, 456  # the animation's viewBox


def record(page_url: str, theme: str, frames: Path, args) -> int:
    """One loop of the animation as PNG frames, args.delay centiseconds apart."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        chrome = subprocess.Popen(
            [args.chrome, "--headless=new", "--disable-gpu", "--remote-debugging-port=0", "--remote-allow-origins=*",
             f"--user-data-dir={profile}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port_file = Path(profile) / "DevToolsActivePort"
            deadline = time.time() + 30
            while not (port_file.exists() and port_file.read_text().strip()):
                assert time.time() < deadline, "Chrome did not start"
                time.sleep(0.1)
            port = port_file.read_text().split()[0]
            targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
            ws = websocket.create_connection(next(t for t in targets if t["type"] == "page")["webSocketDebuggerUrl"])
            sent = 0

            def call(method, **params):
                nonlocal sent
                sent += 1
                ws.send(json.dumps({"id": sent, "method": method, "params": params}))
                while (message := json.loads(ws.recv())).get("id") != sent:
                    pass
                assert "error" not in message and "exceptionDetails" not in message["result"], message
                return message["result"]

            def js(expression):
                return call("Runtime.evaluate", expression=expression, returnByValue=True)["result"].get("value")

            call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=HEIGHT, deviceScaleFactor=args.scale, mobile=False)
            call("Page.navigate", url=f"{page_url}#t=0&theme={theme}")  # #t: paused
            deadline = time.time() + 30
            while js("typeof LOOP === 'number' && document.readyState === 'complete'") is not True:
                assert time.time() < deadline, "the animation did not load"
                time.sleep(0.1)
            js(f"document.head.insertAdjacentHTML('beforeend', '<style>html,body{{margin:0!important;"
               f"background:{BACKGROUND[theme]}!important}}#play{{display:none}}</style>')")
            times = range(0, int(js("LOOP")), 10 * args.delay)
            for i, t in enumerate(times):
                js(f"clock = {t}; render();")
                shot = call("Page.captureScreenshot", format="png")["data"]
                (frames / f"{i:04d}.png").write_bytes(base64.b64decode(shot))
            return len(times)
        finally:
            chrome.terminate()
            chrome.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--chrome", default="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    parser.add_argument("--scale", type=float, default=1.6, help="pixels per CSS pixel (1.6: 1600 px wide)")
    parser.add_argument("--delay", type=int, default=7, help="centiseconds per frame")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "opening.html"
        subprocess.run([sys.executable, str(REPORT / "make_teaser_html.py"), str(page)], check=True)
        for theme in BACKGROUND:
            frames = Path(tmp) / theme
            frames.mkdir()
            n = record(page.as_uri(), theme, frames, args)
            out = REPORT / f"opening-{theme}.gif"
            # one palette for all frames and no dithering: flat colors stay flat, and the file small
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"100/{args.delay}", "-i", str(frames / "%04d.png"),
                 "-vf", "split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                 "-loop", "0", str(out)], check=True)
            print(f"{out}: {n} frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
