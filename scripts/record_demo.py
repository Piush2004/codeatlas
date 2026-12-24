"""Record the README demo GIF of a running CodeAtlas server.

Needs a server with pallets/click indexed (`codeatlas serve --port 8765`), the installed Chrome, and ffmpeg.
Frames are page screenshots taken in a loop, so Playwright's own video ffmpeg is not needed.

    uv run --with playwright python scripts/record_demo.py --url http://127.0.0.1:8765 --out docs/demo.gif
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

QUESTION = "What happens when a required option is missing?"


class Recorder:
    def __init__(self, page: Page, out_dir: Path):
        self.page, self.dir, self.frames = page, out_dir, []  # frames: (path, timestamp)
        self.shift = 0.0  # seconds cut out of the timeline by squeezed waits

    def snap(self) -> None:
        path = self.dir / f"f{len(self.frames):05d}.png"
        self.page.screenshot(path=str(path))
        self.frames.append((path, time.monotonic() - self.shift))

    def hold(self, seconds: float, until: str | None = None, timeout: float = 180, squeeze: float | None = None) -> None:
        """Keep taking frames for `seconds`, or until `until` (a selector) is visible.

        With `squeeze`, a wait longer than that many seconds is played back sped up to fit it.
        """
        start = len(self.frames)
        end = time.monotonic() + (timeout if until else seconds)
        while time.monotonic() < end:
            self.snap()
            if until and self.page.locator(until).first.is_visible():
                break
        else:
            if until:
                raise TimeoutError(f"{until} not visible after {timeout}s")
        if squeeze and start > 0:
            t0, t1 = self.frames[start - 1][1], self.frames[-1][1]
            if t1 - t0 > squeeze:
                k = squeeze / (t1 - t0)
                self.frames[start:] = [(f, t0 + (t - t0) * k) for f, t in self.frames[start:]]
                self.shift += (t1 - t0) - squeeze

    def concat_file(self) -> Path:
        lines = []
        for (path, t), (_, t_next) in zip(self.frames, self.frames[1:] + [(None, self.frames[-1][1] + 1.5)], strict=True):
            lines += [f"file '{path.as_posix()}'", f"duration {max(t_next - t, 0.02):.3f}"]
        lines.append(f"file '{self.frames[-1][0].as_posix()}'")
        concat = self.dir / "frames.txt"
        concat.write_text("\n".join(lines) + "\n")
        return concat


def record(url: str, frames_dir: Path) -> Recorder:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        rec = Recorder(page, frames_dir)
        page.goto(url)
        page.wait_for_function("document.querySelectorAll('#ask-repo option').length > 0")
        page.select_option("#ask-repo", "pallets__click")
        rec.hold(1.0)
        page.click("#ask-q")
        for i in range(0, len(QUESTION), 3):
            page.type("#ask-q", QUESTION[i : i + 3])
            rec.snap()
        rec.hold(0.6)
        page.click("#ask-btn")
        rec.hold(0, until="#src-list .src", squeeze=2.5)  # the LLM wait, sped up
        rec.hold(5.0)
        page.click("#src-list .src.cited >> nth=0")
        rec.hold(3.5)
        page.click(".tabs button[data-tab=eval]")
        rec.hold(2.5)
        page.mouse.wheel(0, 260)
        rec.hold(3.0)
        browser.close()
    return rec


def to_gif(concat: Path, out: Path, fps: int, width: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH")
    filters = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat), "-vf", filters, str(out)]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--out", type=Path, default=Path("docs/demo.gif"))
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        rec = record(args.url, Path(tmp))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        to_gif(rec.concat_file(), args.out, args.fps, args.width)
        span = rec.frames[-1][1] - rec.frames[0][1]
    print(f"wrote {args.out}: {len(rec.frames)} frames over {span:.0f}s, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
