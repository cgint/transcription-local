"""Deterministic MP4: step the page's window.renderAt(t) at FPS, screenshot each frame (headless Chromium),
pipe PNGs to ffmpeg, mux the excerpt audio.
Usage: render_video.py DEMO_HTML AUDIO_M4A OUT_MP4 [--fps 25] [--width 1280] [--height 720] [--limit SECONDS]
Chromium: Playwright's own build if installed, else any cached build in ~/Library/Caches/ms-playwright."""
import argparse, glob, os, subprocess, sys, time

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("html"); ap.add_argument("audio"); ap.add_argument("out")
ap.add_argument("--fps", type=int, default=25); ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
ap.add_argument("--limit", type=float, default=0, help="render only the first N seconds (testing)")
a = ap.parse_args()


def launch(p):
    try:
        return p.chromium.launch()
    except Exception as e:  # browser build for this Playwright version not installed -> use any cached one
        cache = os.path.expanduser("~/Library/Caches/ms-playwright")
        cands = sorted(glob.glob(cache + "/chromium_headless_shell-*/*/chrome-headless-shell"))
        cands += sorted(glob.glob(cache + "/chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium"))
        if not cands:
            sys.exit(f"no Chromium found ({e}); run: uv run playwright install chromium-headless-shell")
        exe = [c for c in cands if "headless_shell" in c][-1:] or cands[-1:]
        print("using cached Chromium:", exe[0])
        return p.chromium.launch(executable_path=exe[0])


with sync_playwright() as p:
    b = launch(p)
    pg = b.new_page(viewport={"width": a.width, "height": a.height})
    pg.goto("file://" + os.path.abspath(a.html) + "?render=1")
    pg.wait_for_function("typeof window.renderAt === 'function'")
    pg.evaluate("document.fonts.ready")
    dur = pg.evaluate("window.demoInfo().dur")
    if a.limit:
        dur = min(dur, a.limit)
    n = int(round(dur * a.fps))
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", str(a.fps), "-i", "-",
                           "-i", a.audio, "-t", f"{dur:.3f}", "-map", "0:v", "-map", "1:a",
                           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(a.fps),
                           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(n):
        pg.evaluate(f"window.renderAt({i / a.fps:.4f})")
        ff.stdin.write(pg.screenshot(type="png"))
        if i % 250 == 0:
            print(f"frame {i}/{n}", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    b.close()
print(f"{a.out}: {n} frames, {dur:.1f}s, rendered in {time.time()-t0:.0f}s")
