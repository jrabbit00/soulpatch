import pathlib, os, subprocess
os.environ.pop("PYTHONPATH", None)
from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
os.chdir(HERE)
frames = HERE / "frames"
frames.mkdir(exist_ok=True)
for f in frames.glob("*.png"):
    f.unlink()

FPS = 12
DUR = 17.0
n = int(DUR * FPS)
url = (HERE / "terminal.html").as_uri()

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1000, "height": 620}, device_scale_factor=1)
    pg.goto(url)
    pg.wait_for_timeout(400)
    for i in range(n):
        pg.evaluate("(t) => window.seek(t)", i / FPS)
        pg.screenshot(path=str(frames / f"f{i:04d}.png"))
    b.close()
print("frames", n)
