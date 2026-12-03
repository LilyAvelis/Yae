"""Verify the isolated Galagern CSS renderer with local documents."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import time
import zlib
from pathlib import Path

HEADER = struct.Struct("<4sBBBBII")
WIDTH, HEIGHT = 1200, 820
PING, VIEW, FRAME, QUIT, LOAD_CSS, CSS_INFO = 1, 4, 5, 7, 9, 10
OK, REJECTED = 0, 2
FIXTURES = Path(__file__).with_name("fixtures")


class Browser:
    def __init__(self, process):
        self.process = process
        self.request_id = 0

    def request(self, op, data=b"", status=OK, *, reply_bytes=None):
        self.request_id += 1
        self.process.stdin.write(HEADER.pack(b"GALA", 1, op, 0, 0, self.request_id, len(data)))
        self.process.stdin.write(data)
        self.process.stdin.flush()
        header = self.process.stdout.read(HEADER.size)
        if len(header) != HEADER.size:
            raise RuntimeError(f"Browser closed before replying to operation {op}")
        size = (
            {FRAME: WIDTH * HEIGHT * 4, CSS_INFO: 16}.get(op, 0)
            if reply_bytes is None else reply_bytes
        ) if status == OK else 0
        assert HEADER.unpack(header) == (b"GALA", 1, op, status, 0, self.request_id, size), header
        body = self.process.stdout.read(size)
        assert len(body) == size
        return body

    def view(self, offset):
        self.request(VIEW, struct.pack("<I", offset))


def pixel(rgba, x, y):
    offset = 4 * (y * WIDTH + x)
    return rgba[offset:offset + 4]


def semantic_checks(browser):
    html = b"""<!doctype html><style>
    body { margin: 0; background: #e9eef2 }
    .grid { display: grid; width: 160px; height: 50px; padding: 10px;
            box-sizing: border-box; gap: 20px; grid-template-columns: repeat(2, 1fr) }
    .grid > div { background: #1762a1; height: 30px }
    .grid > #winner { background: #12845a !important }
    .clip { width: 40px; height: 30px; overflow: hidden }
    .clip div { width: 20px; height: 60px; background: #a81542 }
    .box { width: 40px; height: 40px; box-sizing: border-box;
           background: #aabbcc; border: 2px solid #123456; border-radius: 10px }
    .row { display: flex; flex-wrap: wrap; max-width: 140px; gap: 5px }
    .row div { width: 60px; height: 20px; background: #f06335 }
    .tail { height: 1000px }
    </style><div class="grid"><div id="winner" style="background: #f00"></div><div></div></div>
    <div class="clip"><div></div></div><div class="box"></div>
    <div class="row"><div></div><div></div><div></div></div><div class="tail"></div>"""
    browser.request(LOAD_CSS, html)
    rgba = browser.request(FRAME)
    checks = [
        (15, 15, "12845a"), (80, 15, "e9eef2"), (95, 15, "1762a1"),
        (10, 55, "a81542"), (0, 80, "e9eef2"), (20, 80, "123456"),
        (20, 100, "aabbcc"), (80, 125, "f06335"), (10, 150, "f06335"),
        (80, 150, "e9eef2"),
    ]
    for x, y, color in checks:
        assert pixel(rgba, x, y) == bytes.fromhex(color + "ff"), (x, y, pixel(rgba, x, y))
    browser.view(100)
    assert pixel(browser.request(FRAME), 20, 0) == pixel(rgba, 20, 100)
    for invalid in [b"\xff", b"<div>" * 70 + b"</div>" * 70, b"<i></i>" * 20_000]:
        browser.request(LOAD_CSS, html)
        browser.request(LOAD_CSS, invalid, status=REJECTED)
        browser.request(FRAME, status=REJECTED)
        browser.request(CSS_INFO, status=REJECTED)
        browser.request(PING)


def card_grid(count):
    header = """<!doctype html><style>
    body { margin:0; background:#e4edf4; color:#152d3a }
    main { padding:24px; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px }
    article { box-sizing:border-box; height:72px; border:1px solid #aebac5;
              background:#f6fafb; border-radius:10px; padding:10px }
    .mark { background:#e2f0e2 }
    </style><main>"""
    cards = [
        f'<article class="{"mark" if i % 7 == 0 else "plain"}">'
        f"<div>Gauge {i:04d}</div><div>Station 07</div></article>"
        for i in range(count)
    ]
    return (header + "".join(cards) + "</main>").encode("utf-8")


def timed(action):
    start = time.perf_counter_ns()
    value = action()
    return value, (time.perf_counter_ns() - start) / 1e6


def percentiles(values):
    values = sorted(values)
    return {f"p{q}": round(values[math.ceil(q / 100 * len(values)) - 1], 3) for q in (50, 95)}


def png(path, rgba):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    scanlines = b"".join(b"\0" + rgba[i:i + WIDTH * 4] for i in range(0, len(rgba), WIDTH * 4))
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))


def font_checks(browser, output):
    sample = (FIXTURES / "css-type.html").read_bytes()
    _, cold_css = timed(lambda: browser.request(LOAD_CSS, sample))
    png(output / "css-type.png", browser.request(FRAME))

    def paint(style):
        body = f'<body style="margin:0;font-size:32px;{style}">WiЖ'.encode("utf-8")
        browser.request(LOAD_CSS, body)
        return browser.request(FRAME)[:WIDTH * 64 * 4]

    georgia = paint("font-family:Georgia,serif")
    assert georgia == paint("font-family:'Missing family', Georgia, serif")
    assert georgia != paint("font-family:system-ui")
    assert georgia != paint("font-family:Georgia;font-weight:700")
    assert georgia != paint("font-family:Georgia;font-style:italic")
    assert georgia != b"\xff" * len(georgia)
    return cold_css


def verify_page(browser, name, html, output, export):
    loads = [timed(lambda: browser.request(LOAD_CSS, html))[1] for _ in range(12)][3:]
    width, height, commands, vram_bytes = struct.unpack("<4I", browser.request(CSS_INFO))
    assert width == WIDTH and height > HEIGHT and commands > 0
    last = height - HEIGHT
    top = browser.request(FRAME)
    step = min(75, last)
    browser.view(step)
    assert top[step * WIDTH * 4:] == browser.request(FRAME)[:(HEIGHT - step) * WIDTH * 4]
    browser.view(last)
    bottom = browser.request(FRAME)
    assert top != bottom
    browser.view(2**32 - 1)
    assert browser.request(FRAME) == bottom
    browser.view(0)
    assert browser.request(FRAME) == top
    views = [timed(lambda: browser.view(i * 83 % (last + 1)))[1] for i in range(34)][3:]
    if export:
        png(output / f"{name}.png", top)
        png(output / f"{name}-scrolled.png", bottom)
    return {
        "html_bytes": len(html),
        "document_height": height,
        "commands": commands,
        "vram_bytes": vram_bytes,
        "first_frame_ready_ms_warm_worker": percentiles(loads),
        "scroll_ready_ms": percentiles(views),
        "top_rgba_sha256": hashlib.sha256(top).hexdigest(),
        "bottom_rgba_sha256": hashlib.sha256(bottom).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter_ns()
    with subprocess.Popen(
        [str(args.executable.resolve()), "galagern", "--browser-api"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            browser = Browser(process)
            browser.request(PING)
            startup = (time.perf_counter_ns() - start) / 1e6
            first_css = font_checks(browser, args.output)
            semantic_checks(browser)
            results = {
                "viewport": [WIDTH, HEIGHT],
                "cold_worker_ready_ms_single_sample": round(startup, 3),
                "first_css_with_font_atlas_ms_single_sample": round(first_css, 3),
                "load_samples_per_page": 9,
                "scroll_samples_per_page": 31,
                "warmups_per_stage": 3,
                "fixtures": {},
            }
            for name in ("css-dashboard", "css-release"):
                results["fixtures"][name] = verify_page(
                    browser, name, (FIXTURES / f"{name}.html").read_bytes(), args.output, True,
                )
            results["fixtures"]["css-grid-3000"] = verify_page(
                browser, "css-grid-3000", card_grid(3000), args.output, False,
            )
            browser.request(QUIT)
            if process.wait(timeout=10) != 0:
                raise RuntimeError("Browser did not exit cleanly")
        except BaseException:
            process.kill()
            raise
    report = json.dumps(results, indent=2)
    (args.output / "results.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
