"""Exercise the local JavaScript browser path and export verified GPU frames."""

import argparse
import json
import struct
import subprocess
from pathlib import Path

from verify_css import (
    Browser, CSS_INFO, FIXTURES, FRAME, HEIGHT, LOAD_CSS, OK, PING, QUIT, REJECTED, WIDTH,
    percentiles, pixel, png, timed,
)

LOAD_JS, CLICK, TICK, JS_INFO, POINTER = 11, 12, 13, 14, 15
INVALID = 1
INFO_FIELDS = (
    "timestamp_ms", "frame_pending", "js_alive", "geometry_batches",
    "patch_ranges", "patch_h2d_bytes", "scene_replacements", "mapped_elements",
)


def click(browser, name, status=OK):
    browser.request(CLICK, name.encode("utf-8"), status=status)


def pointer(browser, x=72, y=319, status=OK):
    browser.request(POINTER, struct.pack("<II", x, y), status=status)


def tick(browser, t, status=OK):
    browser.request(TICK, struct.pack("<I", t), status=status)


def info(browser):
    words = struct.unpack("<8I", browser.request(JS_INFO, reply_bytes=32))
    return dict(zip(INFO_FIELDS, words))


def scene(browser):
    width, height, commands, vram = struct.unpack("<4I", browser.request(CSS_INFO))
    assert width == WIDTH and height >= HEIGHT
    return {"scroll_height_px": height, "paint_commands": commands, "vram_bytes": vram}


def verify_motion(browser, html, out):
    browser.request(LOAD_CSS, html)
    static = browser.request(FRAME)
    browser.request(LOAD_JS, html)
    stats = scene(browser) | info(browser)
    initial = browser.request(FRAME)
    assert max(abs(a - b) for a, b in zip(static, initial)) <= 1
    pointer(browser)
    assert browser.request(FRAME) == initial
    tick(browser, 200)
    middle = browser.request(FRAME)
    tick(browser, 400)
    final = browser.request(FRAME)
    tick(browser, 725)
    assert browser.request(FRAME) == final
    tick(browser, 724, REJECTED)
    tick(browser, 0xffffffff, INVALID)
    pointer(browser, WIDTH, 301, INVALID)
    assert info(browser)["geometry_batches"] == 0
    assert initial != middle and middle != final

    background = bytes.fromhex("dee9e4ff")
    assert pixel(initial, 100, 234) == bytes.fromhex("26726bff")
    assert pixel(middle, 100, 234) == background
    assert pixel(final, 145, 234) == background
    assert pixel(final, 345, 234) == bytes.fromhex("e9eee9ff")
    # The moved region includes text as well as solid paint. Blend the
    # already-composed initial card once with the uniform stage background.
    for y in range(160, 225):
        for x in range(83, 264):
            source = pixel(initial, x, y)
            expected = [round(source[c] * 0.75 + background[c] * 0.25) for c in range(3)]
            actual = pixel(middle, x + 48, y)
            assert all(abs(expected[c] - actual[c]) <= 1 for c in range(3)), (x, y, expected, actual)
    for tag, frame in [("start", initial), ("middle", middle), ("end", final)]:
        png(out / f"js-motion-{tag}.png", frame)
    png(out / "js-motion-css-baseline.png", static)
    return stats


def box(rgba, color):
    indices = []
    start = rgba.find(color)
    while start >= 0:
        if start % 4 == 0:
            indices.append(start // 4)
        start = rgba.find(color, start + 1)
    assert indices
    xs = [i % WIDTH for i in indices]
    ys = [i // WIDTH for i in indices]
    return [min(xs), min(ys), max(xs) + 1, max(ys) + 1]


def verify_dom(browser, html, out):
    browser.request(LOAD_CSS, html)
    static = browser.request(FRAME)
    browser.request(LOAD_JS, html)
    stats = scene(browser) | info(browser)
    before = browser.request(FRAME)
    assert before == static
    click(browser, "expand")
    assert info(browser)["frame_pending"] == 1
    assert browser.request(FRAME) == before
    tick(browser, 16)
    after = browser.request(FRAME)
    changed = scene(browser) | info(browser)
    assert changed["frame_pending"] == 0 and changed["geometry_batches"] == 1
    assert changed["scene_replacements"] == 0
    assert changed["patch_ranges"] > 0 and changed["patch_h2d_bytes"] > 0
    before_box = box(before, bytes.fromhex("983d4dff"))
    after_box = box(after, bytes.fromhex("983d4dff"))
    assert after_box[1] > before_box[1] and after_box[0] == before_box[0]
    expected = html.decode("utf-8").replace(
        'id="details" class="details"', 'id="details" class="details expanded" style="width:190px"', 1,
    ).replace(
        "Сводка с пирса.", "После вечернего обхода ветер стих. Запись перенесена в журнал наблюдений.", 1,
    ).encode("utf-8")
    browser.request(LOAD_CSS, expected)
    assert browser.request(FRAME) == after
    click(browser, "expand", REJECTED)
    png(out / "js-dom-before.png", before)
    png(out / "js-dom-after.png", after)
    png(out / "js-dom-css-baseline.png", static)
    return {"initial": stats, "updated": changed, "next_block_before": before_box, "next_block_after": after_box}


def verify_expedition(browser, html, out):
    browser.request(LOAD_JS, html)
    stats = scene(browser) | info(browser)
    station = browser.request(FRAME)
    probe = bytes.fromhex("d9ef9cff")
    sampled = bytes.fromhex("6eb6a1ff")
    assert pixel(station, 200, 257) == probe
    assert pixel(station, 1050, 324) == bytes.fromhex("518a72ff")

    pointer(browser, 647, 450)  # Select the trench through the map controls.
    tick(browser, 16)
    selected = browser.request(FRAME)
    assert pixel(selected, 653, 318) == probe
    assert pixel(selected, 1050, 324) == bytes.fromhex("dce8dfff")
    pointer(browser, 230, 505)
    tick(browser, 166)
    transit = browser.request(FRAME)
    assert pixel(transit, 250, 257) == probe and pixel(transit, 123, 257) != probe

    pointer(browser, 960, 416)
    tick(browser, 176)
    redirect = browser.request(FRAME)
    assert pixel(redirect, 653, 318) == probe
    for y in range(453, 505):
        begin = 4 * (y * WIDTH + 812)
        end = begin + 4 * 320
        if redirect[begin:end] != transit[begin:end]:
            break
    else:
        raise AssertionError("The early sampling attempt did not update the notice")
    pointer(browser, 490, 505)
    assert browser.request(FRAME) == redirect  # Retarget from the current position.
    tick(browser, 656)
    assert pixel(browser.request(FRAME), 200, 257) == probe

    pointer(browser, 650, 505)
    now = 672
    tick(browser, now)
    sonar = browser.request(FRAME)
    assert pixel(sonar, 300, 218) == bytes.fromhex("6ea88bff")

    for button_x, marker_x, offset in [(175, 293, 140), (410, 477, 324), (647, 653, 500)]:
        pointer(browser, button_x, 450)
        now += 16
        tick(browser, now)
        pointer(browser, 230, 505)
        now += 1600
        tick(browser, now)
        assert pixel(browser.request(FRAME), 200 + offset, 257) == probe
        pointer(browser, 960, 416)
        now += 16
        tick(browser, now)
        assert pixel(browser.request(FRAME), marker_x, 318) == sampled

    complete = browser.request(FRAME)
    for x in (293, 477, 653):
        assert pixel(complete, x, 318) == sampled
    assert pixel(complete, 1060, 646) == bytes.fromhex("eef3eaff")
    pointer(browser, 960, 416)
    tick(browser, now + 16)
    # A duplicate sample may change the notice, but cannot append a row.
    assert browser.request(FRAME)[560 * WIDTH * 4:] == complete[560 * WIDTH * 4:]
    pointer(browser, 1100, 600)
    tick(browser, now + 32)
    assert pixel(browser.request(FRAME), 1060, 646) == bytes.fromhex("eaf0ebff")
    pointer(browser, 1100, 600)
    tick(browser, now + 48)
    assert browser.request(FRAME)[560 * WIDTH * 4:] == complete[560 * WIDTH * 4:]
    updated = scene(browser) | info(browser)
    assert updated["js_alive"] == 1 and updated["frame_pending"] == 0
    assert updated["geometry_batches"] > 0 and updated["patch_h2d_bytes"] > 0
    assert updated["scene_replacements"] == 0
    for name, frame in [("station", station), ("transit", transit), ("sonar", sonar), ("journal", complete)]:
        png(out / f"js-expedition-{name}.png", frame)
    return {"initial": stats, "updated": updated, "verified_samples": 3}


def verify_sandbox(browser, motion):
    guard = b"""<p>Local</p><script>
        if ([typeof fetch, typeof require, typeof process, typeof WebSocket,
             typeof XMLHttpRequest, typeof SharedArrayBuffer, typeof Atomics].some(t => t !== 'undefined'))
            throw new Error('unexpected host API');
        if (document.getElementById('play') !== null) throw new Error('previous document');
    </script>"""
    browser.request(LOAD_JS, guard)
    browser.request(LOAD_JS, b"<script>new Uint8Array(32 * 1024 * 1024)</script>", status=REJECTED)
    browser.request(FRAME, status=REJECTED)
    _, timeout = timed(lambda: browser.request(
        LOAD_JS, b"<script>let n = 0; for (let i=0;i<1000000000;++i) n+=Math.sin(i);</script>",
        status=REJECTED,
    ))
    browser.request(FRAME, status=REJECTED)
    browser.request(PING)
    browser.request(LOAD_JS, b"""<button id='fault'>Test</button><p id='text'>Safe</p>
        <script>document.getElementById('fault').addEventListener('click', () => {
            document.getElementById('text').textContent = 'Pending';
            throw new Error('fixture error');
        });</script>""")
    last_good = browser.request(FRAME)
    click(browser, "fault", REJECTED)
    assert browser.request(FRAME) == last_good and info(browser)["js_alive"] == 0
    browser.request(LOAD_JS, motion)
    click(browser, "fault", REJECTED)
    click(browser, "play")
    browser.request(PING)
    return {"heap_limit": "passed", "turn_timeout_ms_observed": round(timeout, 3),
            "last_good_frame_after_error": "passed", "state_reset_on_load": "passed"}


def durations(values):
    return percentiles(values) | {
        "samples": len(values),
        "within_144hz": sum(x <= 1000 / 144 for x in values) / len(values),
        "within_240hz": sum(x <= 1000 / 240 for x in values) / len(values),
    }


def benchmark(browser, motion, dom):
    def load(op):
        return {
            name: durations([timed(lambda: browser.request(op, html))[1] for _ in range(12)][3:])
            for name, html in [("motion", motion), ("dom", dom)]
        }

    css_baseline = load(LOAD_CSS)
    js_load = load(LOAD_JS)
    starts = []
    for _ in range(34):
        browser.request(LOAD_JS, motion)
        t0 = timed(lambda: pointer(browser))[1]
        t1 = timed(lambda: tick(browser, 16))[1]
        starts.append(t0 + t1)
    browser.request(LOAD_JS, motion)
    pointer(browser)
    ticks = [timed(lambda: tick(browser, t * 10))[1] for t in range(34)][3:]
    mutations = []
    for _ in range(34):
        browser.request(LOAD_JS, dom)
        t0 = timed(lambda: click(browser, "expand"))[1]
        t1 = timed(lambda: tick(browser, 16))[1]
        mutations.append(t0 + t1)
    return {
        "static_css_load_to_resident_rgba_ms": css_baseline,
        "load_to_resident_rgba_ms": js_load,
        "pointer_plus_first_motion_tick_ms": durations(starts[3:]),
        "resident_motion_tick_ms": durations(ticks),
        "dom_click_plus_refresh_tick_ms": durations(mutations[3:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    motion = (FIXTURES / "js-motion.html").read_bytes()
    dom = (FIXTURES / "js-dom.html").read_bytes()
    expedition = (FIXTURES / "js-expedition.html").read_bytes()
    with subprocess.Popen(
        [str(args.executable.resolve()), "galagern", "--browser-api"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            browser = Browser(process)
            browser.request(PING)
            report = {
                "viewport": [WIDTH, HEIGHT],
                "motion": {"html_bytes": len(motion)} | verify_motion(browser, motion, args.output),
                "dom": {"html_bytes": len(dom)} | verify_dom(browser, dom, args.output),
                "expedition": {"html_bytes": len(expedition)} | verify_expedition(browser, expedition, args.output),
                "sandbox": verify_sandbox(browser, motion),
            }
            if not args.check_only:
                report["timings"] = benchmark(browser, motion, dom)
            browser.request(QUIT)
            assert process.wait(timeout=10) == 0
        except BaseException:
            process.kill()
            raise
    output = args.output / ("checks.json" if args.check_only else "results.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
