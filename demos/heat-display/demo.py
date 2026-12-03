"""Identical visible heat animation with NumPy and Yae execution paths."""

import argparse
import ctypes as c
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import struct
import time
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DLL = ROOT / "target" / "heat-display" / "heat_display.dll"


class Display:
    def __init__(self, path):
        self.api = c.CDLL(str(path.resolve()))
        ptr, uint, tick = c.c_void_p, c.c_uint, c.c_longlong
        for name, output, arguments in [
            ("error", c.c_char_p, []),
            ("ticks", tick, []),
            ("frequency", tick, []),
            ("open", ptr, [uint, uint, c.c_int, ptr]),
            ("close", None, [ptr]),
            ("alive", c.c_int, [ptr]),
            ("title", None, [ptr, c.c_wchar_p]),
            ("monitor", c.c_wchar_p, [ptr]),
            ("refresh", tick, [ptr]),
            ("reset", c.c_int, [ptr, ptr, uint]),
            ("step", c.c_int, [ptr, uint]),
            ("upload", c.c_int, [ptr, ptr, uint]),
            ("present", uint, [ptr]),
            ("scanout", tick, [ptr, c.POINTER(uint)]),
            ("read", c.c_int, [ptr, ptr]),
            ("read_view", c.c_int, [ptr, ptr]),
        ]:
            function = getattr(self.api, f"heat_{name}")
            function.restype, function.argtypes = output, arguments
            setattr(self, name, function)
        self.hz = self.frequency()

    def check(self, result):
        if not result:
            raise RuntimeError(self.error().decode("utf-8", errors="replace"))
        return result

    @contextmanager
    def window(self, args, mode, seed, palette):
        handle = self.check(self.open(args.size, args.window, mode == "yae", palette.ctypes.data))
        try:
            title = "Yae / CUDA" if mode == "yae" else "NumPy / CPU"
            self.title(handle, f"Heat display | {title} | {args.size}² · {args.steps} steps/frame")
            if mode == "yae":
                self.check(self.reset(handle, seed.ctypes.data, seed.strides[0]))
            yield handle
        finally:
            self.close(handle)


class NumpyHeat:
    def __init__(self, seed):
        n = seed.shape[0]
        self.current = np.empty((n + 2, n + 2), dtype=np.float32)
        self.next = np.empty_like(self.current)
        self.current[1:-1, 1:-1] = seed
        self.center = np.empty_like(seed)

    def step(self, steps):
        for _ in range(steps):
            src = self.current
            # Only the four edges are needed for the periodic cross stencil.
            src[1:-1, 0] = src[1:-1, -2]
            src[1:-1, -1] = src[1:-1, 1]
            src[0, 1:-1] = src[-2, 1:-1]
            src[-1, 1:-1] = src[1, 1:-1]
            dst = self.next[1:-1, 1:-1]
            np.add(src[1:-1, :-2], src[1:-1, 2:], out=dst)
            np.add(dst, src[:-2, 1:-1], out=dst)
            np.add(dst, src[2:, 1:-1], out=dst)
            np.multiply(dst, np.float32(0.125), out=dst)
            np.multiply(src[1:-1, 1:-1], np.float32(0.5), out=self.center)
            np.add(dst, self.center, out=dst)
            self.current, self.next = self.next, self.current
        return self.current[1:-1, 1:-1]


def inputs(n):
    t = np.arange(n, dtype=np.float32)
    x = t[None, :]
    y = t[:, None]
    # Lobes give a recognizable silhouette. Thin rings and fine ripples
    # visibly decay as the same state evolves from frame to frame.
    a = np.hypot(x - n * 0.34, y - n * 0.37)
    b = np.hypot(x - n * 0.69, y - n * 0.64)
    lobes = 0.72 * np.exp(-(a / (n * 0.19)) ** 2) + 0.61 * np.exp(-(b / (n * 0.22)) ** 2)
    rings = 0.19 * (0.5 + 0.5 * np.cos(a * 0.38)) * np.exp(-(a / (n * 0.3)) ** 2)
    ripples = 0.06 * (1.0 + np.sin(x * 0.62) * np.cos(y * 0.58))
    seed = np.ascontiguousarray(np.clip(lobes + rings + ripples, 0, 1), dtype=np.float32)
    stops = np.array([
        [7, 9, 25], [34, 25, 85], [104, 44, 130],
        [214, 67, 103], [253, 148, 71], [255, 240, 174],
    ], dtype=np.float32)
    scale = np.sqrt(np.linspace(0, 1, 256)) * (len(stops) - 1)
    rgb = np.stack([np.interp(scale, np.arange(len(stops)), channel) for channel in stops.T], axis=1)
    rgba = np.column_stack((rgb, np.full(256, 255))).round().astype(np.uint8)
    return seed, np.ascontiguousarray(rgba).view(np.uint32).reshape(-1)


def prepare(display, handle, mode, simulation, steps):
    if mode == "yae":
        display.check(display.step(handle, steps))
        return None
    field = simulation.step(steps)
    done = display.ticks()
    display.check(display.upload(handle, field.ctypes.data, field.strides[0]))
    return done


def verify(display, args, seed, palette):
    images = []
    views = []
    for mode in ("numpy", "yae"):
        simulation = NumpyHeat(seed) if mode == "numpy" else None
        result = []
        with display.window(args, mode, seed, palette) as handle:
            for _ in range(3):
                prepare(display, handle, mode, simulation, args.steps)
                rgba = np.empty_like(seed, dtype=np.uint32)
                display.check(display.read(handle, rgba.ctypes.data))
                result.append(rgba)
            backbuffer = np.empty((args.window, args.window), dtype=np.uint32)
            display.check(display.read_view(handle, backbuffer.ctypes.data))
            views.append(backbuffer)
        images.append(result)
    for index, (cpu, gpu) in enumerate(zip(*images), 1):
        if not np.array_equal(cpu, gpu):
            differences = int(np.count_nonzero(cpu != gpu))
            raise RuntimeError(f"Frame {index}: {differences} mismatched RGBA pixels")
    print(f"Parity: 3 consecutive RGBA frames match exactly ({seed.size:,} pixels each).", flush=True)
    if not np.array_equal(*views) or np.all(views[0] == views[0][0, 0]):
        raise RuntimeError("Direct3D output differs or the backbuffer is blank")
    print(f"Parity: {args.window}x{args.window} Direct3D backbuffer is nonblank and matches exactly.", flush=True)
    if args.preview:
        write_preview(args.preview, views[1])


def write_preview(path, rgba):
    width = rgba.shape[0]
    raw = rgba.view(np.uint8).reshape(width, width, 4)
    pixels = b"".join(b"\0" + row.tobytes() for row in raw)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    with path.open("xb") as file:
        file.write(b"\x89PNG\r\n\x1a\n")
        file.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, width, 8, 6, 0, 0, 0)))
        file.write(chunk(b"IDAT", zlib.compress(pixels)))
        file.write(chunk(b"IEND", b""))


def summary(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"median": statistics.median(ordered), "p95": ordered[(len(ordered) * 95 + 99) // 100 - 1]}


def wait_until(display, handle, release, observe):
    while display.alive(handle):
        observe()
        remaining = (release - display.ticks()) / display.hz
        if remaining <= 0:
            return True
        time.sleep(min(0.002, remaining))
    return False


def run(display, args, mode, seed, palette):
    simulation = NumpyHeat(seed) if mode == "numpy" else None
    period = display.hz / args.fps
    to_ms = 1000 / display.hz
    rows = []
    with display.window(args, mode, seed, palette) as handle:
        pending = {}
        last_seen_id = 0
        present_id = c.c_uint()

        def observe():
            nonlocal last_seen_id
            if not pending:
                return
            scanned = display.scanout(handle, c.byref(present_id))
            observed_id = present_id.value
            if not scanned or observed_id <= last_seen_id or scanned > display.ticks():
                return
            last_seen_id = observed_id
            row = pending.get(observed_id)
            if row and row["begin_qpc"] <= scanned:
                elapsed = scanned - row["begin_qpc"]
                row.update(display_qpc=scanned, display_ms=elapsed * to_ms, within_period=elapsed <= period)
            # A subsequent ID cannot confirm an older, unobserved frame.
            while pending and next(iter(pending)) <= observed_id:
                pending.pop(next(iter(pending)))

        refresh_period = display.refresh(handle)
        monitor = display.monitor(handle)
        release = display.ticks()
        frame = 0
        while args.frames == 0 or frame < args.warmup + args.frames:
            if not wait_until(display, handle, release, observe):
                break
            begin = display.ticks()
            solved = prepare(display, handle, mode, simulation, args.steps)
            prepared = display.ticks()
            present = display.present(handle)
            if present == 0 and not display.alive(handle):
                break
            display.check(present)
            submitted = display.ticks()
            if args.frames and frame >= args.warmup:
                row = {
                    "frame": frame + 1, "present_id": present,
                    "begin_qpc": begin, "submit_qpc": submitted,
                    "display_qpc": None,
                    "prepare_ms": (prepared - begin) * to_ms,
                    "numpy_solve_ms": (solved - begin) * to_ms if solved else None,
                    "upload_color_submit_ms": (prepared - solved) * to_ms if solved else None,
                    "draw_submit_ms": (submitted - prepared) * to_ms,
                    "display_ms": None,
                    "within_period": None,
                }
                rows.append(row)
                pending[present] = row
            observe()
            frame += 1
            # If a frame overruns, show it and resume the cadence from its start.
            # Both modes execute every requested step; no skipped simulation frames.
            release += period
            if begin > release:
                release = begin + period
        if pending:
            wait_until(display, handle, display.ticks() + display.hz / 10, observe)
    observed = [row for row in rows if row["display_qpc"] is not None]
    fps = None
    if len(observed) >= 2:
        first, last = observed[0], observed[-1]
        if last["display_qpc"] > first["display_qpc"]:
            fps = (len(observed) - 1) * display.hz / (last["display_qpc"] - first["display_qpc"])
    data = {
        "mode": mode, "size": args.size, "window": args.window, "steps_per_frame": args.steps,
        "monitor": monitor, "refresh_hz": display.hz / refresh_period if refresh_period else None,
        "target_fps": args.fps, "observed_fps": fps, "submitted": len(rows),
        "requested_frames": args.frames or None,
        "interrupted": bool(args.frames and len(rows) != args.frames),
        "display_samples": len(observed), "missed_display_budget": sum(not row["within_period"] for row in observed),
        "prepare_ms": summary([row["prepare_ms"] for row in rows]),
        "numpy_solve_ms": summary([row["numpy_solve_ms"] for row in rows if row["numpy_solve_ms"] is not None]),
        "upload_color_submit_ms": summary([row["upload_color_submit_ms"] for row in rows if row["upload_color_submit_ms"] is not None]),
        "draw_submit_ms": summary([row["draw_submit_ms"] for row in rows]),
        "to_scanout_ms": summary([row["display_ms"] for row in observed]),
    }
    print(json.dumps(data, ensure_ascii=False), flush=True)
    return dict(data, frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, default=DEFAULT_DLL)
    parser.add_argument("--mode", choices=["compare", "yae", "numpy"], default="compare")
    parser.add_argument("--order", choices=["numpy-first", "yae-first"], default="numpy-first")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--window", type=int, default=720)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--frames", type=int, default=90, help="0 runs until close in a single mode")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--preview", type=Path, help="export the verified Yae Direct3D backbuffer")
    args = parser.parse_args()
    if not 32 <= args.size <= 8192 or args.size & (args.size - 1):
        parser.error("--size must be a power of two between 32 and 8192")
    if not (0 < args.fps <= 240 and 1 <= args.steps <= 1024 and args.frames >= 0 and args.warmup >= 0):
        parser.error("invalid cadence, step count or frame count")
    if args.frames == 0 and args.mode == "compare":
        parser.error("--frames 0 is available in a single mode only")
    if args.frames == 0 and args.json:
        parser.error("--json requires a finite frame count")
    if args.preview and args.mode != "compare":
        parser.error("--preview requires --mode compare")
    display = Display(args.dll)
    seed, palette = inputs(args.size)
    if args.mode == "compare":
        verify(display, args, seed, palette)
        order = ("numpy", "yae") if args.order == "numpy-first" else ("yae", "numpy")
    else:
        order = (args.mode,)
    result = [run(display, args, mode, seed, palette) for mode in order]
    if args.json:
        with args.json.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
