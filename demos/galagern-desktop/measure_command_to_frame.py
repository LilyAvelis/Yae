"""Measure a DAO wave command through the frame in an already-open Unity Player."""

import argparse
import ctypes
import io
import json
import math
from pathlib import Path
import queue
import re
import statistics
import threading
import time


FRAME = re.compile(
    r"GALAGERN_FRAME_READY session=(\w+) version=(\d+) frame_ms=([\d.]+)"
)
ADDRESS = "@根木"
RESTORE = f"作图置 {ADDRESS} 24x24 高:u8,红:u8,绿:u8,蓝:u8"
TIMEOUT = 8


def qpc(query):
    ticks = ctypes.c_int64()
    if not query(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value


def exchange(pipe, command):
    with open(pipe, "r+b", buffering=0) as connection:
        connection.write((command + "\n").encode("utf-8"))
        result = json.loads(io.BufferedReader(connection).readline())
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def subscribe(pipe, inbox):
    try:
        with open(pipe, "r+b", buffering=0) as connection:
            connection.write(b"SUBSCRIBE\n")
            with io.BufferedReader(connection) as stream:
                for line in stream:
                    tick, snapshot = line.split(b"\t", 1)
                    inbox.put((int(tick), json.loads(snapshot)))
        inbox.put(RuntimeError("The publication stream closed"))
    except (OSError, ValueError) as error:
        inbox.put(error)


def publication(inbox):
    result = inbox.get(timeout=TIMEOUT)
    if isinstance(result, Exception):
        raise result
    return result


def frame(log, version):
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        position = log.tell()
        line = log.readline()
        if not line.endswith("\n"):
            log.seek(position)
            time.sleep(0.004)
            continue
        match = FRAME.search(line)
        if match and int(match[2]) == version:
            return match[1], float(match[3])
    raise TimeoutError(f"The Player did not log a completed frame for version {version}")


def cpu_wave_command(millis):
    """Create the old full-atlas command from the single-threaded CPU formula."""
    planes = [bytearray() for _ in range(4)]
    seconds = millis / 1000.0
    for index in range(24 * 24):
        x = index % 24 - 11.5
        z = index // 24 - 11.5
        radius = math.hypot(x, z)
        phase = 1.02 * radius - 2.0 * math.atan2(z, x) - 3.1 * seconds
        crest = math.cos(phase)
        ripple = math.sin(0.39 * (x + z) + 2.2 * seconds)
        envelope = min(radius / 3.0, 1.0)
        mix = 0.5 + 0.5 * math.sin(phase + 0.7) * envelope
        glow = min(max(0.7 + crest * 0.25 * envelope, 0.0), 1.0)
        values = (
            86.0 + 49.0 * crest * envelope + 23.0 * ripple,
            (113.0 - 83.0 * mix) * glow,
            (76.0 + 160.0 * mix) * glow,
            (246.0 - 24.0 * mix) * glow,
        )
        for plane, value in zip(planes, values):
            plane.append(int(value))
    return f"{RESTORE} {b''.join(planes).hex()}"


def measure(pipe, log_path, samples, mode, program):
    kernel = ctypes.windll.kernel32
    ticks_per_ms = qpc(kernel.QueryPerformanceFrequency) / 1000
    warmups = 4
    times = [317 * index for index in range(warmups + samples)]
    if mode == "cpu-upload":
        commands = [cpu_wave_command(millis) for millis in times]
    elif program:
        commands = [f"算图程 {program} {ADDRESS} {millis}" for millis in times]
    else:
        commands = [f"作图波 {ADDRESS} {millis}" for millis in times]
    inbox = queue.Queue()
    threading.Thread(target=subscribe, args=(pipe, inbox), daemon=True).start()
    _, original = publication(inbox)
    has_payload = "数据" in original
    if (mode == "shared-vram") == has_payload:
        raise RuntimeError("The measurement mode does not match the server's publication format")
    version = original["版本"]
    series = []
    player_session = None
    with log_path.open(encoding="utf-8", errors="replace") as log:
        log.seek(0, io.SEEK_END)
        try:
            for index, command in enumerate(commands):
                sent = qpc(kernel.QueryPerformanceCounter)
                reply = exchange(pipe, command)
                if not reply.get("发布") and reply.get("版本") != version + 1:
                    raise RuntimeError("Galagern rejected the measured command")
                published, snapshot = publication(inbox)
                if ("数据" in snapshot) != has_payload:
                    raise RuntimeError("The server changed its publication format")
                if snapshot["Deva"] != original["Deva"] or snapshot["版本"] != version + 1:
                    raise RuntimeError("Another update interrupted the measurement")
                version += 1
                session, render_ms = frame(log, version)
                if player_session is not None and session != player_session:
                    raise RuntimeError("The Player session changed during the measurement")
                player_session = session
                publish_ms = (published - sent) / ticks_per_ms
                if index >= warmups:
                    series.append({
                        "version": version,
                        "command_to_publish_ms": publish_ms,
                        "publish_to_frame_ms": render_ms,
                        "command_to_frame_ms": publish_ms + render_ms,
                    })
        finally:
            if has_payload and version != original["版本"]:
                current = exchange(pipe, f"查址读 {ADDRESS}")
                if current["Deva"] == original["Deva"] and current["版本"] == version:
                    exchange(pipe, f"{RESTORE} {original['数据']}")
    return player_session, series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipe", help="Name passed to the Player with -galagern-pipe")
    parser.add_argument("log", type=Path, help="File passed to the Player with -logFile")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--program", help="DAO address of a saved spiral program atlas")
    parser.add_argument(
        "--mode", choices=("gpu-wave", "cpu-upload", "shared-vram"), default="gpu-wave",
        help="Use the RAM bridge, prepared CPU frames, or the shared VRAM bridge on a test world",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.program is not None and (
        args.mode != "shared-vram"
        or not args.program.startswith("@根")
        or len(args.program) <= 2
        or any(not "\u4e00" <= sign <= "\u9fff" for sign in args.program[2:])
    ):
        parser.error("--program requires --mode shared-vram and a DAO address below @根")
    session, rows = measure(
        f"\\\\.\\pipe\\{args.pipe}", args.log, args.samples, args.mode, args.program
    )
    summary = {}
    for column in ("command_to_publish_ms", "publish_to_frame_ms", "command_to_frame_ms"):
        values = sorted(row[column] for row in rows)
        summary[column] = {
            "median": statistics.median(values),
            "p95": values[math.ceil(0.95 * len(values)) - 1],
            "max": values[-1],
        }
    print(json.dumps({
        "mode": args.mode,
        "program": args.program,
        "player_session": session,
        "summary": summary,
        "samples": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
