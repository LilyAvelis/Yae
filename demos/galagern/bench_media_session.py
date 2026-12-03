"""Time actual Galagern DAO commands in one persistent CUDA-backed session."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import statistics
import subprocess
import time

from dao_media import execute_dao

COMMANDS = (
    "媒式汇",
    '媒名查 "img" 图 jpg',
    '媒名查 ".mp4" 影 mp4',
    '媒名查 "not-a-real-title-zxd"',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.database)) as db:
        expected = {command: execute_dao(db, command) for command in COMMANDS}
    with subprocess.Popen([str(args.executable.resolve()), "galagern", "通盘映",
                           str(args.snapshot), str(args.database), "作会开"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
                          creationflags=subprocess.CREATE_NO_WINDOW) as process:
        def invoke(command, resident):
            packet = json.dumps({"dao": command, "resident": resident})
            start = time.perf_counter_ns()
            process.stdin.write(packet + "\n")
            process.stdin.flush()
            response = json.loads(process.stdout.readline())
            elapsed_us = (time.perf_counter_ns() - start) / 1000
            assert response["ok"], response
            assert response["result"] == (None if resident else expected[command])
            assert response["timing"]["catalog_generation"] == 1
            return elapsed_us, response["timing"]

        try:
            _, start = invoke(COMMANDS[0], True)
            print(json.dumps({"catalog_load_us": start["catalog_load_us"]}), flush=True)
            for command in COMMANDS:
                for resident in (True, False):
                    gpu_times, wall_times = [], []
                    for i in range(60):
                        wall, timing = invoke(command, resident)
                        assert "catalog_load_us" not in timing
                        if i >= 10:
                            gpu_times.append(timing["gpu_us"])
                            wall_times.append(wall)
                    print(json.dumps({"command": command, "resident": resident,
                                      "gpu_median_us": round(statistics.median(gpu_times), 3),
                                      "wall_median_us": round(statistics.median(wall_times), 3),
                                      "wall_p95_us": round(sorted(wall_times)[47], 3)}), flush=True)
        finally:
            process.stdin.close()
        if process.wait(timeout=10):
            raise RuntimeError("Galagern session failed")


if __name__ == "__main__":
    main()
