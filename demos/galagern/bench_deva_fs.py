"""Measure Galagern Deva lookup and NTFS moves without moving catalogued files."""

import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import tempfile
import time

from dao_deva import decode_deva80, deva80
from dao_deva_addresses import SCHEMA, find_deva, get_bound, identity, move_deva
from dao_file_id import file_identity


def measure(label, action, validate, samples=101, warmup=10, **context):
    times = []
    for i in range(samples + warmup):
        start = time.perf_counter_ns()
        result = action(i)
        elapsed = (time.perf_counter_ns() - start) / 1000
        validate(i, result)
        if i >= warmup:
            times.append(elapsed)
    times.sort()
    print(json.dumps(dict(label=label, samples=samples, median_us=round(statistics.median(times), 3),
                          p95_us=round(times[(95 * samples + 99) // 100 - 1], 3), **context)), flush=True)


def register(db, snapshot, path):
    key = bytes(32)
    volume, file_id = file_identity(str(path))
    encoded = os.fsencode(str(path))
    db.executescript(SCHEMA)
    with db:
        db.execute("insert into snapshot values(?)", (identity(snapshot.stat()),))
        db.execute("insert into address values(0,0,?,?,?,?)", (0x6728, encoded, key, deva80(key)))
        db.execute("insert into native_file values(?,?,?,?,0)", (key, volume, file_id, encoded))
    return deva80(key), (volume, file_id)


def cli(executable, snapshot, database, *args):
    return subprocess.run([str(executable), "galagern", "通盘映", str(snapshot), str(database), *args],
                          check=True, capture_output=True, encoding="utf8",
                          creationflags=subprocess.CREATE_NO_WINDOW).stdout.strip()


@contextmanager
def session(executable, snapshot, database):
    with subprocess.Popen([str(executable), "galagern", "通盘映", str(snapshot), str(database), "作会开"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf8",
                          creationflags=subprocess.CREATE_NO_WINDOW) as child:
        def request(command):
            child.stdin.write(json.dumps(command) + "\n")
            child.stdin.flush()
            response = json.loads(child.stdout.readline())
            if not response["ok"]:
                raise ValueError(response["error"])
            return response["result"]
        try:
            yield request
        finally:
            child.stdin.close()
        if child.wait(timeout=10):
            raise RuntimeError("Galagern filesystem session failed")


def search(snapshot, database, executable):
    with closing(sqlite3.connect(database)) as db:
        for (volume,) in db.execute("select distinct volume from native_file"):
            rows = db.execute("""
                select a.deva,n.path from native_file n join address a using(id)
                where n.volume=? and n.status=0 order by n.file_id limit 111
            """, (volume,)).fetchall()
            drive = Path(os.fsdecode(rows[0][1])).drive[-2:].upper()
            texts = [row[0] for row in rows]
            keys = [decode_deva80(text) for text in texts]

            def existing(_, result):
                assert result is not None

            def valid_path(i, result):
                assert result[3].casefold() == os.fsdecode(rows[i][1]).casefold()

            measure("sqlite-index-only", lambda i: get_bound(db, keys[i]), existing, drive=drive)
            measure("find-warm", lambda i: find_deva(db, texts[i]), valid_path, drive=drive)
            measure("find-cli", lambda i: cli(executable, snapshot, database, "查物寻", texts[i]),
                    lambda i, value: valid_path(i, (None, None, None, value.split(" ", 3)[3])),
                    samples=15, warmup=3, drive=drive)
            with session(executable, snapshot, database) as request:
                measure("find-session", lambda i: request(["查物寻", texts[i]]), valid_path, drive=drive)


def movement(root, executable):
    with (tempfile.TemporaryDirectory(prefix="yae-deva-bench-", dir=root) as temp,
          tempfile.TemporaryDirectory(prefix="yae-deva-db-") as db_temp):
        folder = Path(temp)
        source = folder / "before" / "file.bin"
        target = folder / "after" / "file.bin"
        source.parent.mkdir()
        target.parent.mkdir()
        snapshot = folder / "snapshot.bin"
        snapshot.touch()
        database = Path(db_temp) / "move.sqlite"
        for bytes_count in (4096, 64 * 1024**2):
            with source.open("wb") as output:
                output.truncate(bytes_count)
            with closing(sqlite3.connect(database)) as db:
                text, expected = register(db, snapshot, source)
                target.write_bytes(b"occupied")
                try:
                    move_deva(db, text, str(target))
                except OSError:
                    assert target.read_bytes() == b"occupied" and file_identity(str(source)) == expected
                else:
                    raise AssertionError("Existing destination was overwritten")
                target.unlink()

                def paths(i):
                    return (source, target) if i % 2 == 0 else (target, source)

                def valid(i, _):
                    old, new = paths(i)
                    assert not old.exists() and new.stat().st_size == bytes_count
                    assert file_identity(str(new)) == expected

                def plain(i):
                    old, new = paths(i)
                    return old.rename(new)

                drive = folder.drive
                measure("rename-path", plain, valid, samples=100, drive=drive, bytes=bytes_count)
                measure("move-warm", lambda i: move_deva(db, text, str(paths(i)[1])),
                        valid, samples=100, drive=drive, bytes=bytes_count)
                if bytes_count == 4096:
                    measure("move-cli", lambda i: cli(executable, snapshot, database, "作物迁", text,
                                                     str(paths(i)[1])),
                            valid, samples=14, warmup=4, drive=drive, bytes=bytes_count)
                    with session(executable, snapshot, database) as request:
                        measure("move-session", lambda i: request(["作物迁", text, str(paths(i)[1])]),
                                valid, samples=100, drive=drive, bytes=bytes_count)
                assert find_deva(db, text)[3].casefold().endswith(str(source).casefold())
                with db:
                    db.execute("delete from native_file")
                    db.execute("delete from address")
                    db.execute("delete from snapshot")
            source.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("scratch", nargs="+", type=Path)
    args = parser.parse_args()
    search(args.snapshot, args.database, args.executable.resolve())
    for root in args.scratch:
        movement(root, args.executable.resolve())


if __name__ == "__main__":
    main()
