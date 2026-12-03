"""Prepare the actual DAO media catalog and SQLite oracle for the CUDA benchmark."""
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import statistics
import struct
import sys
import time

from dao_media import execute_dao, normalize

LIMIT = 25
KINDS = {"image": 1, "audio": 2, "video": 3}
QUERIES = [
    ('媒名查 "img" 图 jpg', "img", "image", "jpg"),
    ('媒名查 ".mp4" 影 mp4', ".mp4", "video", "mp4"),
    ('媒名查 "not-a-real-title-zxd"', "not-a-real-title-zxd", None, None),
]


def main():
    db_path, output_path = map(Path, sys.argv[1:])
    with closing(sqlite3.connect(db_path)) as db, output_path.open("wb") as output:
        db.execute("begin")
        media = db.execute("""
            select a.id,a.directory,a.slot,m.kind,m.format from address a join media m using(id)
            join media_alias p on p.id=a.id and p.is_primary=1
            order by p.normalized,a.directory,a.slot
        """).fetchall()
        ranks = {key: (i, KINDS[kind], fmt) for i, (key, _, _, kind, fmt) in enumerate(media)}
        dao_ranks = {(directory, slot): i for i, (_, directory, slot, _, _) in enumerate(media)}
        formats = {fmt: i for i, (fmt,) in enumerate(
            db.execute("select distinct format from media order by format"), 1)}
        pool = bytearray()
        aliases = bytearray()
        for key, alias in db.execute("select id,normalized from media_alias order by alias_id"):
            encoded = alias.encode("utf-8")
            row, kind, fmt = ranks[key]
            aliases.extend(struct.pack("<5I", len(pool), len(encoded), row, kind, formats[fmt]))
            pool.extend(encoded)
        output.write(struct.pack("<4I", len(media), len(aliases) // 20, len(pool), len(QUERIES)))
        output.write(aliases)
        output.write(pool)
        print(f"media={len(media)} alias_bytes={len(aliases)} text_bytes={len(pool)}", flush=True)
        for command, query, kind, extension in QUERIES:
            samples = []
            for iteration in range(25):
                start = time.perf_counter_ns()
                rows = execute_dao(db, command)
                elapsed = (time.perf_counter_ns() - start) / 1_000
                if iteration >= 5:
                    samples.append(elapsed)
            expected = [dao_ranks[(row["dao"]["directory"], row["dao"]["slot"])] for row in rows]
            expected += [0xffffffff] * (LIMIT - len(expected))
            needle = normalize(query).encode("utf-8")
            output.write(struct.pack("<3I", len(needle), KINDS.get(kind, 0), formats.get(extension, 0)))
            output.write(needle)
            output.write(struct.pack("<25I", *expected))
            print(json.dumps({"query": query, "results": len(rows),
                              "sqlite_median_us": round(statistics.median(samples), 3)}), flush=True)


if __name__ == "__main__":
    main()
