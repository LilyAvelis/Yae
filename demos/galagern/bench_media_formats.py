"""Pack the ready Deva media format column and time the SQLite DAO baseline."""

import array
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import statistics
import struct
import sys
import time

from dao_media import execute_dao


def main():
    database, output = map(Path, sys.argv[1:])
    with closing(sqlite3.connect(database)) as db:
        db.execute("begin")
        samples = []
        for run in range(25):
            start = time.perf_counter_ns()
            results = execute_dao(db, "媒式汇")
            if run >= 5:
                samples.append((time.perf_counter_ns() - start) / 1000)
        start = time.perf_counter_ns()
        keys = {(row["kind"], row["format"]): i for i, row in enumerate(results)}
        # Vary the format IDs in the same order as the catalog, without
        # relying on the ordering of the SQLite index on (kind, format).
        column = array.array("I", (keys[row] for row in db.execute(
            "select kind,format from media order by id"
        )))
        pack_us = (time.perf_counter_ns() - start) / 1000
        assert column.itemsize == 4 and sys.byteorder == "little"
        with output.open("wb") as stream:
            stream.write(struct.pack("<II", len(column), len(keys)))
            column.tofile(stream)
            stream.write(struct.pack(f"<{len(keys)}I", *(row["count"] for row in results)))
        totals = Counter()
        for row in results:
            totals[row["kind"]] += row["count"]
        print(json.dumps({"rows": len(column), "groups": len(keys), "kinds": totals,
                          "sqlite_us": round(statistics.median(samples), 3),
                          "pack_us": round(pack_us, 3), "top": sorted(results,
                            key=lambda row: row["count"], reverse=True)[:5]}), flush=True)


if __name__ == "__main__":
    main()
