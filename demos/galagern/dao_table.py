"""Benchmark SQLite and generate identical jobs for dao_table.cu."""

import array
import csv
import sqlite3
import statistics
import struct
import sys
import time
from contextlib import closing
from pathlib import Path


def main():
    snapshot, output = map(Path, sys.argv[1:])
    with snapshot.open(newline="") as source:
        files = array.array("I", (int(row[2]) for row in csv.reader(source)))
    assert files.itemsize == 4 and sys.byteorder == "little"
    jobs = []
    for size in sorted({min(1024, len(files)), min(65536, len(files)), len(files)}):
        first = {}
        counts = {}
        for row, value in enumerate(files[:size]):
            first.setdefault(value, row)
            counts[value] = counts.get(value, 0) + 1
        needles = [max(counts, key=counts.get), max(first, key=first.get), max(first) + 1]
        jobs.extend((size, key, first.get(key, 2**32 - 1), counts.get(key, 0)) for key in dict.fromkeys(needles))
    with output.open("wb") as target:
        target.write(struct.pack("<I", len(files)))
        files.tofile(target)
        target.write(struct.pack("<I", len(jobs)))
        for job in jobs:
            target.write(struct.pack("<4I", *job))

    print(f"SQLite {sqlite3.sqlite_version}", flush=True)
    for size in sorted({job[0] for job in jobs}):
        with closing(sqlite3.connect(":memory:", isolation_level=None)) as connection:
            connection.execute("create table dao(id integer primary key, files integer not null)")
            connection.execute("begin")
            connection.executemany("insert into dao values (?, ?)", enumerate(files[:size]))
            connection.execute("commit")
            start = time.perf_counter()
            connection.execute("create index dao_files on dao(files)")
            print(f"{size} index_build_ms={(time.perf_counter() - start) * 1000:.3f}", flush=True)
            for _, needle, first, count in (job for job in jobs if job[0] == size):
                for operation, expected in (("first", first), ("count", count)):
                    for clause, mode in (("not indexed", "scan"), ("indexed by dao_files", "index")):
                        tail = "order by id limit 1" if operation == "first" else ""
                        select = "id" if operation == "first" else "count(*)"
                        sql = f"select {select} from dao {clause} where files = ? {tail}"
                        times = []
                        for iteration in range(44):
                            start = time.perf_counter_ns()
                            row = connection.execute(sql, (needle,)).fetchone()
                            elapsed = (time.perf_counter_ns() - start) / 1000
                            assert (2**32 - 1 if row is None else row[0]) == expected
                            if iteration >= 5:
                                times.append(elapsed)
                        print(f"{size} {needle} {operation} {mode} result={expected} us={statistics.median(times):.3f}", flush=True)


if __name__ == "__main__":
    main()
