"""Assign stable, random Deva-80 aliases to media names in a DAO snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
import secrets
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from collections import Counter

from dao_deva import candidates, decode_deva80, deva80, fingerprint
from dao_file_id import file_identity, locate, move_bound
import dao_media
from dao_media_gpu import MediaGpu


SCHEMA = """
pragma encoding='UTF-16le';
pragma journal_mode=wal;
pragma foreign_keys=on;
create table if not exists snapshot (identity text primary key);
create table if not exists address (
    directory integer not null, slot integer not null, sign integer not null, path blob not null,
    id blob not null unique, deva text not null unique,
    primary key(directory,slot)
) without rowid;
create table if not exists native_file (
    id blob primary key references address(id), volume text not null,
    file_id blob not null check(length(file_id)=16), path blob not null,
    status integer not null default 0
) without rowid;
create index if not exists native_identity on native_file(volume,file_id);
"""


def identity(info):
    return ":".join(map(str, fingerprint(info)))


def build(db, source, expected):
    if db.execute("select 1 from snapshot").fetchone() is not None:
        return False
    with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as snapshot:
        directories = set()
        entries = list(candidates(snapshot, directories))
    if identity(os.fstat(source.fileno())) != expected:
        raise ValueError("DAO snapshot changed while it was being read")

    def rows():
        for directory, slot, sign, path in entries:
            if path.casefold() not in directories:
                token = secrets.token_bytes(32)
                yield directory, slot, sign, os.fsencode(path), token, deva80(token)

    with db:
        db.executemany("insert into address values (?,?,?,?,?,?)", rows())
        db.execute("insert into snapshot values (?)", (expected,))
    return True


def binding(row):
    _, _, key, path = row
    try:
        volume, file_id = file_identity(os.fsdecode(path))
    except OSError as error:
        return key, None, None, path, error.winerror
    return key, volume, file_id, path, 0


def refreshed(row):
    key, volume, file_id = row
    try:
        return key, os.fsencode(locate(volume, file_id)), 0
    except OSError as error:
        return key, None, error.winerror


def batches(db, statement, operation, write, workers, previous):
    counts = Counter()
    columns = len(previous)
    with ThreadPoolExecutor(workers) as pool:
        while rows := db.execute(statement, previous).fetchall():
            results = list(pool.map(operation, rows))
            with db:
                for row in results:
                    counts[row[-1]] += 1
                    write(db, row)
            previous = rows[-1][:columns]
    return dict(sorted(counts.items()))


def bind_files(db, workers):
    def put(conn, row):
        if row[-1] == 0:
            conn.execute("insert into native_file values (?,?,?,?,?) on conflict(id) do nothing", row)

    return batches(db, """
        select directory,slot,id,path from address where (directory,slot)>(?,?) and not exists
          (select 1 from native_file where native_file.id=address.id)
        order by directory,slot limit 1024
    """, binding, put, workers, (-1, -1))


def update_path(db, row):
    key, path, status = row
    db.execute("""
        update native_file set path=coalesce(?,path),status=?
        where id=? and (status<>? or (? is not null and path<>?))
    """, (path, status, key, status, path, path))


def sync_paths(db, workers):
    return batches(db, """
        select id,volume,file_id from native_file where id>? order by id limit 1024
    """, refreshed, update_path, workers, (b"",))


def get_bound(db, key):
    row = db.execute("""
        select a.directory,a.slot,a.sign,n.volume,n.file_id
        from address a left join native_file n using(id) where a.id=?
    """, (key,)).fetchone()
    if row is None:
        raise ValueError("Deva address not found")
    if row[4] is None:
        raise ValueError("Deva address exists but has no NTFS binding")
    return row


def find_deva(db, text):
    key = decode_deva80(text)
    directory, slot, sign, volume, file_id = get_bound(db, key)
    result = refreshed((key, volume, file_id))
    with db:
        update_path(db, result)
    if result[-1] != 0:
        raise ValueError(f"Cannot open bound NTFS file (Windows error {result[-1]})")
    return directory, slot, chr(sign), os.fsdecode(result[1])


@dataclass(frozen=True)
class MoveResult:
    path: str
    cache_updated: bool


def move_deva(db, text, destination):
    key = decode_deva80(text)
    _, _, _, volume, file_id = get_bound(db, key)
    path = move_bound(volume, file_id, destination)
    try:
        with db:
            update_path(db, (key, os.fsencode(path), 0))
    except sqlite3.Error:
        return MoveResult(path, cache_updated=False)
    return MoveResult(path, cache_updated=True)


def serve(db, gpu=None):
    for line in sys.stdin:
        try:
            request = json.loads(line)
            cache_warning = False
            timing = isinstance(request, dict) and isinstance(request.get("dao"), str)
            if gpu:
                gpu.timing = None
            if timing or isinstance(request, str):
                result = dao_media.execute_dao(db, request["dao"] if timing else request, gpu,
                                               timing and request.get("resident") is True)
            elif not isinstance(request, list) or not all(isinstance(arg, str) for arg in request):
                raise ValueError("Expected a DAO string or a filesystem argument array")
            elif len(request) == 2 and request[0] == "查物寻":
                result = find_deva(db, request[1])
            elif len(request) == 3 and request[0] == "作物迁":
                move = move_deva(db, request[1], request[2])
                result, cache_warning = move.path, not move.cache_updated
            else:
                raise ValueError("Unknown or invalid Galagern filesystem command")
            response = {"ok": True, "result": result}
            if cache_warning:
                response["warning"] = {"code": "path_cache_stale"}
            if timing and gpu and gpu.timing:
                response["timing"] = gpu.timing
        except (OSError, ValueError, OverflowError, sqlite3.Error) as error:
            response = {"ok": False, "error": str(error)}
        print(json.dumps(response), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dao", nargs=2, type=int, metavar=("DIRECTORY", "SLOT"))
    mode.add_argument("--lookup", metavar="DEVA_ID")
    mode.add_argument("--move", nargs=2, metavar=("DEVA_ID", "DESTINATION"))
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--path", metavar="CURRENT_PATH")
    mode.add_argument("--bind", action="store_true")
    mode.add_argument("--sync-paths", action="store_true")
    mode.add_argument("--dao-media", metavar="COMMAND")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    started = time.perf_counter()
    with closing(sqlite3.connect(args.database, timeout=30)) as db, args.snapshot.open("rb") as source:
        db.executescript(SCHEMA)
        expected = identity(os.fstat(source.fileno()))
        saved = db.execute("select identity from snapshot").fetchone()
        if saved is not None and saved[0] != expected:
            parser.error("database belongs to another DAO snapshot")
        if args.dao_media is not None:
            if saved is None:
                parser.error("build the address database before using the media catalog")
            try:
                with MediaGpu(db) as gpu:
                    backend = gpu if os.environ.get("YAE_MEDIA_GPU_EXECUTABLE") else None
                    result = dao_media.execute_dao(db, args.dao_media, backend)
                print(json.dumps(result, ensure_ascii=True))
            except (ValueError, OverflowError, sqlite3.Error) as error:
                parser.exit(1, f"{error}\n")
            return
        if args.serve:
            if saved is None:
                parser.error("build the address database before starting a session")
            with MediaGpu(db) as gpu:
                serve(db, gpu if os.environ.get("YAE_MEDIA_GPU_EXECUTABLE") else None)
            return
        if args.bind or args.sync_paths:
            if saved is None:
                parser.error("build the address database before binding or syncing")
            counts = bind_files(db, args.workers) if args.bind else sync_paths(db, args.workers)
            total, = db.execute("select count(*) from native_file").fetchone()
            print(f"bound={total} status_counts={counts} seconds={time.perf_counter()-started:.3f}")
            return
        if args.dao is not None:
            row = db.execute("select deva from address where directory=? and slot=?", args.dao).fetchone()
        elif args.lookup is not None:
            try:
                print(*find_deva(db, args.lookup))
            except (ValueError, OverflowError) as error:
                parser.exit(1, f"{error}\n")
            return
        elif args.move is not None:
            try:
                move = move_deva(db, *args.move)
                print(move.path)
                if not move.cache_updated:
                    print("path_cache_stale", file=sys.stderr)
            except (OSError, ValueError, OverflowError) as error:
                parser.exit(1, f"{error}\n")
            return
        elif args.path is not None:
            volume, file_id = file_identity(os.path.abspath(args.path))
            rows = db.execute("""
                select a.deva from native_file n join address a using(id)
                where n.volume=? and n.file_id=? order by a.directory,a.slot
            """, (volume, file_id)).fetchall()
            if not rows:
                parser.exit(1, "No Deva address is bound to this file\n")
            for (deva,) in rows:
                print(deva)
            return
        else:
            created = build(db, source, expected)
            count, = db.execute("select count(*) from address").fetchone()
            print(f"addresses={count} created={created} seconds={time.perf_counter()-started:.3f}")
            return
        if args.dao is not None and row:
            print(row[0])
        else:
            parser.exit(1, "Deva address not found\n")


if __name__ == "__main__":
    main()
