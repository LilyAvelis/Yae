"""Build a local content-addressed Deva overlay for one DAOFS001 snapshot."""

import argparse
import concurrent.futures
import hashlib
import mmap
import os
import sqlite3
import stat
import struct
import time
from contextlib import closing
from pathlib import Path


MEDIA = frozenset("""
.avif .bmp .cr2 .cr3 .dng .gif .heic .heif .ico .jpeg .jpg .jxl .nef .orf .png
.psd .raf .raw .svg .tif .tiff .webp
.aac .aif .aiff .alac .amr .ape .flac .m4a .mid .midi .mp3 .ogg .opus .wav .wma
.3gp .avi .flv .m2ts .m4v .mkv .mov .mp4 .mpeg .mpg .mts .ogv .ts .vob .webm .wmv
""".split()) - {".ts", ".svg"}

ALPHABET = "".join(chr(n) for a, b in (
    (0x904, 0x939), (0x960, 0x961), (0x972, 0x97f), (0x966, 0x96f)
) for n in range(a, b + 1))
UNAVAILABLE = 0x400 | 0x1000 | 0x40000 | 0x400000


def deva80(digest):
    value = int.from_bytes(digest, "big")
    encoded = [ALPHABET[0]] * 41
    for position in range(40, -1, -1):
        value, digit = divmod(value, 80)
        encoded[position] = ALPHABET[digit]
    assert value == 0
    return "".join(encoded)


def decode_deva80(text):
    if len(text) != 41:
        raise ValueError("Deva-80 requires 41 characters")
    value = 0
    for char in text:
        value = value * 80 + ALPHABET.index(char)
    return value.to_bytes(32, "big")


def candidates(data, directory_paths=None):
    if data[:8] != b"DAOFS001":
        raise ValueError("Expected DAOFS001")
    paths = []
    directory_count, = struct.unpack_from("<I", data, 8)
    offset = 12
    for directory in range(directory_count):
        parent, units = struct.unpack_from("<II", data, offset)
        offset += 8
        name = data[offset:offset + units * 2].decode("utf-16-le", "surrogatepass")
        offset += units * 2
        if parent == 0xffffffff:
            if name not in ("C:\\", "D:\\", "C:/", "D:/"):
                raise ValueError("Unexpected snapshot root")
            path = "\\\\?\\" + name.replace("/", "\\")
        else:
            if parent >= directory or invalid_name(name):
                raise ValueError("Invalid directory path in DAO snapshot")
            path = paths[parent].rstrip("\\") + "\\" + name
        paths.append(path)
        if directory_paths is not None:
            directory_paths.add(path.casefold())
        children, = struct.unpack_from("<I", data, offset)
        offset += 4
        for slot in range(children):
            sign, units = struct.unpack_from("<HI", data, offset)
            offset += 6
            child = data[offset:offset + units * 2].decode("utf-16-le", "surrogatepass")
            offset += units * 2
            dot = child.rfind(".")
            if dot > 0 and child[dot:].lower() in MEDIA:
                if invalid_name(child):
                    raise ValueError("Invalid media path in DAO snapshot")
                yield directory, slot, sign, path.rstrip("\\") + "\\" + child
    if offset != len(data):
        raise ValueError("Trailing bytes in DAO snapshot")


def invalid_name(name):
    return not name or name in (".", "..") or any(char in name for char in "\\/\0:")


def fingerprint(info):
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, str(info.st_ino)


def inspect(candidate):
    directory, slot, sign, path = candidate
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError:
        return None, "unavailable"
    if not stat.S_ISREG(info.st_mode) or info.st_file_attributes & UNAVAILABLE:
        return None, "nonlocal_or_nonfile"
    return (directory, slot, sign, os.fsencode(path), *fingerprint(info)), None


def hash_job(job):
    row, cached = job
    path, *expected = row[3:]
    try:
        if cached is not None:
            info = os.stat(os.fsdecode(path), follow_symlinks=False)
            if fingerprint(info) != tuple(expected) or info.st_file_attributes & UNAVAILABLE:
                return row, None, "changed"
            return row, cached, None
        with open(os.fsdecode(path), "rb") as source:
            if fingerprint(os.fstat(source.fileno())) != tuple(expected):
                return row, None, "changed"
            sha = hashlib.sha256()
            while chunk := source.read(1024 * 1024):
                sha.update(chunk)
            if fingerprint(os.fstat(source.fileno())) != tuple(expected):
                return row, None, "changed"
        if fingerprint(os.stat(os.fsdecode(path), follow_symlinks=False)) != tuple(expected):
            return row, None, "changed"
        return row, sha.digest(), None
    except OSError:
        return row, None, "unavailable"


def prepare(db, data, workers):
    from collections import Counter
    from itertools import islice

    errors = Counter()
    entries = iter(candidates(data))
    db.execute("drop table if exists next_candidate")
    db.execute("""create table next_candidate as
        select directory,slot,sign,path,size,mtime,ctime,volume,inode from candidate where 0""")
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        while batch := list(islice(entries, 4096)):
            rows = []
            for row, error in pool.map(inspect, batch):
                if error:
                    errors[error] += 1
                else:
                    rows.append(row)
            db.executemany("insert into next_candidate values (?,?,?,?,?,?,?,?,?)", rows)
    with db:
        db.execute("create unique index next_slot on next_candidate(directory,slot)")
        db.execute("""
            delete from candidate where not exists (
              select 1 from next_candidate n
              where n.directory=candidate.directory and n.slot=candidate.slot)
        """)
        db.execute("""
            insert into candidate select n.*, null, null from next_candidate n where 1
            on conflict(directory, slot) do update set
              sign=excluded.sign, path=excluded.path, size=excluded.size,
              mtime=excluded.mtime, ctime=excluded.ctime, volume=excluded.volume, inode=excluded.inode,
              sha=null, error=null
            where candidate.path<>excluded.path or candidate.size<>excluded.size
              or candidate.mtime<>excluded.mtime or candidate.ctime<>excluded.ctime
              or candidate.volume<>excluded.volume or candidate.inode<>excluded.inode
        """)
        db.execute("drop table next_candidate")
    count, total = db.execute("select count(*), coalesce(sum(size),0) from candidate").fetchone()
    print(f"candidates={count} logical_bytes={total} skipped={dict(errors)}", flush=True)


def index_pending(db, workers):
    db.execute("update candidate set error=null where sha is null")
    db.commit()
    # Reuse a digest only for the same file identity and metadata version.
    repeated = set(db.execute("""
        select size,mtime,ctime,volume,inode from candidate where inode<>'0'
        group by size,mtime,ctime,volume,inode having count(*)>1
    """))
    cache = {}
    for size, mtime, ctime, volume, inode, digest in db.execute("""
        select size,mtime,ctime,volume,inode,sha from candidate where sha is not null
    """):
        key = size, mtime, ctime, volume, inode
        if key in repeated:
            cache[key] = digest
    processed = total = reused = 0
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        while rows := db.execute("""
            select directory,slot,sign,path,size,mtime,ctime,volume,inode
            from candidate where sha is null and error is null order by directory,slot limit 256
        """).fetchall():
            work = [(row, cache.get(tuple(row[4:]))) for row in rows]
            for (_, was_cached), (row, digest, error) in zip(work, pool.map(hash_job, work)):
                if digest is not None:
                    db.execute("insert into blob values (?,?,?) on conflict(sha) do nothing",
                               (digest, deva80(digest), row[4]))
                    key = tuple(row[4:])
                    if key in repeated:
                        cache[key] = digest
                    if was_cached is None:
                        total += row[4]
                    else:
                        reused += row[4]
                db.execute("update candidate set sha=?,error=? where directory=? and slot=?",
                           (digest, error, row[0], row[1]))
                processed += 1
            db.commit()
            if processed % 4096 == 0 or len(rows) < 256:
                print(f"processed={processed} hashed_bytes={total} hardlink_bytes={reused} "
                      f"seconds={time.perf_counter()-start:.1f}", flush=True)
    with db:
        db.execute("delete from blob where not exists (select 1 from candidate where candidate.sha=blob.sha)")
    complete, logical = db.execute("select count(*),coalesce(sum(size),0) from candidate where sha is not null").fetchone()
    blobs, unique = db.execute("select count(*),coalesce(sum(size),0) from blob").fetchone()
    failures = db.execute("select error,count(*) from candidate where error is not null group by error").fetchall()
    print(f"indexed={complete} unique={blobs} aliases_saved={complete-blobs} "
          f"logical_bytes={logical} unique_bytes={unique} failures={failures}", flush=True)


SCHEMA = """
pragma encoding='UTF-16le';
pragma foreign_keys=on;
create table if not exists snapshot (sha blob primary key);
create table if not exists blob (sha blob primary key, deva text not null unique, size integer not null);
create table if not exists candidate (
    directory integer not null, slot integer not null, sign integer not null, path blob not null,
    size integer not null, mtime integer not null, ctime integer not null,
    volume integer not null, inode text not null, sha blob references blob(sha), error text,
    primary key(directory,slot)
);
create index if not exists candidate_sha on candidate(sha);
create index if not exists candidate_pending on candidate(directory,slot)
    where sha is null and error is null;
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inventory", action="store_true")
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--lookup")
    modes.add_argument("--dao", nargs=2, type=int, metavar=("DIRECTORY", "SLOT"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with closing(sqlite3.connect(args.database)) as db:
        db.executescript(SCHEMA)
        with args.snapshot.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
            snapshot_hash = hashlib.sha256(data).digest()
            saved = db.execute("select sha from snapshot").fetchone()
            if saved and saved[0] != snapshot_hash:
                parser.error("database belongs to a different DAO snapshot")
            if not saved:
                if args.resume or args.lookup is not None or args.dao is not None:
                    parser.error("run inventory first")
                db.execute("insert into snapshot values (?)", (snapshot_hash,))
                db.commit()
            if args.lookup is not None:
                digest = decode_deva80(args.lookup)
                for directory, slot, sign, path in db.execute(
                    "select directory,slot,sign,path from candidate where sha=?", (digest,)
                ):
                    print(directory, slot, chr(sign), os.fsdecode(path))
                return
            if args.dao is not None:
                row = db.execute("""
                    select blob.deva from candidate join blob using (sha)
                    where directory=? and slot=?
                """, args.dao).fetchone()
                if row is None:
                    parser.exit(1, "No Deva ID for this DAO entry\n")
                print(row[0])
                return
            if not args.resume:
                prepare(db, data, args.workers)
        if not args.inventory:
            index_pending(db, args.workers)


if __name__ == "__main__":
    main()
