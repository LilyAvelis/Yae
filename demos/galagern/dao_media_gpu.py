"""Resident CUDA worker for Galagern's media DAO branch."""

import array
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import os
import struct
import subprocess
import time

from dao_media import normalize

KINDS = {"image": 1, "audio": 2, "video": 3}
MISSING = 0xffffffff
PROTOCOL = b"YMD1"
REQUEST_TIMEOUT = 30
EXIT_TIMEOUT = 2


class MediaGpu:
    def __init__(self, db):
        self.db = db
        self.worker = None
        self.io = None
        self.version = None
        self.generation = 0
        self.timing = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop_worker()

    def stop_worker(self, abort=False):
        worker, io = self.worker, self.io
        self.worker = self.io = self.version = None
        if worker is None:
            return
        try:
            if not abort:
                try:
                    worker.stdin.close()
                    worker.wait(timeout=EXIT_TIMEOUT)
                except (OSError, subprocess.TimeoutExpired):
                    abort = True
            if abort and worker.poll() is None:
                worker.kill()
                worker.wait(timeout=EXIT_TIMEOUT)
        finally:
            io.shutdown(wait=worker.poll() is not None, cancel_futures=True)
            if worker.poll() is not None:
                for pipe in (worker.stdin, worker.stdout):
                    try:
                        pipe.close()
                    except OSError:
                        pass

    def exchange(self, packets, count, handshake=False):
        worker = self.worker

        def transact():
            if handshake and worker.stdout.read(len(PROTOCOL)) != PROTOCOL:
                raise ValueError("Incompatible Galagern media protocol")
            for packet in packets:
                worker.stdin.write(packet)
            worker.stdin.flush()
            data = worker.stdout.read(8 + 4 * count)
            if len(data) != 8 + 4 * count:
                raise ValueError("Galagern CUDA media worker closed without a complete result")
            values = struct.unpack(f"<d{count}I", data)
            return values[0], values[1:]

        future = self.io.submit(transact)
        try:
            return future.result(timeout=REQUEST_TIMEOUT)
        except (OSError, ValueError, FutureTimeout) as error:
            self.stop_worker(abort=True)
            if isinstance(error, FutureTimeout):
                raise ValueError("Galagern CUDA media worker exceeded its deadline") from error
            raise ValueError(f"Galagern CUDA media worker failed: {error}") from error

    def prepare(self):
        version = self.db.execute("pragma data_version").fetchone()[0]
        if version == self.version:
            return None
        started = time.perf_counter_ns()
        self.db.execute("begin")
        try:
            rows = self.db.execute("""
                select a.id,a.deva,a.directory,a.slot,a.sign,p.name,m.kind,m.format
                from address a join media m using(id)
                join media_alias p on p.id=a.id and p.is_primary=1
                order by p.normalized,a.directory,a.slot
            """).fetchall()
            if not rows:
                raise ValueError("The media catalog is empty. Initialize it with 媒库建.")
            groups = sorted({(row[6],row[7]) for row in rows})
            formats = {fmt: i for i, fmt in enumerate(sorted({row[7] for row in rows}), 1)}
            group_ids = {name: i for i, name in enumerate(groups)}
            ranks = {row[0]: (i, KINDS[row[6]], formats[row[7]]) for i, row in enumerate(rows)}
            column = array.array("I", (group_ids[(row[6],row[7])] for row in rows))
            text = bytearray()
            aliases = array.array("I")
            for key, name in self.db.execute("select id,normalized from media_alias order by alias_id"):
                encoded = name.encode("utf-8")
                aliases.extend((len(text),len(encoded),*ranks[key]))
                text.extend(encoded)
        finally:
            self.db.rollback()
        handshake = self.worker is None
        if handshake:
            self.worker = subprocess.Popen(
                [os.environ["YAE_MEDIA_GPU_EXECUTABLE"], "galagern", "作媒服"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW)
            self.io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yae-media")
        header = struct.pack("<B4I", 0, len(rows), len(aliases)//5, len(text), len(groups))
        self.exchange((header, aliases, text, column), 0, handshake=handshake)
        self.rows, self.groups, self.formats = rows, groups, formats
        self.version = version
        self.generation += 1
        return (time.perf_counter_ns() - started) / 1000

    def request(self, packet, count, load_us):
        start = time.perf_counter_ns()
        device_us, values = self.exchange((packet,), count)
        self.timing = {"gpu_us": device_us, "worker_us": (time.perf_counter_ns() - start) / 1000,
                       "catalog_generation": self.generation}
        if load_us is not None:
            self.timing["catalog_load_us"] = load_us
        return values

    def search(self, query, kind, extension, resident=False):
        query = normalize(query.strip())
        if not query or "\0" in query:
            raise ValueError("Enter a non-empty alias query")
        needle = query.encode("utf-8")
        if len(needle) > 1_000_000:
            raise ValueError("Search term is too long")
        load_us = self.prepare()
        fmt = 0 if extension is None else self.formats.get(extension.lower().lstrip("."), MISSING)
        ids = self.request(struct.pack("<B3I",3 if resident else 1,len(needle),KINDS.get(kind,0),fmt)
                           + needle,0 if resident else 25,load_us)
        if resident:
            return None
        return [{"deva": deva, "dao": {"directory": directory, "slot": slot, "sign": chr(sign)},
                 "title": title, "kind": category, "format": ext}
                for _,deva,directory,slot,sign,title,category,ext in
                (self.rows[index] for index in ids if index != MISSING)]

    def stats(self, resident=False):
        load_us = self.prepare()
        counts = self.request(b"\x04" if resident else b"\x02",
                              0 if resident else len(self.groups),load_us)
        if resident:
            return None
        rows = [{"kind": kind, "format": fmt, "count": count}
                for (kind,fmt),count in zip(self.groups,counts)]
        return sorted(rows, key=lambda row: (row["kind"],-row["count"],row["format"]))
