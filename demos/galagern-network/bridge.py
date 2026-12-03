#!/usr/bin/env python3
"""Relay HTTPS CONNECT to the provider's Unix socket for exact allowed hosts."""

import asyncio
import re
import sys

from fetch import Failure, configuration

MAX_CONNECTIONS = 8
HEADER_LIMIT = 4096
HEADER_TIMEOUT = 4
STREAM_TIMEOUT = 40
REQUEST = re.compile(rb"CONNECT ([a-z0-9.-]+:443) HTTP/1\.[01]")


async def prelude(reader, writer, hosts, upstream):
    head = await reader.readuntil(b"\r\n\r\n")
    request = REQUEST.fullmatch(head.split(b"\r\n", 1)[0])
    if not request or request[1] not in hosts:
        writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        return None

    relay_reader, relay_writer = await asyncio.open_unix_connection(upstream, limit=HEADER_LIMIT)
    try:
        authority = request[1]
        relay_writer.write(b"CONNECT " + authority + b" HTTP/1.1\r\nHost: "
                           + authority + b"\r\n\r\n")
        await relay_writer.drain()
        head = await relay_reader.readuntil(b"\r\n\r\n")
        status = head.split(b"\r\n", 1)[0].split(b" ", 2)
        if len(status) < 2 or status[0] not in (b"HTTP/1.0", b"HTTP/1.1") or status[1] != b"200":
            raise ConnectionError
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await writer.drain()
        return relay_reader, relay_writer
    except BaseException:
        relay_writer.close()
        raise


async def copy(source, destination):
    while True:
        block = await source.read(16384)
        if not block:
            return
        destination.write(block)
        await destination.drain()


async def relay(reader, writer, hosts, upstream):
    remote = None
    transfers = ()
    try:
        remote = await asyncio.wait_for(prelude(reader, writer, hosts, upstream), HEADER_TIMEOUT)
        if remote:
            remote_reader, remote_writer = remote
            transfers = (
                asyncio.create_task(copy(reader, remote_writer)),
                asyncio.create_task(copy(remote_reader, writer)),
            )
            await asyncio.wait(transfers, timeout=STREAM_TIMEOUT, return_when=asyncio.FIRST_COMPLETED)
    except (OSError, EOFError, ValueError, asyncio.LimitOverrunError, asyncio.TimeoutError):
        if remote is None:
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
    finally:
        for task in transfers:
            task.cancel()
        await asyncio.gather(*transfers, return_exceptions=True)
        if remote:
            remote[1].close()
        writer.close()


async def listener(hosts, upstream, port=19081):
    allowed = {f"{host}:443".encode("ascii") for host in hosts}
    active = set()

    async def accept(reader, writer):
        if len(active) >= MAX_CONNECTIONS:
            writer.close()
            return
        task = asyncio.current_task()
        active.add(task)
        try:
            await relay(reader, writer, allowed, upstream)
        finally:
            active.remove(task)

    return await asyncio.start_server(accept, "127.0.0.1", port, limit=HEADER_LIMIT,
                                      backlog=MAX_CONNECTIONS)


async def serve(hosts, upstream):
    async with await listener(hosts, upstream) as server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        documents, images, _ = configuration(sys.argv[1])
        asyncio.run(serve(documents | images, sys.argv[2]))
    except (Failure, OSError, IndexError):
        sys.exit("galagern-proxy-bridge: unavailable")
