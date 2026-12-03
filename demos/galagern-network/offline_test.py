#!/usr/bin/env python3
"""Verify the transport using a TLS origin behind a synthetic Unix provider."""

import asyncio
import json
import socketserver
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import bridge
import fetch

DOCUMENT = "https://fixture.invalid/article"
HTML = b"""<title>Fixture</title>
<link rel="stylesheet" href="/style.css">
<link rel="stylesheet" href="https://images.fixture.invalid/foreign.css">
<script src="/page.js"></script>
<p>Ready to render</p><img src="https://images.fixture.invalid/pixel.png">
"""
CSS = b"p { background: #193048; }"
IMAGE = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c02"
    "0000000b4944415478da6364f80f00010501012718e3660000000049454e44ae426082"
)


class Fixture(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path, tls):
        super().__init__(str(path), Handler)
        self.tls = tls
        self.paths = []
        self.slow = threading.Event()

    def start(self):
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            connect = self.rfile.readline(512).split()
            assert connect[0] == b"CONNECT"
            assert connect[1] in (b"fixture.invalid:443", b"images.fixture.invalid:443")
            self.rfile.readline(512)
            assert self.rfile.readline(512) == b"\r\n"
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            with self.server.tls.wrap_socket(self.request, server_side=True) as tls:
                tls.settimeout(3)
                reader = tls.makefile("rb")
                _, path, _ = reader.readline(512).split()
                while (line := reader.readline(512)) not in (b"", b"\r\n"):
                    pass
                if not line:
                    return
                self.server.paths.append(path)
                if path == b"/slow":
                    self.server.slow.set()
                    time.sleep(0.7)
                if path == b"/style.css":
                    mime, body = b"text/css", CSS
                elif path == b"/pixel.png":
                    mime, body = b"image/png", IMAGE
                else:
                    mime, body = b"text/html", HTML
                tls.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: "
                            + mime + b"\r\nContent-Length: " + str(len(body)).encode()
                            + b"\r\n\r\n" + body)
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
            # The checks intentionally close active transfers.
            pass


async def managed(port, config, url, kind="html", budget=4000):
    driver = "import fetch, sys; fetch.PROXY=sys.argv.pop(1); sys.exit(fetch.main())"
    deadline = time.time_ns() // 1_000_000 + budget
    return await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-c", driver, f"http://127.0.0.1:{port}", "--config",
        str(config), "--request", "7", "--generation", "11", "--deadline-ms", str(deadline),
        "--", url, kind, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def completed(child):
    try:
        body, diagnostic, status = await asyncio.wait_for(
            asyncio.gather(child.stdout.read(), child.stderr.read(), child.wait()), 5
        )
    except asyncio.TimeoutError:
        child.kill()
        await child.wait()
        raise
    finally:
        child.stdin.close()
    return status, body, diagnostic


async def run(path):
    key, cert, config, upstream = (path / name for name in ("key", "ca", "policy", "proxy"))
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
         "-subj", "/CN=fixture.invalid",
         "-addext", "subjectAltName=DNS:fixture.invalid,DNS:images.fixture.invalid",
         "-keyout", str(key), "-out", str(cert)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    config.write_text(json.dumps({
        "origins": ["https://fixture.invalid"],
        "imageOrigins": ["https://images.fixture.invalid"],
        "caFile": str(cert),
    }), encoding="utf-8")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    provider = Fixture(upstream, tls)
    provider.start()
    server = await bridge.listener({"fixture.invalid", "images.fixture.invalid"}, str(upstream), 0)
    port = server.sockets[0].getsockname()[1]
    try:
        status, reply, diagnostic = await completed(await managed(port, config, DOCUMENT, "desktop"))
        assert status == 0 and not diagnostic, (status, diagnostic)
        assert struct.unpack_from("<4sIQBH", reply) == (b"GTF1", 7, 11, 2, len(DOCUMENT))
        assert reply[19:19 + len(DOCUMENT)] == DOCUMENT.encode()
        bundle = reply[19 + len(DOCUMENT):]
        assert struct.unpack_from("<4s5I", bundle) == (b"YWD2", len(HTML), len(CSS), 1, 1, 0)
        assert HTML in bundle and CSS in bundle and IMAGE in bundle
        assert sorted(provider.paths) == [b"/article", b"/pixel.png", b"/style.css"]

        rejected = await managed(port, config, "https://elsewhere.invalid/hidden")
        status, body, diagnostic = await completed(rejected)
        assert (status, body, diagnostic) == (fetch.Code.DENIED, b"", b"galagern-fetch: denied\n")
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"CONNECT elsewhere.invalid:443 HTTP/1.1\r\n\r\n")
        await writer.drain()
        assert (await asyncio.wait_for(reader.readline(), 2)).startswith(b"HTTP/1.1 403")
        writer.close()

        status, body, _ = await completed(
            await managed(port, config, "https://fixture.invalid/slow", budget=250)
        )
        assert (status, body) == (fetch.Code.DEADLINE, b"")
        provider.slow.clear()
        child = await managed(port, config, "https://fixture.invalid/slow")
        assert await asyncio.to_thread(provider.slow.wait, 2)
        child.stdin.close()
        status, body, _ = await completed(child)
        assert (status, body) == (fetch.Code.CANCELLED, b"")

        provider.shutdown()
        provider.server_close()
        upstream.unlink()
        status, body, _ = await completed(await managed(port, config, DOCUMENT))
        assert (status, body) == (fetch.Code.UNAVAILABLE, b"")
        provider = Fixture(upstream, tls)
        provider.start()
        status, body, _ = await completed(await managed(port, config, DOCUMENT))
        assert status == 0 and body.endswith(HTML)
        print("verified TLS CONNECT document resources identity denied-origin deadline lease relay-stop relay-restart")
    finally:
        server.close()
        await server.wait_closed()
        provider.shutdown()
        provider.server_close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="galagern-offline-") as directory:
        asyncio.run(run(Path(directory)))
