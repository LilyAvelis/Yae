#!/usr/bin/env python3
"""Fetch a document or its passive resources through the Galagern proxy.

Config JSON: {"origins": ["https://example.com", "https://ru.wikipedia.org"],
              "imageOrigins": ["https://thumb.wikimedia.org"]}. Run with:
    python3 fetch.py --config config.json https://example.com/path
Only HTTPS URLs on these exact origins (port 443) are permitted.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from html.parser import HTMLParser
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

MAX_BYTES = 5 * 1024 * 1024
KINDS = {
    "html": (MAX_BYTES, ("text/html", "application/xhtml+xml")),
    "stylesheet": (512 * 1024, ("text/css",)),
    "image": (2 * 1024 * 1024, ("image/jpeg", "image/png", "image/webp")),
}
TIMEOUT_SECONDS = 40
PROXY = "http://127.0.0.1:19081"
USER_AGENT = "Galagern/0.1 (https://github.com/LilyAvelis/Yae)"
MAX_DESKTOP_HTML = 4 * 1024 * 1024
MAX_DESKTOP_STYLES = 512 * 1024
MAX_DESKTOP_IMAGES = 4
MAX_ASSET_HREF = 2048
MAX_URL_BYTES = 8192


class Code(IntEnum):
    DENIED = 20
    DEADLINE = 21
    UNAVAILABLE = 22
    RESPONSE = 23
    CONFIGURATION = 24
    CANCELLED = 25


class Failure(Exception):
    def __init__(self, code):
        super().__init__(code.name.lower())
        self.code = code


class Deadline:
    def __init__(self, wall_end_ms=None):
        budget = TIMEOUT_SECONDS
        if wall_end_ms is not None:
            budget = min(budget, (wall_end_ms - time.time_ns() // 1_000_000) / 1000)
        self.end = time.monotonic() + budget

    def remaining(self):
        limit = self.end - time.monotonic()
        if limit <= 0:
            raise Failure(Code.DEADLINE)
        return limit


def parse_https(value, *, origin=False):
    if (not isinstance(value, str) or len(value) > MAX_URL_BYTES
            or any(not 33 <= ord(c) <= 126 for c in value)):
        raise ValueError("invalid URL")
    try:
        parsed = urlsplit(value)
        port = parsed.port
        hostname = parsed.hostname
    except ValueError as exc:
        raise ValueError("invalid URL") from exc
    if (parsed.scheme.lower() != "https" or not hostname or parsed.username is not None
            or parsed.password is not None or port not in (None, 443)
            or "#" in value or "\\" in value):
        raise ValueError("URL must be HTTPS on standard port without credentials or fragment")
    if origin and (parsed.path not in ("", "/") or parsed.query):
        raise ValueError("configured origin must not contain a path or query")
    # Avoid discrepancies between Python and curl URL parsers and normalize IDNs.
    try:
        host = hostname.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise ValueError("invalid hostname") from exc
    if not host or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789.-" for c in host):
        raise ValueError("invalid hostname")
    if any(not label or len(label) > 63 or label[0] == "-" or label[-1] == "-"
           for label in host.split(".")) or len(host) > 253:
        raise ValueError("invalid hostname")
    return parsed, host


def configuration(config_path):
    try:
        with open(config_path, encoding="utf-8") as source:
            config = json.load(source)

        def hosts(name, default):
            origins = config.get(name, default)
            if not isinstance(origins, list):
                raise ValueError("invalid origin list")
            return frozenset(parse_https(item, origin=True)[1] for item in origins)

        documents = hosts("origins", [config.get("origin")])
        images = hosts("imageOrigins", [])
        if not documents:
            raise ValueError("missing document origins")
        ca_file = config.get("caFile")
        if ca_file is not None and (not isinstance(ca_file, str) or not os.path.isabs(ca_file)):
            raise ValueError("invalid CA bundle path")
        return documents, images, ca_file
    except (OSError, ValueError, AttributeError) as exc:
        raise Failure(Code.CONFIGURATION) from exc


def fetch(url, kind, hosts, deadline, ca_file):
    max_bytes, content_types = KINDS[kind]
    try:
        parsed, host = parse_https(url)
    except ValueError as exc:
        raise Failure(Code.DENIED) from exc
    if host not in hosts:
        raise Failure(Code.DENIED)
    # Construct the authority ourselves so curl sees exactly the validated host.
    target = "https://" + host + (parsed.path or "/")
    if parsed.query:
        target += "?" + parsed.query
    env = {"PATH": os.defpath if "PATH" not in os.environ else os.environ["PATH"], "LC_ALL": "C"}
    with tempfile.TemporaryDirectory(prefix="galagern-fetch-") as temp_dir:
        body = Path(temp_dir) / "body"
        remaining = deadline.remaining()
        command = ["curl", "-q", "--silent", "--show-error", "--globoff",
                   "--proxy", PROXY, "--proxytunnel", "--noproxy", "", "--proto", "=https",
                   "--user-agent", USER_AGENT,
                   "--max-redirs", "0", "--connect-timeout", f"{min(10, remaining):.3f}",
                   "--max-time", f"{remaining:.3f}", "--max-filesize", str(max_bytes),
                   "--output", str(body), "--write-out", "%{http_code}\n%{content_type}"]
        if ca_file:
            command.extend(["--cacert", ca_file])
        try:
            result = subprocess.run([*command, "--", target], env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    timeout=deadline.remaining())
        except subprocess.TimeoutExpired as exc:
            raise Failure(Code.DEADLINE) from exc
        deadline.remaining()
        if result.returncode:
            if result.returncode in (60, 63):
                raise Failure(Code.RESPONSE)
            raise Failure(Code.UNAVAILABLE)
        metadata = result.stdout.decode("utf-8", "replace").split("\n", 1)
        if len(metadata) != 2 or not metadata[0].isdigit() or not 200 <= int(metadata[0]) < 300:
            raise Failure(Code.RESPONSE)
        if metadata[1].split(";", 1)[0].strip().lower() not in content_types:
            raise Failure(Code.RESPONSE)
        with body.open("rb") as source:
            data = source.read(max_bytes + 1)
        if not 1 <= len(data) <= max_bytes:
            raise Failure(Code.RESPONSE)
        return data


class DocumentAssets(HTMLParser):
    def __init__(self, base_url, document_host, image_hosts):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.document_host = document_host
        self.image_hosts = image_hosts
        self.styles = []
        self.images = []

    def handle_starttag(self, tag, attributes):
        fields = dict(attributes)
        rel = (fields.get("rel") or "").lower().split()
        if tag == "link" and "stylesheet" in rel and "alternate" not in rel:
            target, source, limit = self.styles, fields.get("href"), 4
        elif tag == "img":
            target, source, limit = self.images, fields.get("src"), MAX_DESKTOP_IMAGES
        else:
            return
        if len(target) >= limit or not isinstance(source, str) or not 1 <= len(source) <= MAX_ASSET_HREF:
            return
        try:
            absolute = urljoin(self.base_url, source)
            parsed, host = parse_https(absolute)
        except ValueError:
            return
        hosts = self.image_hosts if tag == "img" else {self.document_host}
        if host not in hosts or any(existing == source for existing, _ in target):
            return
        if tag == "img" and not parsed.path.lower().endswith((".jpg", ".jpeg", ".png")):
            return
        target.append((source, absolute))


def desktop_document(config, url, deadline):
    documents, images, ca_file = config
    html = fetch(url, "html", documents, deadline, ca_file)
    if len(html) > MAX_DESKTOP_HTML:
        raise Failure(Code.RESPONSE)
    _, host = parse_https(url)
    image_hosts = images | {host}
    parser = DocumentAssets(url, host, image_hosts)
    try:
        parser.feed(html.decode("utf-8"))
        parser.close()
    except (ValueError, AssertionError) as exc:
        raise Failure(Code.RESPONSE) from exc
    jobs = [("stylesheet", src, href) for src, href in parser.styles]
    jobs += [("image", src, href) for src, href in parser.images]

    def download(job):
        kind, src, href = job
        try:
            allowed = image_hosts if kind == "image" else {host}
            return kind, src, fetch(href, kind, allowed, deadline, ca_file)
        except (OSError, Failure):
            return kind, src, None

    styles = []
    images = []
    css_bytes = failed = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for kind, src, data in pool.map(download, jobs):
            if data is None:
                failed += 1
            elif kind == "image":
                images.append((src.encode("utf-8"), data))
            elif css_bytes + len(data) <= MAX_DESKTOP_STYLES:
                styles.append((src.encode("utf-8"), data))
                css_bytes += len(data)
            else:
                failed += 1
    deadline.remaining()
    output = bytearray(b"YWD2")
    output.extend(struct.pack("<5I", len(html), css_bytes, len(images), len(styles), failed))
    output.extend(html)
    for src, payload in styles + images:
        output.extend(struct.pack("<2I", len(src), len(payload)))
        output.extend(src)
        output.extend(payload)
    return output


class Arguments(argparse.ArgumentParser):
    def error(self, _message):
        raise Failure(Code.CONFIGURATION)


def watch_lease():
    # Managed callers keep stdin open without sending data. systemd terminates
    # the whole transient service's cgroup, including curl, when Python exits.
    try:
        os.read(sys.stdin.fileno(), 1)
    finally:
        os._exit(Code.CANCELLED)


def main():
    parser = Arguments(description=__doc__)
    parser.add_argument("--config", help="JSON file containing the allowed origins")
    parser.add_argument("--request", type=int)
    parser.add_argument("--generation", type=int)
    parser.add_argument("--deadline-ms", type=int)
    parser.add_argument("url", help="HTTPS URL on a configured origin")
    parser.add_argument("kind", nargs="?", choices=[*KINDS, "desktop"], default="html")
    try:
        args = parser.parse_args()
        managed = any(value is not None for value in (args.request, args.generation, args.deadline_ms))
        if managed and (
            args.request is None or not 1 <= args.request < 1 << 32
            or args.generation is None or not 1 <= args.generation < 1 << 64
            or args.deadline_ms is None or not 1 <= args.deadline_ms < 1 << 63
            or args.kind not in ("html", "desktop")
        ):
            raise Failure(Code.CONFIGURATION)
        deadline = Deadline(args.deadline_ms)
        deadline.remaining()
        if managed:
            threading.Thread(target=watch_lease, daemon=True).start()
        installed_policy = os.environ.get("GALAGERN_FETCH_POLICY")
        if bool(installed_policy) == bool(args.config):
            raise Failure(Code.CONFIGURATION)
        config = configuration(installed_policy or args.config)
        documents, images, ca_file = config
        if args.kind == "desktop":
            document = desktop_document(config, args.url, deadline)
        else:
            hosts = documents | images if args.kind == "image" else documents
            document = fetch(args.url, args.kind, hosts, deadline, ca_file)
        deadline.remaining()
        if managed:
            url = args.url.encode("ascii")
            kind = 2 if args.kind == "desktop" else 1
            sys.stdout.buffer.write(struct.pack("<4sIQBH", b"GTF1", args.request,
                                                args.generation, kind, len(url)))
            sys.stdout.buffer.write(url)
        sys.stdout.buffer.write(document)
        sys.stdout.buffer.flush()
    except Failure as exc:
        print(f"galagern-fetch: {exc.code.name.lower()}", file=sys.stderr)
        return exc.code
    except (OSError, ValueError):
        print("galagern-fetch: unavailable", file=sys.stderr)
        return Code.UNAVAILABLE
    return 0


if __name__ == "__main__":
    sys.exit(main())
