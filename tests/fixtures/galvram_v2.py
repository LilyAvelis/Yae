"""Build the synthetic GALVRAM v2 compatibility fixture from the wire specification."""
import argparse
import hashlib
from pathlib import Path
import struct
import zlib


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def layout(dimensions, layers):
    header = words(len(dimensions), len(layers))
    shape = words(*dimensions).ljust(32, b"\0")
    planes = b"".join(words(ord(role), kind) for role, kind in layers)
    return header + shape + planes.ljust(64, b"\0")


def node(serial, parent, ticket, owner, cursor, label, dims=(), planes=(),
         data=b"", readers=(), edges=()):
    label = label.encode("utf-8")
    fields = words(serial, parent, ticket, owner, 1, cursor, len(label), len(data))
    return (fields + layout(dims, planes) + words(*readers).ljust(64, b"\0")
            + words(*edges).ljust(1024, b"\0") + label.ljust(64, b"\0")
            + data.ljust(4096, b"\0"))


def package(name):
    code = bytes([1, 5])  # Bytecode v1, EXIT
    return (words(len(name)) + layout([len(code)], [("码", 1)])
            + name.ljust(32, b"\0") + code.ljust(256, b"\0"))


def fixture():
    # Fixed public seed words, owner 1, reader 2 and sequential tickets.
    nodes = [
        node(1, 0, 0, 0, 1, "根", edges=[1]),
        node(2, 0, 0, 1, 8, "directory", readers=[2], edges=range(2, 10)),
        node(3, 1, 0, 1, 0, "atlas", [1] * 8, list(zip("abcde", range(1, 6))),
             bytes(range(15)), readers=[2]),
    ]
    for rank in range(1, 8):
        nodes.append(node(rank + 3, 1, rank, 1, 0, f"rank{rank}", [1] * rank,
                          [("x", 1)], bytes([rank])))
    fs = words(1, 2, 3, 4, 11) + b"".join(nodes).ljust(128 * 5384, b"\0")
    programs = words(2) + (package(b"writer") + package(b"reader")).ljust(8 * 396, b"\0")
    payload = fs + programs
    return b"GALVRAM\0" + words(2, zlib.crc32(payload)) + payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="create a new file at this path")
    args = parser.parse_args()
    image = fixture()
    if args.output:
        with args.output.open("xb") as target:
            target.write(image)
    else:
        expected = Path(__file__).with_name("galvram-v2.gal").read_bytes()
        if image != expected:
            raise SystemExit("fixture differs")
    print(hashlib.sha256(image).hexdigest())
