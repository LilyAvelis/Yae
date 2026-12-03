"""Build the local DAO FS 3D map from an anonymous topology export."""

import csv
import json
import math
import struct
import sys
import time
from pathlib import Path


def layout(snapshot):
    rows = [tuple(map(int, row)) for row in csv.reader(snapshot.open(newline=""))]
    totals = [row[2] for row in rows]
    sizes = [1] * len(rows)
    children = [[] for _ in rows]
    for node, parent, *_ in reversed(rows):
        if parent >= 0:
            assert parent < node
            totals[parent] += totals[node]
            sizes[parent] += sizes[node]
            children[parent].append(node)
    roots = [row[0] for row in rows if row[1] < 0]
    assert len(roots) == 2
    nodes = []
    for drive, root in enumerate(roots):
        origin = (-265, 265)[drive]
        pending = [(root, -1, 0, 0.0, math.tau)]
        while pending:
            node, parent, depth, left, right = pending.pop()
            angle = (left + right) / 2
            radius = depth * 35
            index = len(nodes)
            nodes.append([
                round(origin + radius * math.cos(angle), 2),
                depth * 31,
                round(radius * math.sin(angle), 2),
                parent, drive, depth, rows[node][2], totals[node], sizes[node],
            ])
            if depth >= 9:
                continue
            branches = sorted(children[node], key=lambda i: totals[i] + sizes[i], reverse=True)
            branches = [i for i in branches if totals[i] + sizes[i] >= 75][:24]
            weights = [math.sqrt(totals[i] + sizes[i]) for i in branches]
            cursor = left
            for child, weight in zip(branches, weights):
                edge = cursor + (right - left) * weight / sum(weights)
                pending.append((child, index, depth + 1, cursor, edge))
                cursor = edge
    return {"nodes": nodes, "totals": [[totals[r], sizes[r]] for r in roots]}


def main():
    start = time.perf_counter()
    directory = Path(sys.argv[1])
    template = Path(__file__).with_name("dao_tree.html").read_text(encoding="utf-8")
    result = layout(directory / "tree.csv")
    histogram = directory / "file-types.bin"
    if histogram.is_file():
        with histogram.open("rb") as data:
            count, = struct.unpack("<I", data.read(4))
            types = []
            for _ in range(count):
                width, = struct.unpack("<I", data.read(4))
                extension = data.read(width).decode("utf-8")
                c, d = struct.unpack("<QQ", data.read(16))
                types.append([extension, c, d])
            assert not data.read(1)
        assert [sum(row[i] for row in types) for i in (1, 2)] == [row[0] for row in result["totals"]]
        result["fileTypes"] = types
    target = directory / "dao-tree-3d.html"
    content = json.dumps(result).replace("<", "\\u003c")
    target.write_text(template.replace("__SNAPSHOT__", content), encoding="utf-8")
    print(json.dumps({"totals": result["totals"], "visible_nodes": len(result["nodes"]),
                      "file_type_groups": len(result.get("fileTypes", [])),
                      "page_ms": round((time.perf_counter() - start) * 1000, 2)}))


if __name__ == "__main__":
    main()
