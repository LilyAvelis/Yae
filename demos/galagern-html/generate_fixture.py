#!/usr/bin/env python3
"""Generate a deterministic, self-contained HTML page for the Galagern benchmark."""

import argparse
import json
from pathlib import Path
from typing import TextIO


NEEDLE = "galagern-needle"
NEEDLE_INTERVAL = 257
CARDS_PER_SECTION = 64
COLORS = ("#E7EFFA", "#E1F7EE", "#F5E9FF", "#FFF1DE")
DETAILS = (
    "Links between neighboring atlas cells encode page structure and let a worker select a complete subtree.",
    "The browser uploads a page once and keeps its labels and tree in video memory while it prepares more frames.",
    "A reproducible fixture makes it possible to compare the same bytes, result count and pixels on both devices.",
    "Text length varies here so the work differs between rows even though the same markup repeats across cards.",
)


def write_intro(output: TextIO, cards: int) -> None:
    output.write(
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8"><title>Galagern HTML stress atlas</title></head>\n'
        '<body><main style="background-color:#F4F8FC">\n'
        '<section style="background-color:#D7E8FC">\n'
        '<h1 style="background-color:#B8D7FA">Galagern HTML stress atlas</h1>\n'
        f"<p>{cards:,} cards in a repeatable, nested page.</p>\n"
        "<p>The document is shared by the CPU and GPU benchmark paths.</p>\n"
        "</section>\n"
        '<section style="background-color:#E4F6EE">\n'
        "<h2>Search controls</h2>\n"
        f"<p>{NEEDLE} starts this text node. It repeats here: {NEEDLE}.</p>\n"
        f"<p>The final bytes of this text node spell {NEEDLE}</p>\n"
        "<p>Карта страницы &amp; Caf&eacute; · 日本語 · &#x1F40C;</p>\n"
        "<p><span>galagern-</span><strong>needle</strong> spans two nodes.</p>\n"
        '<p data-probe="galagern-needle">The case-sensitive near match is Galagern-needle.</p>\n'
        "</section>\n"
    )


def write_card(output: TextIO, number: int) -> None:
    summary = DETAILS[(number - 1) % len(DETAILS)]
    repetition = (" " + DETAILS[number % len(DETAILS)]) * (number % 5)
    if number % NEEDLE_INTERVAL == 0:
        # The parser must decode the hyphen before CPU and GPU can find it.
        repetition += " galagern&#45;needle"
    output.write(
        f'<article style="background-color:{COLORS[(number - 1) % len(COLORS)]}">\n'
        f"<h3>Atlas card {number:06d}</h3>\n"
        f"<p>{summary}{repetition}</p>\n"
        f"<p>Card {number:06d} shares an HTML tree with adjacent records.</p>\n"
        "<ul><li>Node links</li><li>Text and color layers</li></ul>\n"
        "</article>\n"
    )


def write_cards(output: TextIO, cards: int) -> None:
    for first in range(1, cards + 1, CARDS_PER_SECTION):
        last = min(first + CARDS_PER_SECTION - 1, cards)
        output.write(f"<section>\n<h2>Cards {first:,} through {last:,}</h2>\n")
        for number in range(first, last + 1):
            write_card(output, number)
        output.write("</section>\n")


def write_tail(output: TextIO, depth: int) -> None:
    output.write('<section style="background-color:#FFF1DE">\n<h2>Final subtree</h2>\n')
    if depth:
        output.write("<section>\n" * depth)
    output.write(f"<p>The final text node ends with {NEEDLE}</p>\n")
    if depth:
        output.write("</section>\n" * depth)
    output.write("</section>\n</main></body></html>\n")


def generate(path: Path, cards: int, depth: int) -> dict[str, int | str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        write_intro(output, cards)
        write_cards(output, cards)
        write_tail(output, depth)

    needle_nodes = 3 + cards // NEEDLE_INTERVAL
    return {
        "cards": cards,
        "extra_tail_depth": depth,
        "html_bytes": path.stat().st_size,
        "needle": NEEDLE,
        "expected_needle_text_nodes": needle_nodes,
        "expected_needle_occurrences": needle_nodes + 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cards", type=int)
    parser.add_argument("--depth", type=int, default=0, help="extra section nesting around the final text node")
    args = parser.parse_args()
    if args.cards < 1:
        parser.error("cards must be at least one")
    if args.depth < 0:
        parser.error("--depth must not be negative")
    print(json.dumps(generate(args.output, args.cards, args.depth)))


if __name__ == "__main__":
    main()
