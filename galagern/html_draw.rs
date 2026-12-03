//! A small reading layout for the first HTML frame. Host and PTX share the
//! integer layout/raster rules so a complete frame can be compared byte for byte.

use super::atlas::{BACKGROUND, DEPTH, KIND, NO_PARENT, PARENT, TEXT_LEN, TEXT_START};

pub const WIDTH: usize = 1200;
pub const HEIGHT: usize = 820;
pub const GLYPH_WIDTH: usize = 10;
pub const GLYPH_HEIGHT: usize = 18;
pub const GLYPH_SIZE: usize = GLYPH_WIDTH * GLYPH_HEIGHT;
pub const ROW_HEIGHT: usize = 38;
pub const TOP: usize = 24;
pub const MARGIN: usize = 24;
pub const ROWS: usize = (HEIGHT - TOP * 2) / ROW_HEIGHT;
pub const COLS: usize = (WIDTH - MARGIN * 2) / GLYPH_WIDTH;
pub const ROW_WORDS: usize = 5;
const EMPTY_GLYPH: u32 = u32::MAX;
const PAGE: u32 = color(242, 245, 249);

pub struct DomView<'a> {
    pub planes: &'a [u32],
    pub stride: usize,
    pub pool: &'a [u8],
    pub lines: &'a [u32],
}

pub struct Highlights<'a> {
    pub matches: &'a [u8],
    pub root: u32,
    pub subtree_nodes: u32,
}

impl DomView<'_> {
    #[inline]
    fn cell(&self, plane: usize, node: usize) -> u32 {
        self.planes[plane * self.stride + node]
    }

    #[inline]
    pub fn layout_line(
        &self,
        line: usize,
        codepoints: &[u32],
        glyphs: &mut [u32],
        highlights: &Highlights<'_>,
    ) -> [u32; ROW_WORDS] {
        glyphs.fill(EMPTY_GLYPH);
        let Some(&node) = self.lines.get(line) else {
            return [0; ROW_WORDS];
        };
        let node = node as usize;
        let mut ancestor = self.cell(PARENT, node);
        let mut kind = 0;
        let mut background = 0;
        while ancestor != NO_PARENT && (kind == 0 || background == 0) {
            let i = ancestor as usize;
            let candidate = self.cell(KIND, i);
            if kind == 0 && matches!(candidate, 2..=6 | 8 | 9) {
                kind = candidate;
            }
            if background == 0 {
                background = self.cell(BACKGROUND, i);
            }
            ancestor = self.cell(PARENT, i);
        }

        let mut indent = self.cell(DEPTH, node).saturating_sub(2).min(7) * 12;
        if kind == 6 {
            indent += 10;
        }
        let x = MARGIN as u32 + 14 + indent;
        let scale = if kind == 2 { 2 } else { 1 };
        if background == 0 {
            background = match kind {
                2 => color(222, 235, 250),
                3 | 4 => color(235, 241, 250),
                9 => color(231, 236, 244),
                _ => color(255, 255, 255),
            };
        }
        if highlights.matches[node] != 0 {
            background = color(255, 223, 148);
        } else if highlights.root != 0
            && (node as u32).wrapping_sub(highlights.root) < highlights.subtree_nodes
        {
            background = blend(background, color(164, 200, 247), 96);
        }
        let [r, g, b, _] = background.to_le_bytes();
        let dark = u32::from(r) * 3 + u32::from(g) * 6 + u32::from(b) < 1120;
        let foreground = if dark {
            color(248, 249, 253)
        } else {
            match kind {
                2..=4 => color(20, 45, 80),
                8 => color(20, 77, 165),
                _ => color(31, 43, 62),
            }
        };
        let start = self.cell(TEXT_START, node) as usize;
        let len = self.cell(TEXT_LEN, node) as usize;
        let mut text = &self.pool[start..start + len];
        let available = (WIDTH - MARGIN - 12 - x as usize) / (GLYPH_WIDTH * scale as usize);
        let mut previous_space = kind != 9;
        for glyph in glyphs.iter_mut().take(available) {
            while let Some((c, tail)) = next_char(text) {
                text = tail;
                let space = matches!(c, 9 | 10 | 12 | 13 | 32);
                if space && previous_space && kind != 9 {
                    continue;
                }
                previous_space = space;
                let c = if space { 32 } else { c };
                *glyph = codepoints.binary_search(&c).unwrap_or(0) as u32;
                break;
            }
        }

        [x, scale, foreground, background, kind]
    }
}

// The HTML5 parser has already validated the UTF-8 pool. Each node slice starts
// and ends on a codepoint boundary.
#[inline]
fn next_char(input: &[u8]) -> Option<(u32, &[u8])> {
    let (&first, tail) = input.split_first()?;
    let first = u32::from(first);
    if first < 0x80 {
        return Some((first, tail));
    }
    let (len, mut value) = match first {
        0xC0..=0xDF => (1, first & 0x1F),
        0xE0..=0xEF => (2, first & 0x0F),
        _ => (3, first & 7),
    };
    let bytes = tail.get(..len)?;
    for &byte in bytes {
        value = (value << 6) | u32::from(byte & 0x3F);
    }
    Some((value, &tail[len..]))
}

#[inline]
pub fn pixel(x: usize, y: usize, rows: &[u32], glyphs: &[u32], coverage: &[u8]) -> u32 {
    if !(MARGIN..WIDTH - MARGIN).contains(&x) || !(TOP..TOP + ROWS * ROW_HEIGHT).contains(&y) {
        return PAGE;
    }
    let line = (y - TOP) / ROW_HEIGHT;
    let y = (y - TOP) % ROW_HEIGHT;
    let meta = line * ROW_WORDS;
    let origin = rows[meta] as usize;
    if origin == 0 || y == ROW_HEIGHT - 1 {
        return PAGE;
    }
    let scale = rows[meta + 1] as usize;
    let foreground = rows[meta + 2];
    let background = rows[meta + 3];
    let kind = rows[meta + 4];
    if kind == 6 && (origin - 10..origin - 6).contains(&x) && (17..21).contains(&y) {
        return foreground;
    }
    let glyph_top = (ROW_HEIGHT - GLYPH_HEIGHT * scale) / 2;
    if x < origin || y < glyph_top || y >= glyph_top + GLYPH_HEIGHT * scale {
        return background;
    }
    let scaled_x = (x - origin) / scale;
    let col = scaled_x / GLYPH_WIDTH;
    if col >= COLS {
        return background;
    }
    let glyph = glyphs[line * COLS + col];
    if glyph == EMPTY_GLYPH {
        return background;
    }
    let glyph_x = scaled_x % GLYPH_WIDTH;
    let glyph_y = (y - glyph_top) / scale;
    let ink = coverage[glyph as usize * GLYPH_SIZE + glyph_y * GLYPH_WIDTH + glyph_x];
    if ink == 0 {
        return background;
    }
    if ink == 255 {
        return foreground;
    }
    blend(background, foreground, u32::from(ink))
}

#[inline]
fn blend(background: u32, foreground: u32, ink: u32) -> u32 {
    let [br, bg, bb, _] = background.to_le_bytes();
    let [fr, fg, fb, _] = foreground.to_le_bytes();
    let channel = |back, front| ((back * (255 - ink) + front * ink + 127) / 255) as u8;
    color(
        channel(u32::from(br), u32::from(fr)),
        channel(u32::from(bg), u32::from(fg)),
        channel(u32::from(bb), u32::from(fb)),
    )
}

const fn color(r: u8, g: u8, b: u8) -> u32 {
    u32::from_le_bytes([r, g, b, 255])
}
