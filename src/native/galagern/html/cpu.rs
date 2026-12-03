use super::{atlas, draw::*, font::Font};
use memchr::memmem::Finder;
use rayon::prelude::*;
use std::ops::Range;

pub struct Tree<'a> {
    pub view: DomView<'a>,
    pub count: usize,
}

impl Tree<'_> {
    fn plane(&self, plane: usize) -> &[u32] {
        let start = plane * self.view.stride;
        &self.view.planes[start..start + self.count]
    }

    // Indexed planes include the sentinel at count. A missing sentinel or
    // truncated plane makes the index unavailable; no unchecked access occurs.
    fn indexed_planes(&self) -> Option<(&[u32], &[u32], &[u32])> {
        let len = self.count.checked_add(1)?;
        if len > self.view.stride {
            return None;
        }
        let get = |plane: usize| {
            let start = plane.checked_mul(self.view.stride)?;
            self.view.planes.get(start..start.checked_add(len)?)
        };
        Some((
            get(atlas::END)?,
            get(atlas::TEXT_RANK)?,
            get(atlas::TEXT_START)?,
        ))
    }

    /// Returns node, text-node and UTF-8 byte totals, or zero for an invalid root
    /// or malformed index. END is exclusive and prefixes include a count sentinel.
    pub fn indexed_subtree(&self, root: u32) -> [u32; 3] {
        let i = root as usize;
        if i >= self.count {
            return [0; 3];
        }
        let Some((ends, ranks, offsets)) = self.indexed_planes() else {
            return [0; 3];
        };
        let end = ends[i] as usize;
        if end < i || end > self.count {
            return [0; 3];
        }
        let (Some(text_nodes), Some(text_bytes)) = (
            ranks[end].checked_sub(ranks[i]),
            offsets[end].checked_sub(offsets[i]),
        ) else {
            return [0; 3];
        };
        [(end - i) as u32, text_nodes, text_bytes]
    }

    /// Fill three consecutive count-sized planes; excess output is left untouched.
    /// A short output or absent/truncated index returns an error. Invalid entries
    /// are zeroed. No per-call heap allocation is performed by this method.
    pub fn indexed_all(
        &self,
        out: &mut [u32],
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(), &'static str> {
        let required = self.count.checked_mul(3).ok_or("output size overflow")?;
        if out.len() < required {
            return Err("output is too short");
        }
        if self.count == 0 {
            return Ok(());
        }
        let (ends, ranks, offsets) = self
            .indexed_planes()
            .ok_or("index planes or sentinel are missing")?;
        let (nodes_out, rest) = out[..required].split_at_mut(self.count);
        let (ranks_out, bytes_out) = rest.split_at_mut(self.count);
        let compute = |i: usize, n: &mut u32, r: &mut u32, b: &mut u32| {
            let end = ends[i] as usize;
            if end < i || end > self.count {
                *n = 0;
                *r = 0;
                *b = 0;
                return;
            }
            match (
                ranks[end].checked_sub(ranks[i]),
                offsets[end].checked_sub(offsets[i]),
            ) {
                (Some(rank), Some(bytes)) => {
                    *n = (end - i) as u32;
                    *r = rank;
                    *b = bytes;
                }
                _ => {
                    *n = 0;
                    *r = 0;
                    *b = 0;
                }
            }
        };
        if let Some(pool) = pool {
            pool.install(|| {
                nodes_out
                    .par_iter_mut()
                    .zip(ranks_out.par_iter_mut())
                    .zip(bytes_out.par_iter_mut())
                    .with_min_len(4096)
                    .enumerate()
                    .for_each(|(i, ((n, r), b))| compute(i, n, r, b))
            });
        } else {
            for (i, ((n, r), b)) in nodes_out
                .iter_mut()
                .zip(ranks_out.iter_mut())
                .zip(bytes_out.iter_mut())
                .enumerate()
            {
                compute(i, n, r, b);
            }
        }
        Ok(())
    }

    pub fn subtree_range(&self, root: u32) -> Result<Range<usize>, String> {
        let start = root as usize;
        let end = *self
            .plane(atlas::END)
            .get(start)
            .ok_or_else(|| format!("No DOM node at index {root}"))? as usize;
        Ok(start..end)
    }

    /// Fill one 0/1 mark per node and return the number of matches.
    /// `marks` must have at least `count` entries; any excess is untouched.
    pub fn mark_matches(
        &self,
        finder: &Finder<'_>,
        marks: &mut [u8],
        pool: Option<&rayon::ThreadPool>,
    ) {
        assert!(marks.len() >= self.count, "marks buffer is too short");
        let offsets = self.plane(atlas::TEXT_START);
        let lengths = self.plane(atlas::TEXT_LEN);
        let needle_len = finder.needle().len();
        let mark = |out: &mut u8, &start: &u32, &len: &u32| {
            let (start, len) = (start as usize, len as usize);
            let found =
                len >= needle_len && finder.find(&self.view.pool[start..start + len]).is_some();
            *out = u8::from(found);
        };
        let marks = &mut marks[..self.count];
        if let Some(pool) = pool {
            pool.install(|| {
                marks
                    .par_iter_mut()
                    .zip(offsets.par_iter())
                    .zip(lengths.par_iter())
                    .with_min_len(1024)
                    .for_each(|((out, start), len)| mark(out, start, len))
            })
        } else {
            marks
                .iter_mut()
                .zip(offsets)
                .zip(lengths)
                .for_each(|((out, start), len)| mark(out, start, len))
        }
    }

    pub fn subtree(&self, range: Range<usize>, pool: Option<&rayon::ThreadPool>) -> [u32; 3] {
        let count = range.len() as u32;
        let kinds = &self.plane(atlas::KIND)[range.clone()];
        let lengths = &self.plane(atlas::TEXT_LEN)[range];
        let pair = |(&kind, &length): (&u32, &u32)| [(kind == atlas::TEXT_KIND) as u32, length];
        let sum = |a: [u32; 2], b: [u32; 2]| [a[0] + b[0], a[1] + b[1]];
        let [text_nodes, text_bytes] = if let Some(pool) = pool {
            pool.install(|| {
                kinds
                    .par_iter()
                    .zip(lengths)
                    .with_min_len(4096)
                    .map(pair)
                    .reduce(|| [0; 2], sum)
            })
        } else {
            kinds.iter().zip(lengths).map(pair).fold([0; 2], sum)
        };
        [count, text_nodes, text_bytes]
    }
}

pub struct Frame {
    rows: Vec<u32>,
    glyphs: Vec<u32>,
    pub rgba: Vec<u32>,
}

impl Frame {
    pub fn new() -> Self {
        Self {
            rows: vec![0; ROWS * ROW_WORDS],
            glyphs: vec![0; ROWS * COLS],
            rgba: vec![0; WIDTH * HEIGHT],
        }
    }

    pub fn draw(
        &mut self,
        tree: &Tree<'_>,
        font: &Font,
        scroll: u32,
        highlights: &super::draw::Highlights<'_>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        let layout = |row: usize, meta: &mut [u32], glyphs: &mut [u32]| {
            let values =
                tree.view
                    .layout_line(scroll as usize + row, &font.codepoints, glyphs, highlights);
            meta.copy_from_slice(&values);
        };
        let rows = &mut self.rows;
        let glyphs = &mut self.glyphs;
        if let Some(pool) = pool {
            pool.install(|| {
                rows.par_chunks_exact_mut(ROW_WORDS)
                    .zip(glyphs.par_chunks_exact_mut(COLS))
                    .enumerate()
                    .for_each(|(row, (meta, glyphs))| layout(row, meta, glyphs));
            });
        } else {
            for (row, (meta, glyphs)) in rows
                .chunks_exact_mut(ROW_WORDS)
                .zip(glyphs.chunks_exact_mut(COLS))
                .enumerate()
            {
                layout(row, meta, glyphs);
            }
        }
        let raster = |y: usize, row: &mut [u32]| {
            for (x, p) in row.iter_mut().enumerate() {
                *p = pixel(x, y, rows, glyphs, &font.coverage);
            }
        };
        if let Some(pool) = pool {
            pool.install(|| {
                self.rgba
                    .par_chunks_exact_mut(WIDTH)
                    .with_min_len(8)
                    .enumerate()
                    .for_each(|(y, row)| raster(y, row));
            });
        } else {
            for (y, row) in self.rgba.chunks_exact_mut(WIDTH).enumerate() {
                raster(y, row);
            }
        }
    }
}
