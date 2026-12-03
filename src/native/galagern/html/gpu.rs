use super::{atlas::HtmlAtlas, document::Document, draw::*, font::Font};
use crate::cuda::native::{Buffer, Kernel, Session, Word};
use std::{ffi::c_void, mem::size_of_val};

const BLOCK: u32 = 256;

pub struct Page<'s, 'ctx> {
    session: &'s Session<'ctx>,
    atlas: Buffer<'ctx, u32>,
    pool: Buffer<'ctx, u8>,
    lines: Buffer<'ctx, u32>,
    codepoints: Buffer<'ctx, u32>,
    coverage: Buffer<'ctx, u8>,
    query: Buffer<'ctx, u8>,
    rows: Buffer<'ctx, u32>,
    glyphs: Buffer<'ctx, u32>,
    rgba: Buffer<'ctx, u32>,
    marks: Buffer<'ctx, u8>,
    summary: Buffer<'ctx, u32>,
    rank_scratch: Buffer<'ctx, u32>,
    layout: Kernel<'s>,
    paint: Kernel<'s>,
    find: Kernel<'s>,
    subtree: Kernel<'s>,
    subtree_indexed: Kernel<'s>,
    all_subtrees: Kernel<'s>,
    rank_tiles: Kernel<'s>,
    rank_offsets: Kernel<'s>,
    rank_apply: Kernel<'s>,
    stride: u32,
    count: u32,
    pool_len: u32,
    line_count: u32,
    glyph_count: u32,
    query_len: u32,
    tiles: u32,
}

impl<'s, 'ctx> Page<'s, 'ctx> {
    pub fn upload(
        session: &'s Session<'ctx>,
        atlas: &HtmlAtlas,
        document: &Document,
        font: &Font,
        query: &[u8],
    ) -> Result<Self, String> {
        let tiles = (atlas.count + 1).div_ceil(BLOCK);
        Ok(Self {
            session,
            atlas: session.upload(&atlas.words)?,
            pool: session.upload(if document.text.is_empty() {
                &[0]
            } else {
                &document.text
            })?,
            lines: session.upload(if document.text_nodes.is_empty() {
                &[0]
            } else {
                &document.text_nodes
            })?,
            codepoints: session.upload(&font.codepoints)?,
            coverage: session.upload(&font.coverage)?,
            query: session.upload(query)?,
            rows: session.allocate(ROWS * ROW_WORDS)?,
            glyphs: session.allocate(ROWS * COLS)?,
            rgba: session.allocate(WIDTH * HEIGHT)?,
            marks: session.allocate((atlas.count as usize).max(1))?,
            summary: session.allocate(3)?,
            rank_scratch: session.allocate(tiles as usize + 8)?,
            layout: session.kernel(c"yae_html_layout")?,
            paint: session.kernel(c"yae_html_paint")?,
            find: session.kernel(c"yae_html_find")?,
            subtree: session.kernel(c"yae_html_subtree")?,
            subtree_indexed: session.kernel(c"yae_html_subtree_indexed")?,
            all_subtrees: session.kernel(c"yae_html_all_subtrees")?,
            rank_tiles: session.kernel(c"yae_html_rank_tiles")?,
            rank_offsets: session.kernel(c"yae_html_rank_offsets")?,
            rank_apply: session.kernel(c"yae_html_rank_apply")?,
            stride: atlas.stride,
            count: atlas.count,
            pool_len: document.text.len() as u32,
            line_count: document.text_nodes.len() as u32,
            glyph_count: font.codepoints.len() as u32,
            query_len: query.len() as u32,
            tiles,
        })
    }

    pub fn input_bytes(atlas: &HtmlAtlas, document: &Document, font: &Font, query: &[u8]) -> usize {
        size_of_val(atlas.words.as_slice())
            + document.text.len().max(1)
            + size_of_val(document.text_nodes.as_slice()).max(4)
            + size_of_val(font.codepoints.as_slice())
            + font.coverage.len()
            + query.len()
    }

    pub fn output_bytes(&self) -> usize {
        let words = ROWS * (COLS + ROW_WORDS) + WIDTH * HEIGHT + 3 + self.tiles as usize + 8;
        words * 4 + (self.count as usize).max(1)
    }

    pub fn build_index(&self) -> Result<(), String> {
        let (mut atlas, mut scratch) = (self.atlas.address(), self.rank_scratch.address());
        let (mut stride, mut count, mut tiles) = (self.stride, self.count, self.tiles);
        let mut tile_args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut count),
            arg(&mut scratch),
        ];
        let mut offset_args = [arg(&mut scratch), arg(&mut tiles)];
        let block = [BLOCK, 1, 1];
        // This stream orders the local prefixes, tile offsets and final rank
        // plane. None of the temporary values leave device memory.
        unsafe {
            self.session.launch(
                &self.rank_tiles,
                [tiles.div_ceil(8), 1, 1],
                block,
                &mut tile_args,
            )?;
            self.session
                .launch(&self.rank_offsets, [1, 1, 1], block, &mut offset_args)?;
            self.session.launch(
                &self.rank_apply,
                [tiles.clamp(1, 1024), 1, 1],
                block,
                &mut tile_args,
            )
        }
    }

    pub fn find(&self) -> Result<(), String> {
        // The layout consumes the match mask. No host-visible counter is needed.
        let mut matches = 0u64;
        let (mut atlas, mut pool, mut query, mut marks) = (
            self.atlas.address(),
            self.pool.address(),
            self.query.address(),
            self.marks.address(),
        );
        let (mut stride, mut count, mut pool_len, mut query_len) =
            (self.stride, self.count, self.pool_len, self.query_len);
        let mut args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut count),
            arg(&mut pool),
            arg(&mut pool_len),
            arg(&mut query),
            arg(&mut query_len),
            arg(&mut matches),
            arg(&mut marks),
        ];
        let blocks = count.div_ceil(BLOCK).clamp(1, 1024);
        // All non-null addresses belong to this resident page.
        unsafe {
            self.session
                .launch(&self.find, [blocks, 1, 1], [BLOCK, 1, 1], &mut args)
        }
    }

    pub fn subtree(&self, mut root: u32, work: u32) -> Result<(), String> {
        self.session.zero_u32(&self.summary)?;
        let (mut atlas, mut out) = (self.atlas.address(), self.summary.address());
        let (mut stride, mut count) = (self.stride, self.count);
        let mut args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut count),
            arg(&mut root),
            arg(&mut out),
        ];
        let blocks = work.div_ceil(BLOCK).clamp(1, 1024);
        // Each warp reduces its contribution before updating the three counters.
        unsafe {
            self.session
                .launch(&self.subtree, [blocks, 1, 1], [BLOCK, 1, 1], &mut args)
        }
    }

    pub fn indexed_subtree(&self, mut root: u32) -> Result<(), String> {
        let (mut atlas, mut out) = (self.atlas.address(), self.summary.address());
        let (mut stride, mut count) = (self.stride, self.count);
        let mut args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut count),
            arg(&mut root),
            arg(&mut out),
        ];
        // The kernel writes all three words, including when a root is absent.
        unsafe {
            self.session
                .launch(&self.subtree_indexed, [1, 1, 1], [1, 1, 1], &mut args)
        }
    }

    pub fn subtree_batch(&self) -> Result<SubtreeBatch<'_, 's, 'ctx>, String> {
        Ok(SubtreeBatch {
            page: self,
            output: self.session.allocate((self.count as usize * 3).max(1))?,
        })
    }

    pub fn layout(&self, mut scroll: u32, mut root: u32) -> Result<(), String> {
        let (mut atlas, mut pool, mut lines, mut codepoints, mut rows, mut glyphs) = (
            self.atlas.address(),
            self.pool.address(),
            self.lines.address(),
            self.codepoints.address(),
            self.rows.address(),
            self.glyphs.address(),
        );
        let (mut stride, mut pool_len, mut line_count, mut glyph_count) = (
            self.stride,
            self.pool_len,
            self.line_count,
            self.glyph_count,
        );
        let (mut marks, mut count, mut subtree) =
            (self.marks.address(), self.count, self.summary.address());
        let mut args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut pool),
            arg(&mut pool_len),
            arg(&mut lines),
            arg(&mut line_count),
            arg(&mut scroll),
            arg(&mut codepoints),
            arg(&mut glyph_count),
            arg(&mut marks),
            arg(&mut count),
            arg(&mut root),
            arg(&mut subtree),
            arg(&mut rows),
            arg(&mut glyphs),
        ];
        // The layout kernel assigns one disjoint glyph span to each visible row.
        unsafe {
            self.session
                .launch(&self.layout, [1, 1, 1], [32, 1, 1], &mut args)
        }
    }

    pub fn paint(&self) -> Result<(), String> {
        let (mut rows, mut glyphs, mut coverage, mut rgba) = (
            self.rows.address(),
            self.glyphs.address(),
            self.coverage.address(),
            self.rgba.address(),
        );
        let mut glyph_count = self.glyph_count;
        let mut args = [
            arg(&mut rows),
            arg(&mut glyphs),
            arg(&mut coverage),
            arg(&mut glyph_count),
            arg(&mut rgba),
        ];
        let grid = [(WIDTH as u32 * HEIGHT as u32).div_ceil(BLOCK), 1, 1];
        // Every RGBA word is written once after layout in the same stream.
        unsafe {
            self.session
                .launch(&self.paint, grid, [BLOCK, 1, 1], &mut args)
        }
    }

    pub fn frame(&self, scroll: u32, root: u32) -> Result<(), String> {
        self.layout(scroll, root)?;
        self.paint()
    }

    pub fn render(&self, scroll: u32, root: u32) -> Result<(), String> {
        self.find()?;
        self.indexed_subtree(root)?;
        self.frame(scroll, root)
    }

    pub fn pixels(&self) -> Result<Vec<u32>, String> {
        self.session.download(&self.rgba)
    }

    pub fn verify(
        &self,
        batch: &SubtreeBatch<'_, 's, 'ctx>,
        expected: Reference<'_>,
    ) -> Result<(), String> {
        if !std::ptr::eq(batch.page, self)
            || expected.marks.len() != self.count as usize
            || expected.subtrees.len() != self.count as usize * 3
            || expected.pixels.len() != WIDTH * HEIGHT
        {
            return Err("Verification inputs do not describe the resident page".into());
        }
        let errors = self.session.upload(&[0u32])?;
        let marks = self.session.upload(if expected.marks.is_empty() {
            &[0]
        } else {
            expected.marks
        })?;
        let selected = self.session.upload(&expected.selected)?;
        let subtrees = self.session.upload(if expected.subtrees.is_empty() {
            &[0]
        } else {
            expected.subtrees
        })?;
        let pixels = self.session.upload(expected.pixels)?;
        let kernel = self.session.kernel(c"yae_html_verify")?;
        self.compare(
            &kernel,
            &self.marks,
            &marks,
            size_of_val(expected.marks),
            &errors,
            1,
        )?;
        self.compare(
            &kernel,
            &self.summary,
            &selected,
            size_of_val(&expected.selected),
            &errors,
            2,
        )?;
        self.compare(
            &kernel,
            &batch.output,
            &subtrees,
            size_of_val(expected.subtrees),
            &errors,
            4,
        )?;
        self.compare(
            &kernel,
            &self.rgba,
            &pixels,
            size_of_val(expected.pixels),
            &errors,
            8,
        )?;
        self.session.wait_stream()?;
        let mut status = [0];
        self.session.download_into(&errors, &mut status)?;
        if status[0] != 0 {
            return Err(format!(
                "GPU verification mismatch: bitmask {:#06b}",
                status[0]
            ));
        }
        Ok(())
    }

    fn compare<T: Word>(
        &self,
        kernel: &Kernel<'_>,
        actual: &Buffer<'ctx, T>,
        expected: &Buffer<'ctx, T>,
        bytes: usize,
        errors: &Buffer<'ctx, u32>,
        mut bit: u32,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let mut len = u32::try_from(bytes).map_err(|_| "Verification input exceeds GPU limit")?;
        let grid = [len.div_ceil(BLOCK), 1, 1];
        let (mut actual, mut expected, mut errors) =
            (actual.address(), expected.address(), errors.address());
        let mut args = [
            arg(&mut actual),
            arg(&mut expected),
            arg(&mut len),
            arg(&mut bit),
            arg(&mut errors),
        ];
        // Verification owns all inputs until the stream completes. Each bit
        // independently describes one complete buffer comparison.
        unsafe { self.session.launch(kernel, grid, [BLOCK, 1, 1], &mut args) }
    }
}

pub struct Reference<'a> {
    pub selected: [u32; 3],
    pub marks: &'a [u8],
    pub subtrees: &'a [u32],
    pub pixels: &'a [u32],
}

pub struct SubtreeBatch<'p, 's, 'ctx> {
    page: &'p Page<'s, 'ctx>,
    output: Buffer<'ctx, u32>,
}

impl SubtreeBatch<'_, '_, '_> {
    pub fn launch(&self) -> Result<(), String> {
        let page = self.page;
        let (mut atlas, mut out) = (page.atlas.address(), self.output.address());
        let (mut stride, mut count) = (page.stride, page.count);
        let mut args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut count),
            arg(&mut out),
        ];
        let blocks = count.div_ceil(BLOCK).clamp(1, 1024);
        // One result cell in each of three disjoint planes per subtree.
        unsafe {
            page.session
                .launch(&page.all_subtrees, [blocks, 1, 1], [BLOCK, 1, 1], &mut args)
        }
    }
}

pub(super) fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}
