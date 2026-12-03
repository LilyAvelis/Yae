//! Device parsing for the explicit, bounded HTML subset. The output shape is
//! supplied by the device parser to search and layout through resident metadata.

use super::{
    Options, atlas, cpu, document, draw::*, font::Font, gpu::arg, measure_gpu, ms, os, view,
    write_bmp,
};
use crate::cuda::native::{Buffer, Context, Kernel, Session, Word};
use memchr::memmem::Finder;
use std::{mem::size_of_val, time::Instant};

const TILE_BYTES: u32 = 1024;
const TILES_PER_GROUP: u32 = 64;
const PARSE_BLOCK: u32 = 128;
const BLOCK: u32 = 256;
const SCRATCH_WORDS: usize = 144;

pub(super) fn run(options: &Options, input: Vec<u8>, read_ms: f64) -> Result<(), String> {
    let start = Instant::now();
    if input.is_empty() || input.len() > document::MAX_INPUT_BYTES {
        return Err("The GPU parser needs 1 byte to 64 MiB of UTF-8 HTML".into());
    }
    let prepare_font = Instant::now();
    let font = Font::browser_set()?;
    let font_ms = ms(prepare_font);
    let runtime = Instant::now();
    let context = Context::open(0)?;
    let (session, module) = os::html_module(&context)?;
    let context_ms = ms(runtime);
    let upload = Instant::now();
    let page = RawPage::open(&session, &input, &font, options.query.as_bytes())?;
    let upload_ms = ms(upload);
    let input_bytes = input.len();
    let reference = (options.samples != 0).then_some((input, font));
    // Both the parse scratch and the frame allocations outlive the graph.
    // Downstream kernels read the parser status and dimensions on the device.
    let program = unsafe {
        session.capture(|| {
            page.parse()?;
            page.render(options.scroll, options.root)
        })?
    };
    program.launch()?;
    session.wait_stream()?;
    let first_frame = ms(start);
    page.check_status()?;
    println!(
        "document parser=gpu html_bytes={input_bytes} typed_planes=8 atlas_stride={} h2d_bytes={} viewport={}x{}",
        page.stride, page.upload_bytes, WIDTH, HEIGHT,
    );
    println!(
        "first_frame_ms parser=gpu module={module} read={read_ms:.3} font={font_ms:.3} cuda_setup={context_ms:.3} gpu_alloc_upload={upload_ms:.3} in_memory_to_rgba={first_frame:.3}"
    );
    println!("resident_frame_ready=true intermediate_d2h_bytes=0 final_status_d2h_bytes=4");
    if let Some((input, font)) = reference {
        measure_gpu(
            "html_gpu_tokenize_and_atlas",
            options.samples,
            &session,
            || page.parse(),
        )?;
        // The extra timed parses reuse the same input. Make the verified frame
        // from the latest parse before uploading any CPU reference data.
        page.render(options.scroll, options.root)?;
        session.wait_stream()?;
        page.check_status()?;
        verify(&page, options, &input, &font)?;
    }
    if let Some(path) = options.frame.as_deref() {
        write_bmp(path, &session.download(&page.rgba)?)?;
    }
    Ok(())
}

fn verify(
    page: &RawPage<'_, '_>,
    options: &Options,
    input: &[u8],
    font: &Font,
) -> Result<(), String> {
    let start = Instant::now();
    let doc = document::parse(input)?;
    let cpu_parse_ms = ms(start);
    let pack = Instant::now();
    let mut atlas = atlas::HtmlAtlas::pack(&doc.nodes, doc.text.len())?;
    atlas.init_reference_rank();
    let cpu_pack_ms = ms(pack);
    let tree = cpu::Tree {
        view: view(&atlas, &doc),
        count: atlas.count as usize,
    };
    let mut marks = vec![0; tree.count];
    tree.mark_matches(&Finder::new(options.query.as_bytes()), &mut marks, None);
    let selected = tree.indexed_subtree(options.root);
    let highlights = Highlights {
        matches: &marks,
        root: options.root,
        subtree_nodes: selected[0],
    };
    let mut frame = cpu::Frame::new();
    frame.draw(&tree, font, options.scroll, &highlights, None);
    page.verify_reference(&atlas, &doc, &marks, &selected, &frame.rgba)?;
    println!(
        "verified_reference nodes={} text_bytes={} visible_rows={} rgba_pixels_equal={} atlas_planes_equal={} status_d2h_bytes=4 cpu_parse_ms={cpu_parse_ms:.3} cpu_pack_rank_ms={cpu_pack_ms:.3}",
        atlas.count,
        doc.text.len(),
        doc.text_nodes.len(),
        frame.rgba.len(),
        atlas::PLANE_COUNT,
    );
    Ok(())
}

pub(super) struct RawPage<'s, 'ctx> {
    session: &'s Session<'ctx>,
    input: Buffer<'ctx, u8>,
    scratch: Buffer<'ctx, u32>,
    meta: Buffer<'ctx, u32>,
    atlas: Buffer<'ctx, u32>,
    pool: Buffer<'ctx, u8>,
    lines: Buffer<'ctx, u32>,
    marks: Buffer<'ctx, u8>,
    subtree: Buffer<'ctx, u32>,
    query: Buffer<'ctx, u8>,
    codepoints: Buffer<'ctx, u32>,
    coverage: Buffer<'ctx, u8>,
    rows: Buffer<'ctx, u32>,
    glyphs: Buffer<'ctx, u32>,
    rgba: Buffer<'ctx, u32>,
    init: Kernel<'s>,
    tiles_kernel: Kernel<'s>,
    groups_kernel: Kernel<'s>,
    prefix: Kernel<'s>,
    expand: Kernel<'s>,
    emit: Kernel<'s>,
    find: Kernel<'s>,
    select: Kernel<'s>,
    layout: Kernel<'s>,
    paint: Kernel<'s>,
    input_len: u32,
    stride: u32,
    line_capacity: u32,
    tile_count: u32,
    group_count: u32,
    glyph_count: u32,
    query_len: u32,
    upload_bytes: usize,
}

impl<'s, 'ctx> RawPage<'s, 'ctx> {
    pub(super) fn open(
        session: &'s Session<'ctx>,
        input: &[u8],
        font: &Font,
        query: &[u8],
    ) -> Result<Self, String> {
        let input_len = input.len() as u32;
        let tile_count = input_len.div_ceil(TILE_BYTES).max(1);
        let group_count = tile_count.div_ceil(TILES_PER_GROUP);
        let node_capacity = input.len().min(document::MAX_NODES);
        let stride = (node_capacity + 1).next_multiple_of(256) as u32;
        let scratch_words = 16 + SCRATCH_WORDS * (tile_count + group_count) as usize;
        Ok(Self {
            session,
            input: session.upload(input)?,
            scratch: session.allocate(scratch_words)?,
            meta: session.allocate(4)?,
            atlas: session.allocate(stride as usize * atlas::PLANE_COUNT)?,
            pool: session.allocate(input.len())?,
            lines: session.allocate(node_capacity)?,
            marks: session.allocate(node_capacity)?,
            subtree: session.allocate(3)?,
            query: session.upload(query)?,
            codepoints: session.upload(&font.codepoints)?,
            coverage: session.upload(&font.coverage)?,
            rows: session.allocate(ROWS * ROW_WORDS)?,
            glyphs: session.allocate(ROWS * COLS)?,
            rgba: session.allocate(WIDTH * HEIGHT)?,
            init: session.kernel(c"yae_html_parse_init")?,
            tiles_kernel: session.kernel(c"yae_html_parse_tiles")?,
            groups_kernel: session.kernel(c"yae_html_parse_groups")?,
            prefix: session.kernel(c"yae_html_parse_prefix")?,
            expand: session.kernel(c"yae_html_parse_expand")?,
            emit: session.kernel(c"yae_html_parse_emit")?,
            find: session.kernel(c"yae_html_find_parsed")?,
            select: session.kernel(c"yae_html_subtree_parsed")?,
            layout: session.kernel(c"yae_html_layout_parsed")?,
            paint: session.kernel(c"yae_html_paint")?,
            input_len,
            stride,
            line_capacity: node_capacity as u32,
            tile_count,
            group_count,
            glyph_count: font.codepoints.len() as u32,
            query_len: query.len() as u32,
            upload_bytes: input.len()
                + query.len()
                + size_of_val(font.codepoints.as_slice())
                + font.coverage.len(),
        })
    }

    pub(super) fn parse(&self) -> Result<(), String> {
        let (mut input, mut scratch, mut meta) = (
            self.input.address(),
            self.scratch.address(),
            self.meta.address(),
        );
        let (mut atlas, mut pool, mut lines) = (
            self.atlas.address(),
            self.pool.address(),
            self.lines.address(),
        );
        let (mut len, mut stride, mut ntiles, mut line_cap, mut pool_cap) = (
            self.input_len,
            self.stride,
            self.tile_count,
            self.line_capacity,
            self.input_len,
        );
        let mut bytes_args = [
            arg(&mut input),
            arg(&mut len),
            arg(&mut scratch),
            arg(&mut meta),
        ];
        let mut group_args = [arg(&mut scratch), arg(&mut ntiles), arg(&mut meta)];
        let mut prefix_args = [
            arg(&mut scratch),
            arg(&mut ntiles),
            arg(&mut stride),
            arg(&mut pool_cap),
            arg(&mut line_cap),
            arg(&mut meta),
        ];
        let mut emit_args = [
            arg(&mut input),
            arg(&mut len),
            arg(&mut scratch),
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut pool),
            arg(&mut lines),
            arg(&mut meta),
        ];
        let one = [1, 1, 1];
        let block = [PARSE_BLOCK, 1, 1];
        let tiles = [self.tile_count.div_ceil(PARSE_BLOCK), 1, 1];
        let groups = [self.group_count.div_ceil(PARSE_BLOCK), 1, 1];
        // Each kernel uses the dimensions and capacities used to allocate the
        // corresponding buffers. The single stream orders all parser stages.
        unsafe {
            self.session.launch(&self.init, one, one, &mut bytes_args)?;
            self.session
                .launch(&self.tiles_kernel, tiles, block, &mut bytes_args)?;
            self.session
                .launch(&self.groups_kernel, groups, block, &mut group_args)?;
            self.session
                .launch(&self.prefix, one, one, &mut prefix_args)?;
            self.session
                .launch(&self.expand, groups, block, &mut group_args)?;
            self.session
                .launch(&self.emit, tiles, block, &mut emit_args)
        }
    }

    pub(super) fn render(&self, scroll: u32, root: u32) -> Result<(), String> {
        self.enqueue_frame(scroll, root, true)
    }

    pub(super) fn scroll(&self, scroll: u32) -> Result<(), String> {
        self.enqueue_frame(scroll, 0, false)
    }

    fn enqueue_frame(&self, mut scroll: u32, mut root: u32, initial: bool) -> Result<(), String> {
        let (mut atlas, mut pool, mut lines) = (
            self.atlas.address(),
            self.pool.address(),
            self.lines.address(),
        );
        let (mut meta, mut subtree, mut marks) = (
            self.meta.address(),
            self.subtree.address(),
            self.marks.address(),
        );
        let (mut query, mut codepoints, mut coverage) = (
            self.query.address(),
            self.codepoints.address(),
            self.coverage.address(),
        );
        let (mut rows, mut glyphs, mut rgba) = (
            self.rows.address(),
            self.glyphs.address(),
            self.rgba.address(),
        );
        let (mut stride, mut glyph_count, mut query_len) =
            (self.stride, self.glyph_count, self.query_len);
        let mut find_args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut pool),
            arg(&mut query),
            arg(&mut query_len),
            arg(&mut marks),
            arg(&mut meta),
        ];
        let mut select_args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut root),
            arg(&mut subtree),
            arg(&mut meta),
        ];
        let mut layout_args = [
            arg(&mut atlas),
            arg(&mut stride),
            arg(&mut pool),
            arg(&mut lines),
            arg(&mut scroll),
            arg(&mut codepoints),
            arg(&mut glyph_count),
            arg(&mut marks),
            arg(&mut root),
            arg(&mut subtree),
            arg(&mut rows),
            arg(&mut glyphs),
            arg(&mut meta),
        ];
        let mut paint_args = [
            arg(&mut rows),
            arg(&mut glyphs),
            arg(&mut coverage),
            arg(&mut glyph_count),
            arg(&mut rgba),
        ];
        let scan = [self.line_capacity.div_ceil(BLOCK).clamp(1, 1024), 1, 1];
        let pixels = [(WIDTH as u32 * HEIGHT as u32).div_ceil(BLOCK), 1, 1];
        // Search and layout accept only a successful parser result. On error
        // layout initializes blank rows, so paint never consumes missing data.
        unsafe {
            if initial {
                self.session
                    .launch(&self.find, scan, [BLOCK, 1, 1], &mut find_args)?;
                self.session
                    .launch(&self.select, [1, 1, 1], [1, 1, 1], &mut select_args)?;
            }
            self.session
                .launch(&self.layout, [1, 1, 1], [32, 1, 1], &mut layout_args)?;
            self.session
                .launch(&self.paint, pixels, [BLOCK, 1, 1], &mut paint_args)
        }
    }

    pub(super) fn status(&self) -> Result<u32, String> {
        let mut status = [0];
        self.session.download_prefix_into(&self.meta, &mut status)?;
        Ok(status[0])
    }

    pub(super) fn pixels(&self) -> Result<Vec<u32>, String> {
        self.session.download(&self.rgba)
    }

    fn check_status(&self) -> Result<(), String> {
        match self.status()? {
            0 => Ok(()),
            1 => Err(
                "The GPU parser rejected malformed HTML or markup outside its supported subset"
                    .into(),
            ),
            2 => Err("The GPU parser exceeded its node, byte, or nesting capacity".into()),
            3 => Err("The selected root does not exist in the GPU document".into()),
            other => Err(format!("GPU HTML parser status {other}")),
        }
    }

    fn verify_reference(
        &self,
        atlas: &atlas::HtmlAtlas,
        doc: &document::Document,
        marks: &[u8],
        selected: &[u32; 3],
        pixels: &[u32],
    ) -> Result<(), String> {
        if atlas.count > self.line_capacity || doc.text.len() > self.input_len as usize {
            return Err("The reference document exceeds the GPU parser buffers".into());
        }
        let errors = self.session.upload(&[0u32])?;
        let bytes_kernel = self.session.kernel(c"yae_html_verify")?;
        let atlas_kernel = self.session.kernel(c"yae_html_verify_atlas")?;
        let expected = self.session.upload(&atlas.words)?;
        let (mut a, mut e, mut error) =
            (self.atlas.address(), expected.address(), errors.address());
        let (mut stride, mut expected_stride, mut count) = (self.stride, atlas.stride, atlas.count);
        let mut args = [
            arg(&mut a),
            arg(&mut stride),
            arg(&mut e),
            arg(&mut expected_stride),
            arg(&mut count),
            arg(&mut error),
        ];
        let total = (count + 1) * atlas::PLANE_COUNT as u32;
        // Compare only active cells and the two defined sentinel values.
        unsafe {
            self.session.launch(
                &atlas_kernel,
                [total.div_ceil(BLOCK), 1, 1],
                [BLOCK, 1, 1],
                &mut args,
            )?
        };
        let meta = [
            0,
            atlas.count,
            doc.text.len() as u32,
            doc.text_nodes.len() as u32,
        ];
        self.compare(&bytes_kernel, &errors, &self.meta, &meta, 1)?;
        self.compare(&bytes_kernel, &errors, &self.pool, &doc.text, 4)?;
        self.compare(&bytes_kernel, &errors, &self.lines, &doc.text_nodes, 8)?;
        self.compare(&bytes_kernel, &errors, &self.marks, marks, 16)?;
        self.compare(&bytes_kernel, &errors, &self.subtree, selected, 32)?;
        self.compare(&bytes_kernel, &errors, &self.rgba, pixels, 64)?;
        self.session.wait_stream()?;
        let mut status = [0];
        self.session.download_into(&errors, &mut status)?;
        if status[0] != 0 {
            return Err(format!(
                "GPU HTML CPU-reference mismatch (meta/atlas/text/lines/search/subtree/pixels bitmask {:#09b})",
                status[0]
            ));
        }
        Ok(())
    }

    fn compare<T: Word>(
        &self,
        kernel: &Kernel<'_>,
        errors: &Buffer<'ctx, u32>,
        actual: &Buffer<'ctx, T>,
        expected: &[T],
        mut bit: u32,
    ) -> Result<(), String> {
        if expected.is_empty() {
            return Ok(());
        }
        let reference = self.session.upload(expected)?;
        let (mut a, mut b, mut error) = (actual.address(), reference.address(), errors.address());
        let mut bytes = size_of_val(expected) as u32;
        let mut args = [
            arg(&mut a),
            arg(&mut b),
            arg(&mut bytes),
            arg(&mut bit),
            arg(&mut error),
        ];
        // This is the explicit parity check after the timed benchmark.
        unsafe {
            self.session.launch(
                kernel,
                [bytes.div_ceil(BLOCK), 1, 1],
                [BLOCK, 1, 1],
                &mut args,
            )?
        };
        self.session.wait_stream()
    }
}
