//! Direct Galagern entry point from UTF-8 HTML to a resident DOM and RGBA frame.

use super::os::{self, abi};
use crate::cuda::native::{Context, Session};
use memchr::memmem::Finder;
use std::{
    ffi::OsString,
    fs::File,
    hint::black_box,
    io::{self, BufWriter, Read, Write},
    mem::size_of_val,
    path::{Path, PathBuf},
    time::Instant,
};

mod affinity;
#[allow(dead_code)]
#[path = "../../../galagern/html_atlas.rs"]
mod atlas;
#[allow(dead_code)]
#[path = "../../../galagern/device/src/atlas.rs"]
mod atlas_layout;
mod cpu;
mod css;
pub(super) mod css_font;
mod css_layout;
pub(super) mod desktop;
mod document;
#[path = "../../../galagern/html_draw.rs"]
mod draw;
pub(super) mod font;
mod gpu;
mod raw;
mod reader;
mod script;

pub(super) const BROWSER_GLYPH_BYTES: usize = draw::GLYPH_SIZE;
pub(super) const BROWSER_FRAME_BYTES: usize = draw::WIDTH * draw::HEIGHT * 4;
pub(super) const BROWSER_CSS_BYTES: usize = css::MAX_HTML_BYTES;
pub(super) const BROWSER_JS_TARGET_BYTES: usize = script::MAX_TARGET_BYTES;
pub(super) const BROWSER_JS_MAX_TIME: u32 = script::MAX_TIMESTAMP;

pub(super) struct BrowserPage<'s, 'ctx>(BrowserPageData<'s, 'ctx>);

enum BrowserPageData<'s, 'ctx> {
    Raw(raw::RawPage<'s, 'ctx>),
    Html5(gpu::Page<'s, 'ctx>),
    Css(css::Page<'s, 'ctx>),
    Script(Box<script::Page<'s, 'ctx>>),
}

impl<'s, 'ctx> BrowserPage<'s, 'ctx> {
    pub(super) fn load(
        session: &'s Session<'ctx>,
        font: &font::Font,
        html: &[u8],
        query: &[u8],
        device_parser: bool,
    ) -> Result<Option<Self>, String> {
        if html.is_empty() || html.len() > document::MAX_INPUT_BYTES {
            return Ok(None);
        }
        let data = if device_parser {
            let page = raw::RawPage::open(session, html, font, query)?;
            page.parse()?;
            page.render(0, 0)?;
            session.wait_stream()?;
            match page.status()? {
                0 => BrowserPageData::Raw(page),
                1 | 2 => return Ok(None),
                status => return Err(format!("GPU parser status {status}")),
            }
        } else {
            let Ok(doc) = document::parse(html) else {
                return Ok(None);
            };
            let packed = atlas::HtmlAtlas::pack(&doc.nodes, doc.text.len())?;
            let page = gpu::Page::upload(session, &packed, &doc, font, query)?;
            page.build_index()?;
            page.render(0, 0)?;
            session.wait_stream()?;
            BrowserPageData::Html5(page)
        };
        Ok(Some(Self(data)))
    }

    pub(super) fn load_css(
        session: &'s Session<'ctx>,
        font: &'s css_font::Resident<'ctx>,
        html: &[u8],
    ) -> Result<Option<Self>, String> {
        let Ok(prepared) = css::Prepared::compile(html, &font.metrics, font.bytes) else {
            return Ok(None);
        };
        let page = css::Page::upload(session, font, &prepared)?;
        page.render(0)?;
        session.wait_stream()?;
        Ok(Some(Self(BrowserPageData::Css(page))))
    }

    pub(super) fn load_article(
        session: &'s Session<'ctx>,
        font: &'s css_font::Resident<'ctx>,
        html: &[u8],
        frame: [u32; 2],
    ) -> Result<Self, String> {
        let doc = reader::article(html)?;
        let prepared = css::Prepared::compile_dom(&doc, &font.metrics, font.bytes, None, frame)?;
        let mut page = css::Page::upload(session, font, &prepared)?;
        page.enable_smooth_scroll()?;
        page.render(0)?;
        session.wait_stream()?;
        Ok(Self(BrowserPageData::Css(page)))
    }

    pub(super) fn load_desktop(
        session: &'s Session<'ctx>,
        font: &'s css_font::Resident<'ctx>,
        payload: &[u8],
        frame: [u32; 2],
    ) -> Result<(Self, Vec<u8>), String> {
        let doc = desktop::document(payload)?;
        let mut info = [
            doc.html_bytes as u32,
            doc.css_bytes as u32,
            doc.stylesheets,
            doc.images.cells.len() as u32,
            doc.failed,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
        info.extend_from_slice(doc.title.as_bytes());
        let prepared = css::Prepared::compile_desktop(
            &doc.markup,
            &font.metrics,
            font.bytes,
            frame,
            doc.images,
            &doc.styles,
        )?;
        let mut page = css::Page::upload(session, font, &prepared)?;
        page.enable_smooth_scroll()?;
        page.render(0)?;
        session.wait_stream()?;
        Ok((Self(BrowserPageData::Css(page)), info))
    }

    pub(super) fn link_at(&self, x: u32, y: u32) -> Option<&str> {
        match &self.0 {
            BrowserPageData::Css(page) => page.link_at(x, y),
            _ => None,
        }
    }

    pub(super) fn anchor(&self, name: &str) -> Option<u32> {
        match &self.0 {
            BrowserPageData::Css(page) => page.anchor(name),
            _ => None,
        }
    }

    pub(super) fn load_script(
        session: &'s Session<'ctx>,
        font: &'s css_font::Resident<'ctx>,
        html: &[u8],
        frame: [u32; 2],
    ) -> Result<Option<Self>, String> {
        Ok(script::Page::open(session, font, html, frame)?
            .map(|page| Self(BrowserPageData::Script(Box::new(page)))))
    }

    pub(super) fn scroll(&mut self, session: &Session<'_>, offset: u32) -> Result<(), String> {
        match &mut self.0 {
            BrowserPageData::Raw(page) => page.scroll(offset)?,
            BrowserPageData::Html5(page) => page.frame(offset, 0)?,
            BrowserPageData::Css(page) => page.render(offset)?,
            BrowserPageData::Script(page) => return page.scroll(offset),
        }
        session.wait_stream()
    }

    pub(super) fn pixels(&self) -> Result<Vec<u32>, String> {
        match &self.0 {
            BrowserPageData::Raw(page) => page.pixels(),
            BrowserPageData::Html5(page) => page.pixels(),
            BrowserPageData::Css(page) => page.pixels(),
            BrowserPageData::Script(page) => page.pixels(),
        }
    }

    pub(super) fn css_info(&self) -> Option<[u32; 4]> {
        match &self.0 {
            BrowserPageData::Css(page) => Some(page.info()),
            BrowserPageData::Script(page) => Some(page.css_info()),
            _ => None,
        }
    }

    pub(super) fn click(&mut self, id: &str) -> Result<bool, String> {
        match &mut self.0 {
            BrowserPageData::Script(page) => page.click(id),
            _ => Ok(false),
        }
    }

    pub(super) fn pointer(&mut self, x: u32, y: u32) -> Result<bool, String> {
        match &mut self.0 {
            BrowserPageData::Script(page) => page.pointer(x, y),
            _ => Ok(false),
        }
    }

    pub(super) fn tick(&mut self, time: u32) -> Result<bool, String> {
        match &mut self.0 {
            BrowserPageData::Script(page) => page.tick(time),
            _ => Ok(false),
        }
    }

    pub(super) fn js_info(&self) -> Option<[u32; 8]> {
        match &self.0 {
            BrowserPageData::Script(page) => Some(page.info()),
            _ => None,
        }
    }

    pub(super) fn present(
        &mut self,
        session: &Session<'_>,
        surface: &crate::cuda::native::display::Surface<'_>,
        now: u32,
    ) -> Result<Option<bool>, String> {
        match &mut self.0 {
            BrowserPageData::Script(page) => page.present(surface).map(Some),
            BrowserPageData::Css(page) => {
                let active = page.render_scroll_frame(now)?;
                surface.copy_frame(session, page.surface()?)?;
                Ok(Some(active))
            }
            _ => Ok(None),
        }
    }

    pub(super) fn scroll_to(&mut self, logical: u32, now: u32) -> Result<bool, String> {
        match &mut self.0 {
            BrowserPageData::Css(page) => page.scroll_to(logical, now),
            _ => Ok(false),
        }
    }
}

const CPU_CORES: usize = 16;
const WARMUPS: usize = 3;

struct Options {
    input: OsString,
    frame: Option<PathBuf>,
    query: String,
    root: u32,
    scroll: u32,
    samples: usize,
    parser: Option<Parser>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Parser {
    Cpu,
    Gpu,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, String> {
        let input = args
            .next()
            .ok_or("Pass an HTML filename or '-' for stdin")?;
        let mut options = Self {
            input,
            frame: None,
            query: "galagern-needle".into(),
            root: 0,
            scroll: 0,
            samples: 0,
            parser: None,
        };
        while let Some(flag) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| format!("Missing value for {flag:?}"))?;
            let number = || {
                value
                    .to_str()
                    .and_then(|v| v.parse::<u32>().ok())
                    .ok_or_else(|| format!("{flag:?} requires an unsigned integer"))
            };
            match flag.to_str() {
                Some("--frame") => options.frame = Some(PathBuf::from(value)),
                Some("--query") => {
                    options.query = value.into_string().map_err(|_| "Query must be UTF-8")?
                }
                Some("--root") => options.root = number()?,
                Some("--scroll") => options.scroll = number()?,
                Some("--samples") => options.samples = number()? as usize,
                Some("--parser") => {
                    options.parser = Some(match value.to_str() {
                        Some("cpu") => Parser::Cpu,
                        Some("gpu") => Parser::Gpu,
                        _ => return Err("--parser requires cpu or gpu".into()),
                    });
                }
                _ => return Err(format!("Unrecognized HTML option {flag:?}")),
            }
        }
        if !(1..=4096).contains(&options.query.len()) || options.samples > 201 {
            return Err("Query must be 1–4096 UTF-8 bytes and samples must be 0–201".into());
        }
        if options.frame.as_deref().is_some_and(|p| {
            !p.extension()
                .and_then(|name| name.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("bmp"))
        }) {
            return Err("Use a .bmp extension for the frame export".into());
        }
        Ok(options)
    }

    fn read_html(&self) -> Result<Vec<u8>, String> {
        let mut input = Vec::new();
        let limit = (document::MAX_INPUT_BYTES + 1) as u64;
        if self.input == "-" {
            io::stdin().lock().take(limit).read_to_end(&mut input)
        } else {
            File::open(&self.input).and_then(|file| file.take(limit).read_to_end(&mut input))
        }
        .map_err(|error| format!("Could not read HTML: {error}"))?;
        Ok(input)
    }
}

pub fn run(args: impl Iterator<Item = OsString>) -> Result<(), String> {
    let options = Options::parse(args)?;
    let reading = Instant::now();
    let input = options.read_html()?;
    let io_ms = ms(reading);
    if options.parser == Some(Parser::Gpu) {
        return raw::run(&options, input, io_ms);
    }
    let input_bytes = input.len();
    let start = Instant::now();
    let doc = document::parse(&input)?;
    let parse_ms = ms(start);
    drop(input);

    let pack = Instant::now();
    let atlas = atlas::HtmlAtlas::pack(&doc.nodes, doc.text.len())?;
    if options.root >= atlas.count {
        return Err(format!("No DOM node at index {}", options.root));
    }
    // The logical DOM survives in the typed image. The temporary parser output
    // can be released without affecting any query or the viewport.
    let doc = document::Document {
        nodes: Vec::new(),
        ..doc
    };
    let pack_ms = ms(pack);
    let raster_font = Instant::now();
    // Explicit parser modes use the same document-independent font resource
    // for a fair comparison. Preserve the original default font selection.
    let font = if options.parser == Some(Parser::Cpu) {
        font::Font::browser_set()?
    } else {
        font::Font::from_text(std::str::from_utf8(&doc.text).map_err(|e| e.to_string())?)?
    };
    let font_ms = ms(raster_font);
    let runtime = Instant::now();
    let context = Context::open(0)?;
    let (session, module) = os::html_module(&context)?;
    let context_ms = ms(runtime);
    let upload = Instant::now();
    let query = options.query.as_bytes();
    let page = gpu::Page::upload(&session, &atlas, &doc, &font, query)?;
    let upload_ms = ms(upload);
    let input_gpu_bytes = gpu::Page::input_bytes(&atlas, &doc, &font, query);
    let document_summary = format!(
        "document html_bytes={input_bytes} nodes={} text_bytes={} visible_rows={} atlas={}x{} typed_planes={} atlas_bytes={} h2d_bytes={input_gpu_bytes} device_buffer_bytes={} viewport={}x{}",
        atlas.count,
        doc.text.len(),
        doc.text_nodes.len(),
        atlas.pitch,
        atlas.height,
        atlas.layout.planes().len(),
        size_of_val(atlas.words.as_slice()),
        input_gpu_bytes + page.output_bytes(),
        draw::WIDTH,
        draw::HEIGHT,
    );
    // The graph retains only device addresses and the requested root/viewport.
    // The page and all allocations live until the graph is dropped.
    let program = unsafe { session.capture(|| page.render(options.scroll, options.root))? };
    let baseline = (options.samples != 0).then_some((atlas, doc, font));
    page.build_index()?;
    program.launch()?;
    session.wait_stream()?;
    let first_frame_ms = ms(start);
    println!("{document_summary}");
    println!(
        "first_frame_ms module={module} read={io_ms:.3} html_parse={parse_ms:.3} pack={pack_ms:.3} font={font_ms:.3} cuda_setup={context_ms:.3} gpu_alloc_upload={upload_ms:.3} in_memory_to_rgba={first_frame_ms:.3}",
    );
    let Some((mut atlas, doc, font)) = baseline else {
        println!("resident_frame_ready=true intermediate_d2h_bytes=0");
        if let Some(output) = options.frame.as_deref() {
            write_bmp(output, &page.pixels()?)?;
        }
        return Ok(());
    };
    let baseline = affinity::Baseline::new(CPU_CORES)?;
    let _serial_pin = baseline.pin_serial()?;
    let pool = &baseline.pool;
    let cpu_ids = baseline
        .cpu_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "cpu_affinity physical_cores={} logical_processors={} parallel_cores={} worker_logical_ids={cpu_ids}",
        baseline.host_cores,
        baseline.host_logical,
        baseline.cpu_ids.len(),
    );
    atlas.init_reference_rank();
    let tree = cpu::Tree {
        view: view(&atlas, &doc),
        count: atlas.count as usize,
    };
    let range = tree.subtree_range(options.root)?;
    let finder = Finder::new(query);
    let mut marks = vec![0u8; tree.count];
    let mut parallel_marks = vec![0u8; tree.count];
    measure_pair(
        "find",
        options.samples,
        &session,
        || tree.mark_matches(&finder, &mut marks, None),
        Some(|| tree.mark_matches(&finder, &mut parallel_marks, Some(pool))),
        || page.find(),
    )?;
    let scanned = measure_pair(
        "subtree_scan",
        options.samples,
        &session,
        || tree.subtree(range.clone(), None),
        Some(|| tree.subtree(range.clone(), Some(pool))),
        || page.subtree(options.root, range.len() as u32),
    )?;
    let selected = measure_pair(
        "subtree_indexed",
        options.samples,
        &session,
        || tree.indexed_subtree(black_box(options.root)),
        None::<fn() -> [u32; 3]>,
        || page.indexed_subtree(options.root),
    )?;
    let batch = page.subtree_batch()?;
    let mut subtrees = vec![0u32; tree.count * 3];
    let mut parallel_subtrees = vec![0u32; tree.count * 3];
    measure_pair(
        "all_subtrees",
        options.samples,
        &session,
        || tree.indexed_all(black_box(&mut subtrees), None),
        Some(|| tree.indexed_all(black_box(&mut parallel_subtrees), Some(pool))),
        || batch.launch(),
    )?
    .map_err(str::to_owned)?;
    let marks_for_frame = draw::Highlights {
        matches: &marks,
        root: options.root,
        subtree_nodes: selected[0],
    };
    let mut frame = cpu::Frame::new();
    let mut parallel_frame = cpu::Frame::new();
    measure_pair(
        "viewport_layout_and_paint",
        options.samples,
        &session,
        || {
            frame.draw(&tree, &font, options.scroll, &marks_for_frame, None);
            black_box(&frame.rgba);
        },
        Some(|| {
            parallel_frame.draw(&tree, &font, options.scroll, &marks_for_frame, Some(pool));
            black_box(&parallel_frame.rgba);
        }),
        || page.frame(options.scroll, options.root),
    )?;
    measure_gpu("build_text_rank", options.samples, &session, || {
        page.build_index()
    })?;
    measure_gpu("resident_render_program", options.samples, &session, || {
        program.launch()
    })?;
    if scanned != selected
        || marks != parallel_marks
        || subtrees != parallel_subtrees
        || frame.rgba != parallel_frame.rgba
    {
        return Err("The CPU reference implementations did not agree".into());
    }
    // The timed GPU program has completed. Compare the real device arrays
    // against a reference supplied to the GPU, returning only a status word.
    page.verify(
        &batch,
        gpu::Reference {
            selected,
            marks: &marks,
            subtrees: &subtrees,
            pixels: &frame.rgba,
        },
    )?;
    print_results(
        marks.iter().map(|&m| u32::from(m)).sum(),
        options.root,
        selected,
    );
    println!(
        "verification rgba_pixels_equal={} subtree_results_equal={} match_bytes_equal={} status_d2h_bytes=4",
        frame.rgba.len(),
        tree.count,
        marks.len(),
    );
    if let Some(output) = options.frame.as_deref() {
        write_bmp(output, &page.pixels()?)?;
    }
    Ok(())
}

fn view<'a>(atlas: &'a atlas::HtmlAtlas, doc: &'a document::Document) -> draw::DomView<'a> {
    draw::DomView {
        planes: &atlas.words,
        stride: atlas.stride as usize,
        pool: &doc.text,
        lines: &doc.text_nodes,
    }
}

fn print_results(matches: u32, root: u32, [nodes, text_nodes, text_bytes]: [u32; 3]) {
    println!(
        "verified_reference matches={matches} root={root} subtree_nodes={nodes} subtree_text_nodes={text_nodes} subtree_text_bytes={text_bytes}"
    );
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[derive(Default)]
struct Measurements {
    cpu1: Vec<f64>,
    cpu_parallel: Vec<f64>,
    gpu_device: Vec<f64>,
    gpu_wait: Vec<f64>,
}

impl Measurements {
    fn report(mut self, op: &str) {
        print!("warm_ms operation={op} samples={}", self.gpu_wait.len());
        for (stage, times) in [
            ("cpu1", &mut self.cpu1),
            ("cpu_physical", &mut self.cpu_parallel),
            ("gpu_cuda_events", &mut self.gpu_device),
            ("gpu_submit_wait", &mut self.gpu_wait),
        ] {
            if times.is_empty() {
                continue;
            }
            times.sort_by(f64::total_cmp);
            let middle = times.len() / 2;
            let median = (times[middle] + times[(times.len() - 1) / 2]) * 0.5;
            let p95 = times[(times.len() * 95).div_ceil(100) - 1];
            print!(" {stage}={median:.6}/{p95:.6}");
        }
        println!();
    }
}

fn measure_pair<T: Eq + std::fmt::Debug>(
    label: &str,
    samples: usize,
    session: &Session<'_>,
    mut cpu1: impl FnMut() -> T,
    mut cpu_parallel: Option<impl FnMut() -> T>,
    mut submit: impl FnMut() -> Result<(), String>,
) -> Result<T, String> {
    let mut measurements = Measurements::default();
    let mut result = None;
    for sample in 0..WARMUPS + samples {
        let time = Instant::now();
        let one = black_box(cpu1());
        let one_ms = ms(time);
        if sample >= WARMUPS {
            measurements.cpu1.push(one_ms);
        }
        if let Some(parallel) = cpu_parallel.as_mut() {
            let time = Instant::now();
            let many = black_box(parallel());
            let many_ms = ms(time);
            if many != one {
                return Err(format!(
                    "{label} mismatch: one core {one:?}, parallel CPU {many:?}"
                ));
            }
            if sample >= WARMUPS {
                measurements.cpu_parallel.push(many_ms);
            }
        }
        let (device, wait) = time_gpu(session, &mut submit)?;
        if sample >= WARMUPS {
            measurements.gpu_device.push(device);
            measurements.gpu_wait.push(wait);
        }
        result = Some(one);
    }
    measurements.report(label);
    result.ok_or_else(|| "No benchmark samples".into())
}

fn measure_gpu(
    label: &str,
    samples: usize,
    session: &Session<'_>,
    mut submit: impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    let mut measurements = Measurements::default();
    for sample in 0..WARMUPS + samples {
        let (device, wait) = time_gpu(session, &mut submit)?;
        if sample >= WARMUPS {
            measurements.gpu_device.push(device);
            measurements.gpu_wait.push(wait);
        }
    }
    measurements.report(label);
    Ok(())
}

fn time_gpu(
    session: &Session<'_>,
    submit: &mut impl FnMut() -> Result<(), String>,
) -> Result<(f64, f64), String> {
    let ((), device, _) = session.timed(&mut *submit)?;
    let time = Instant::now();
    submit()?;
    session.wait_stream()?;
    Ok((device, ms(time)))
}

fn write_bmp(path: &Path, pixels: &[u32]) -> Result<(), String> {
    const HEADER_BYTES: u32 = 54;
    let payload = size_of_val(pixels) as u32;
    let write = || -> io::Result<()> {
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(b"BM")?;
        for word in [
            HEADER_BYTES + payload,
            0,
            HEADER_BYTES,
            40,
            draw::WIDTH as u32,
            (-(draw::HEIGHT as i32)) as u32,
            1 | (32 << 16),
            0,
            payload,
            0,
            0,
            0,
            0,
        ] {
            file.write_all(&word.to_le_bytes())?;
        }
        for &rgba in pixels {
            let [r, g, b, _] = rgba.to_le_bytes();
            file.write_all(&[b, g, r, 0])?;
        }
        file.flush()
    };
    write().map_err(|e| format!("Could not write frame {}: {e}", path.display()))?;
    println!("frame {}", path.display());
    Ok(())
}
