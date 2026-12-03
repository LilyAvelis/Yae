//! Decode the bounded HTML, stylesheet and thumbnail bundle in the renderer.

use super::{
    css::{ImageCell, Images},
    css_layout::ExternalStyles,
};
use html5ever::{ParseOpts, parse_document, tendril::TendrilSink, tree_builder::TreeBuilderOpts};
use scraper::{Html, HtmlTreeSink, Selector};
use std::ptr;
use windows::Win32::{
    Graphics::Imaging::*,
    System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
        CoUninitialize,
    },
};

const HTML_LIMIT: usize = 4 * 1024 * 1024;
const CSS_LIMIT: usize = 512 * 1024;
const IMAGE_LIMIT: usize = 2 * 1024 * 1024;
const MAX_HREF_BYTES: usize = 8192;
const MAX_STYLES: usize = 4;
const MAX_IMAGES: usize = 4;
pub(in super::super) const BUNDLE_LIMIT: usize = 24
    + HTML_LIMIT
    + CSS_LIMIT
    + (MAX_STYLES + MAX_IMAGES) * (8 + MAX_HREF_BYTES)
    + MAX_IMAGES * IMAGE_LIMIT;

pub(super) struct Document<'a> {
    pub markup: Html,
    pub styles: ExternalStyles<'a>,
    pub images: Images,
    pub title: String,
    pub html_bytes: usize,
    pub css_bytes: usize,
    pub stylesheets: u32,
    pub failed: u32,
}

fn take<'a>(input: &mut &'a [u8], length: usize) -> Result<&'a [u8], String> {
    let (part, rest) = input
        .split_at_checked(length)
        .ok_or("Truncated document bundle")?;
    *input = rest;
    Ok(part)
}

fn word(input: &mut &[u8]) -> Result<u32, String> {
    Ok(u32::from_le_bytes(take(input, 4)?.try_into().unwrap()))
}

fn record<'a>(input: &mut &'a [u8], limit: usize) -> Result<(&'a str, &'a [u8]), String> {
    let name = word(input)? as usize;
    let length = word(input)? as usize;
    if !(1..=MAX_HREF_BYTES).contains(&name) || length > limit {
        return Err("Invalid document resource length".into());
    }
    let name = std::str::from_utf8(take(input, name)?).map_err(|e| e.to_string())?;
    Ok((name, take(input, length)?))
}

pub(super) fn document(mut bytes: &[u8]) -> Result<Document<'_>, String> {
    if bytes.len() > BUNDLE_LIMIT || take(&mut bytes, 4)? != b"YWD2" {
        return Err("Invalid document bundle envelope".into());
    }
    let html_bytes = word(&mut bytes)? as usize;
    let css_bytes = word(&mut bytes)? as usize;
    let image_count = word(&mut bytes)? as usize;
    let stylesheets = word(&mut bytes)?;
    let failed = word(&mut bytes)?;
    if html_bytes == 0
        || html_bytes > HTML_LIMIT
        || css_bytes > CSS_LIMIT
        || image_count > MAX_IMAGES
        || stylesheets as usize > MAX_STYLES
        || image_count + stylesheets as usize + failed as usize > MAX_IMAGES + MAX_STYLES
    {
        return Err("Document resources exceed their limits".into());
    }
    let source = std::str::from_utf8(take(&mut bytes, html_bytes)?).map_err(|e| e.to_string())?;
    let mut styles = ExternalStyles::new();
    let mut remaining_css = css_bytes;
    for _ in 0..stylesheets {
        let (href, css) = record(&mut bytes, remaining_css)?;
        remaining_css -= css.len();
        let css = std::str::from_utf8(css).map_err(|e| e.to_string())?;
        if styles.insert(href, css).is_some() {
            return Err("Duplicate stylesheet in the document bundle".into());
        }
    }
    let mut files = Vec::new();
    for _ in 0..image_count {
        files.push(record(&mut bytes, IMAGE_LIMIT)?);
    }
    if remaining_css != 0 || !bytes.is_empty() {
        return Err("Unexpected document resource data".into());
    }
    let images = decode_images(&files).unwrap_or_default();
    let failed = failed + (image_count - images.cells.len()) as u32;
    let options = ParseOpts {
        tree_builder: TreeBuilderOpts {
            scripting_enabled: false,
            ..TreeBuilderOpts::default()
        },
        ..ParseOpts::default()
    };
    let markup = parse_document(HtmlTreeSink::new(Html::new_document()), options).one(source);
    let title: String = markup
        .select(&Selector::parse("head title").unwrap())
        .next()
        .into_iter()
        .flat_map(|el| el.text())
        .flat_map(str::chars)
        .filter(|c| !c.is_control())
        .take(160)
        .collect();
    let title = title.trim();
    let title = if title.is_empty() {
        "Страница"
    } else {
        title
    }
    .into();
    Ok(Document {
        markup,
        styles,
        images,
        title,
        html_bytes,
        css_bytes,
        stylesheets,
        failed,
    })
}

struct Apartment;
impl Drop for Apartment {
    fn drop(&mut self) {
        unsafe { CoUninitialize() };
    }
}

fn decode_images(files: &[(&str, &[u8])]) -> windows::core::Result<Images> {
    if files.is_empty() {
        return Ok(Images::default());
    }
    unsafe { CoInitializeEx(None, COINIT_MULTITHREADED).ok()? };
    let _apartment = Apartment;
    let factory: IWICImagingFactory =
        unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)? };
    let mut images = Images::default();
    for &(name, file) in files {
        if images.cells.contains_key(name) {
            continue;
        }
        if let Ok(Some(([width, height], bytes))) = decode_image(&factory, file) {
            let offset = images.pixels.len() as u32;
            images.pixels.extend(
                bytes
                    .chunks_exact(4)
                    .map(|p| u32::from_le_bytes(p.try_into().unwrap())),
            );
            images.cells.insert(
                name.to_owned(),
                ImageCell {
                    width,
                    height,
                    offset,
                },
            );
        }
    }
    Ok(images)
}

fn decode_image(
    factory: &IWICImagingFactory,
    bytes: &[u8],
) -> windows::core::Result<Option<([u32; 2], Vec<u8>)>> {
    let codec = if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        &CLSID_WICJpegDecoder
    } else if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        &CLSID_WICPngDecoder
    } else {
        return Ok(None);
    };
    unsafe {
        let stream = factory.CreateStream()?;
        stream.InitializeFromMemory(bytes)?;
        let decoder: IWICBitmapDecoder = CoCreateInstance(codec, None, CLSCTX_INPROC_SERVER)?;
        decoder.Initialize(&stream, WICDecodeMetadataCacheOnDemand)?;
        let frame = decoder.GetFrame(0)?;
        let (mut width, mut height) = (0, 0);
        frame.GetSize(&mut width, &mut height)?;
        if !(1..=1024).contains(&width) || !(1..=1024).contains(&height) {
            return Ok(None);
        }
        let converter = factory.CreateFormatConverter()?;
        converter.Initialize(
            &frame,
            &GUID_WICPixelFormat32bppRGBA,
            WICBitmapDitherTypeNone,
            None,
            0.,
            WICBitmapPaletteTypeCustom,
        )?;
        let mut pixels = vec![0; (width * height * 4) as usize];
        converter.CopyPixels(ptr::null(), width * 4, &mut pixels)?;
        Ok(Some(([width, height], pixels)))
    }
}
