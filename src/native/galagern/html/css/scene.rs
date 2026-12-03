//! Validate paint commands and pack the CPU scene for upload.

use super::super::css_font::{MAX_GLYPH_DIM, Metrics};
use super::{DEFAULT_FRAME, MAX_COMMANDS, MAX_HEIGHT, MAX_HTML_BYTES, paint::*};
use std::collections::HashMap;

pub(super) const MAX_INDEX_ENTRIES: usize = 4_000_000;
pub(super) const MAX_TILE_ENTRIES: u32 = 256;
const MAX_COORDINATE: i32 = 1_000_000;
const MAX_GLYPH_EDGE: i32 = 8192;

pub(in super::super) struct Scene {
    pub width: u32,
    pub height: u32,
    pub commands: Vec<Paint>,
}

#[derive(Clone, Copy)]
pub(in super::super) struct ImageCell {
    pub width: u32,
    pub height: u32,
    pub offset: u32,
}

#[derive(Default)]
pub(in super::super) struct Images {
    pub cells: HashMap<String, ImageCell>,
    pub pixels: Vec<u32>,
}

pub(in super::super) struct Paint {
    pub rect: [i32; 4],
    pub clip: [i32; 4],
    pub color: u32,
    pub kind: u32,
    pub data: [u32; 2],
}

pub(in super::super) struct LayerPaint {
    pub id: String,
    pub order: usize,
    pub clip: [i32; 4],
    pub commands: Vec<Paint>,
}
#[derive(Clone, Copy)]
pub(in super::super) struct HitBox {
    pub owner: Option<usize>,
    pub rect: [i32; 4],
    pub clip: [i32; 4],
    pub moving: bool,
}
#[derive(Clone, Copy)]
pub(in super::super) struct LinkBox {
    pub href: usize,
    pub rect: [i32; 4],
    pub clip: [i32; 4],
}
#[derive(Default)]
pub(in super::super) struct Bindings {
    pub names: Vec<String>,
    pub boxes: Vec<HitBox>,
    pub layer: Option<LayerPaint>,
    pub hrefs: Vec<String>,
    pub links: Vec<LinkBox>,
}
pub(super) struct PreparedLayer {
    pub(super) id: String,
    pub(super) state: LayerState,
    pub(super) paint: Box<Prepared>,
}
static NEXT_SCENE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
pub(in super::super) struct Prepared {
    pub(super) frame: [u32; 2],
    pub(super) version: u64,
    pub(super) atlas_bytes: usize,
    pub(super) names: Vec<String>,
    pub(super) boxes: Vec<HitBox>,
    pub(super) layer: Option<PreparedLayer>,
    pub(super) commands: Vec<u32>,
    pub(super) offsets: Vec<u32>,
    pub(super) indices: Vec<u32>,
    pub(super) height: u32,
    pub(super) images: Vec<u32>,
    pub(super) hrefs: Vec<String>,
    pub(super) links: Vec<LinkBox>,
}

impl Prepared {
    pub(in super::super) fn compile(
        html: &[u8],
        fonts: &Metrics,
        atlas_bytes: usize,
    ) -> Result<Self, String> {
        if html.is_empty() || html.len() > MAX_HTML_BYTES {
            return Err("CSS HTML input exceeds its byte budget".into());
        }
        let scene = super::super::css_layout::compile(html, WIDTH as u32, HEIGHT as u32, fonts)?;
        Self::new(scene, atlas_bytes, DEFAULT_FRAME)
    }

    pub(in super::super) fn compile_desktop(
        doc: &scraper::Html,
        fonts: &Metrics,
        atlas_bytes: usize,
        frame: [u32; 2],
        images: Images,
        styles: &super::super::css_layout::ExternalStyles<'_>,
    ) -> Result<Self, String> {
        let (scene, bindings) = super::super::css_layout::compile_with_resources(
            doc,
            DEFAULT_FRAME,
            frame,
            fonts,
            None,
            true,
            Some(super::super::css_layout::Resources {
                images: &images.cells,
                styles,
            }),
        )?;
        let mut prepared = Self::new_with_images(scene, atlas_bytes, frame, images.pixels)?;
        prepared.names = bindings.names;
        prepared.boxes = bindings.boxes;
        prepared.links = bindings.links;
        prepared.hrefs = bindings.hrefs;
        Ok(prepared)
    }

    pub(in super::super) fn compile_dom(
        doc: &scraper::Html,
        fonts: &Metrics,
        atlas_bytes: usize,
        layer_id: Option<&str>,
        frame: [u32; 2],
    ) -> Result<Self, String> {
        let (scene, bindings) = super::super::css_layout::compile_dom(
            doc,
            DEFAULT_FRAME,
            frame,
            fonts,
            layer_id,
            true,
        )?;
        let mut page = Self::new(scene, atlas_bytes, frame)?;
        page.names = bindings.names;
        page.boxes = bindings.boxes;
        if let Some(mut group) = bindings.layer {
            if group.commands.len() + page.commands.len() / WORDS > MAX_COMMANDS {
                return Err("CSS layer exceeds command budget".into());
            }
            let mut bounds = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
            for op in &mut group.commands {
                if op
                    .rect
                    .iter()
                    .chain(&op.clip)
                    .any(|v| v.unsigned_abs() > MAX_COORDINATE as u32)
                {
                    return Err("CSS layer coordinate exceeds the supported range".into());
                }
                for axis in 0..2 {
                    op.clip[axis] = op.clip[axis].max(op.rect[axis]);
                    op.clip[axis + 2] = op.clip[axis + 2].min(op.rect[axis + 2]);
                    bounds[axis] = bounds[axis].min(op.clip[axis]);
                    bounds[axis + 2] = bounds[axis + 2].max(op.clip[axis + 2]);
                }
            }
            if group.commands.is_empty() {
                bounds = [0, 0, 1, 1]
            }
            let w = (bounds[2] - bounds[0]) as usize;
            let h = (bounds[3] - bounds[1]) as usize;
            if w == 0 || h == 0 || w > frame[0] as usize || h > 4096 || w * h > 4_000_000 {
                return Err("animated layer exceeds bounded texture size".into());
            }
            for op in &mut group.commands {
                for i in 0..4 {
                    op.rect[i] -= bounds[i % 2];
                    op.clip[i] -= bounds[i % 2];
                }
            }
            let paint = Box::new(Self::new(
                Scene {
                    width: frame[0],
                    height: h.max(frame[1] as usize) as u32,
                    commands: group.commands,
                },
                atlas_bytes,
                frame,
            )?);
            if paint.indices.len() + page.indices.len() > MAX_INDEX_ENTRIES {
                return Err("CSS layer exceeds tile index budget".into());
            }
            let state = LayerState {
                x: bounds[0],
                y: bounds[1],
                width: w as u32,
                height: h as u32,
                clip: group.clip,
                order: group.order as u32,
                motion: Motion::STILL,
            };
            page.layer = Some(PreparedLayer {
                id: group.id,
                state,
                paint,
            });
        }
        Ok(page)
    }
    pub(super) fn new(scene: Scene, atlas_bytes: usize, frame: [u32; 2]) -> Result<Self, String> {
        Self::new_with_images(scene, atlas_bytes, frame, Vec::new())
    }

    pub(super) fn new_with_images(
        mut scene: Scene,
        atlas_bytes: usize,
        frame: [u32; 2],
        images: Vec<u32>,
    ) -> Result<Self, String> {
        let [width, frame_height] = frame.map(|d| d as usize);
        let height = scene.height as usize;
        if scene.width as usize != width
            || !(1..=4096).contains(&width)
            || !(1..=4096).contains(&frame_height)
            || !(frame_height..=MAX_HEIGHT).contains(&height)
            || scene.commands.len() > MAX_COMMANDS
        {
            return Err("CSS scene exceeds its dimensions or command budget".into());
        }
        let tiles_x = width.div_ceil(TILE);
        let mut offsets = vec![0u32; height.div_ceil(TILE) * tiles_x + 1];
        let mut references = 0;
        for op in &mut scene.commands {
            if op.kind > 4
                || op
                    .rect
                    .iter()
                    .chain(&op.clip)
                    .any(|c| c.unsigned_abs() > MAX_COORDINATE as u32)
                || (matches!(op.kind, 0 | 2 | 3) && op.data[0] > MAX_COORDINATE as u32)
                || (op.kind == 2 && op.data[1] > MAX_COORDINATE as u32)
            {
                return Err("CSS paint command outside the supported range".into());
            }
            if op.kind == 1 {
                let (width, height) = glyph_dimensions(op.data[1]);
                if !(1..=usize::from(MAX_GLYPH_DIM)).contains(&width)
                    || !(1..=usize::from(MAX_GLYPH_DIM)).contains(&height)
                    || op.data[0] as usize + width * height > atlas_bytes
                    || op.rect[2] - op.rect[0] > MAX_GLYPH_EDGE
                    || op.rect[3] - op.rect[1] > MAX_GLYPH_EDGE
                {
                    return Err("CSS glyph exceeds its raster or atlas bounds".into());
                }
            }
            if op.kind == 4 {
                let (width, height) = glyph_dimensions(op.data[1]);
                let area = width * height;
                let end = (op.data[0] as usize).saturating_add(area);
                if width == 0 || height == 0 || end > images.len() {
                    return Err("CSS image exceeds its pixel buffer".into());
                }
            }
            op.clip = [
                op.rect[0].max(op.clip[0]).clamp(0, width as i32),
                op.rect[1].max(op.clip[1]).clamp(0, height as i32),
                op.rect[2].min(op.clip[2]).clamp(0, width as i32),
                op.rect[3].min(op.clip[3]).clamp(0, height as i32),
            ];
            for tile in covered_tiles(op.clip, tiles_x) {
                offsets[tile + 1] += 1;
                references += 1;
                if offsets[tile + 1] > MAX_TILE_ENTRIES || references > MAX_INDEX_ENTRIES {
                    return Err("CSS paint overlap exceeds its tile budget".into());
                }
            }
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut next = offsets[..offsets.len() - 1].to_vec();
        let mut indices = vec![0; references];
        let mut commands = Vec::with_capacity(scene.commands.len() * WORDS);
        for (index, op) in scene.commands.into_iter().enumerate() {
            for tile in covered_tiles(op.clip, tiles_x) {
                indices[next[tile] as usize] = index as u32;
                next[tile] += 1;
            }
            commands.extend(op.rect.map(|c| c as u32));
            commands.extend(op.clip.map(|c| c as u32));
            commands.extend([op.color, op.kind, op.data[0], op.data[1]]);
        }
        Ok(Self {
            frame,
            commands,
            offsets,
            indices,
            height: scene.height,
            version: NEXT_SCENE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            atlas_bytes,
            names: Vec::new(),
            boxes: Vec::new(),
            layer: None,
            images,
            hrefs: Vec::new(),
            links: Vec::new(),
        })
    }
}

fn covered_tiles(
    [left, top, right, bottom]: [i32; 4],
    tiles_x: usize,
) -> impl Iterator<Item = usize> {
    let columns = left as usize / TILE..(right as usize).div_ceil(TILE);
    let rows = top as usize / TILE..(bottom as usize).div_ceil(TILE);
    rows.filter(move |_| left < right && top < bottom)
        .flat_map(move |row| columns.clone().map(move |column| row * tiles_x + column))
}
