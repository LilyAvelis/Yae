//! A bounded, resident display list for the offscreen CSS renderer.

use super::{css_font::Resident, draw, gpu::arg};
use crate::cuda::native::{Buffer, Kernel, Session};

#[path = "../../../../galagern/css_paint.rs"]
mod paint;
use paint::*;

mod scene;
#[cfg(test)]
mod tests;

pub(super) use scene::{
    Bindings, HitBox, ImageCell, Images, LayerPaint, LinkBox, Paint, Prepared, Scene,
};
use scene::{MAX_INDEX_ENTRIES, PreparedLayer};

pub(in super::super) const MAX_HTML_BYTES: usize = 4 * 1024 * 1024;
const MAX_HEIGHT: usize = 262_144;
const MAX_COMMANDS: usize = 100_000;
const BLOCK: u32 = 256;
const DEFAULT_FRAME: [u32; 2] = [WIDTH as u32, HEIGHT as u32];
#[cfg(test)]
const TILES_X: usize = WIDTH.div_ceil(TILE);

const _: () = {
    assert!(WIDTH == draw::WIDTH && HEIGHT == draw::HEIGHT);
};

fn within(r: [i32; 4], x: i32, y: i32) -> bool {
    x >= r[0] && y >= r[1] && x < r[2] && y < r[3]
}

pub(super) struct Animation {
    pub start_ms: u32,
    pub duration_ms: u32,
    pub offsets: [i32; 2],
    pub opacity: [f32; 2],
}
struct ResidentLayer<'s, 'ctx> {
    kernel: Kernel<'s>,
    texture: Buffer<'ctx, u32>,
    params: Buffer<'ctx, u32>,
    state: std::cell::Cell<LayerState>,
    id: String,
}
impl<'s, 'ctx> ResidentLayer<'s, 'ctx> {
    fn upload(
        session: &'s Session<'ctx>,
        font: &Resident<'ctx>,
        layer: &PreparedLayer,
    ) -> Result<Self, String> {
        let s = layer.state;
        let prep = &layer.paint;
        let commands = session.upload(nonempty(&prep.commands))?;
        let offsets = session.upload(&prep.offsets)?;
        let indices = session.upload(nonempty(&prep.indices))?;
        let texture = session.allocate(s.width as usize * s.height as usize)?;
        let mut c = commands.address();
        let mut n = (prep.commands.len() / WORDS) as u32;
        let mut o = offsets.address();
        let mut i = indices.address();
        let mut ic = prep.indices.len() as u32;
        let mut f = font.coverage.address();
        let mut bytes = font.bytes as u32;
        let (mut w, mut h) = (s.width, s.height);
        let mut frame_width = prep.frame[0];
        let mut out = texture.address();
        let k = session.kernel(c"yae_css_layer_raster")?;
        let mut args = [
            arg(&mut c),
            arg(&mut n),
            arg(&mut o),
            arg(&mut i),
            arg(&mut ic),
            arg(&mut f),
            arg(&mut bytes),
            arg(&mut w),
            arg(&mut h),
            arg(&mut frame_width),
            arg(&mut out),
        ];
        unsafe {
            session.launch(
                &k,
                [(w * h).div_ceil(BLOCK), 1, 1],
                [BLOCK, 1, 1],
                &mut args,
            )
        }?;
        session.wait_stream()?;
        Ok(Self {
            kernel: session.kernel(c"yae_css_anim_paint")?,
            texture,
            params: session.upload(&s.words())?,
            state: std::cell::Cell::new(s),
            id: layer.id.clone(),
        })
    }
}
pub(super) struct Page<'s, 'ctx> {
    frame: [u32; 2],
    session: &'s Session<'ctx>,
    version: u64,
    capacity: [usize; 3],
    mutable: bool,
    last_patch: (usize, usize),
    names: Vec<String>,
    boxes: Vec<HitBox>,
    layer: Option<ResidentLayer<'s, 'ctx>>,
    layer_commands: u32,
    kernel: Kernel<'s>,
    commands: Buffer<'ctx, u32>,
    offsets: Buffer<'ctx, u32>,
    indices: Buffer<'ctx, u32>,
    coverage: &'s Buffer<'ctx, u8>,
    rgba: Buffer<'ctx, u32>,
    height: u32,
    command_count: u32,
    index_count: u32,
    coverage_bytes: u32,
    images: Option<Buffer<'ctx, u32>>,
    image_pixels: u32,
    hrefs: Vec<String>,
    links: Vec<LinkBox>,
    resident_bytes: u32,
    scroll: Option<SmoothScroll<'s, 'ctx>>,
}

struct SmoothScroll<'s, 'ctx> {
    kernel: Kernel<'s>,
    state: Buffer<'ctx, u32>,
    until: Option<u32>,
    pointer_offset: ScrollState,
    last_frame: u32,
}

impl<'s, 'ctx> SmoothScroll<'s, 'ctx> {
    fn update(&self, session: &Session<'ctx>, mut target: u32, mut now: u32) -> Result<(), String> {
        let mut state = self.state.address();
        let mut params = [arg(&mut state), arg(&mut target), arg(&mut now)];
        unsafe { session.launch(&self.kernel, [1, 1, 1], [1, 1, 1], &mut params) }
    }
}

impl<'s, 'ctx> Page<'s, 'ctx> {
    pub(super) fn upload(
        session: &'s Session<'ctx>,
        font: &'s Resident<'ctx>,
        prepared: &Prepared,
    ) -> Result<Self, String> {
        Self::upload_storage(session, font, prepared, false)
    }
    pub(super) fn upload_mutable(
        session: &'s Session<'ctx>,
        font: &'s Resident<'ctx>,
        prepared: &Prepared,
    ) -> Result<Self, String> {
        Self::upload_storage(session, font, prepared, true)
    }
    fn upload_storage(
        session: &'s Session<'ctx>,
        font: &'s Resident<'ctx>,
        prepared: &Prepared,
        mutable: bool,
    ) -> Result<Self, String> {
        if prepared.atlas_bytes != font.bytes {
            return Err("CSS prepared with different font atlas dimensions".into());
        }
        let cmds = prepared.commands.len();
        let offs = prepared.offsets.len();
        let idx = prepared.indices.len();
        let [width, height] = prepared.frame.map(|d| d as usize);
        let tiles_x = width.div_ceil(TILE);
        let reserve = |used: usize, min_spare: usize, maximum: usize| {
            if mutable {
                (used + min_spare.max(used / 2)).min(maximum).max(1)
            } else {
                used.max(1)
            }
        };
        let capacity = [
            reserve(cmds, 128 * WORDS, MAX_COMMANDS * WORDS),
            reserve(offs, 8 * tiles_x, MAX_HEIGHT.div_ceil(TILE) * tiles_x + 1),
            reserve(idx, 2048, MAX_INDEX_ENTRIES),
        ];
        let table = |data: &[u32], cap: usize| {
            let buffer = session.allocate(cap)?;
            if !data.is_empty() {
                session.write_range(&buffer, 0, data)?;
            }
            Ok::<_, String>(buffer)
        };
        let commands = table(&prepared.commands, capacity[0])?;
        let offsets = table(&prepared.offsets, capacity[1])?;
        let indices = table(&prepared.indices, capacity[2])?;
        let resident_bytes = 4 * (capacity.iter().sum::<usize>() + width * height) + font.bytes;
        let layer = prepared
            .layer
            .as_ref()
            .map(|l| ResidentLayer::upload(session, font, l))
            .transpose()?;
        let layer_commands = prepared
            .layer
            .as_ref()
            .map_or(0, |l| (l.paint.commands.len() / WORDS) as u32);
        let resident_bytes = resident_bytes
            + prepared
                .layer
                .as_ref()
                .map_or(0, |l| (l.state.width * l.state.height * 4) as usize + 60);
        let images = if prepared.images.is_empty() {
            None
        } else {
            Some(session.upload(&prepared.images)?)
        };
        let image_pixels = prepared.images.len() as u32;
        Ok(Self {
            frame: prepared.frame,
            session,
            version: prepared.version,
            mutable,
            capacity,
            last_patch: (0, 0),
            names: prepared.names.clone(),
            boxes: prepared.boxes.clone(),
            layer,
            layer_commands,
            kernel: session.kernel(c"yae_css_paint")?,
            commands,
            offsets,
            indices,
            coverage: &font.coverage,
            rgba: session.allocate(width * height)?,
            height: prepared.height,
            command_count: (prepared.commands.len() / WORDS) as u32,
            index_count: prepared.indices.len() as u32,
            coverage_bytes: font.bytes as u32,
            resident_bytes: resident_bytes as u32 + image_pixels * 4,
            images,
            image_pixels,
            links: prepared.links.clone(),
            hrefs: prepared.hrefs.clone(),
            scroll: None,
        })
    }

    pub(super) fn enable_smooth_scroll(&mut self) -> Result<(), String> {
        self.scroll = Some(SmoothScroll {
            kernel: self.session.kernel(c"yae_css_scroll")?,
            state: self.session.upload(&[0u32; 4])?,
            until: None,
            pointer_offset: ScrollState {
                from: 0,
                to: 0,
                start: 0,
                offset: 0,
            },
            last_frame: 0,
        });
        Ok(())
    }

    pub(super) fn scroll_to(&mut self, logical: u32, now: u32) -> Result<bool, String> {
        let target = self.scroll_pixels(logical);
        let Some(scroll) = &mut self.scroll else {
            return Ok(false);
        };
        scroll.update(self.session, target, now)?;
        scroll.pointer_offset.update(Some(target), now);
        scroll.until = Some(now.saturating_add(SCROLL_MS));
        Ok(true)
    }

    pub(super) fn render_scroll_frame(&mut self, now: u32) -> Result<bool, String> {
        let Some(scroll) = &mut self.scroll else {
            return Ok(false);
        };
        let Some(until) = scroll.until else {
            return Ok(false);
        };
        scroll.update(self.session, u32::MAX, now)?;
        scroll.last_frame = now;
        let state = scroll.state.address();
        let active = now < until;
        if !active {
            scroll.until = None;
        }
        self.render_frame(0, now, state)?;
        Ok(active)
    }

    pub(super) fn link_at(&self, x: u32, y: u32) -> Option<&str> {
        if x >= WIDTH as u32 || y >= HEIGHT as u32 {
            return None;
        }
        let offset = self.scroll.as_ref().map_or(0, |scroll| {
            scroll.pointer_offset.position(scroll.last_frame)
        });
        let x = (x * self.frame[0] / WIDTH as u32) as i32;
        let y = (y * self.frame[1] / HEIGHT as u32 + offset) as i32;
        self.links
            .iter()
            .rev()
            .find(|hit| within(hit.rect, x, y) && within(hit.clip, x, y))
            .map(|hit| self.hrefs[hit.href].as_str())
    }

    pub(super) fn anchor(&self, name: &str) -> Option<u32> {
        let id = self.names.iter().position(|candidate| candidate == name)?;
        let rect = self.boxes.iter().find(|hit| hit.owner == Some(id))?.rect;
        Some((u64::from(rect[1].max(0) as u32) * HEIGHT as u64 / u64::from(self.frame[1])) as u32)
    }

    /// Compare complete paint records and each destination tile's ordered index
    /// list. Only adjacent changed records are coalesced. Truncated tails are
    /// unreachable after publishing the new device-visible logical lengths.
    pub(super) fn patch_static(&mut self, old: &Prepared, new: &Prepared) -> Result<bool, String> {
        self.last_patch = (0, 0);
        if !self.mutable
            || self.version != old.version
            || new.frame != self.frame
            || new.atlas_bytes != self.coverage_bytes as usize
            || new.commands.len() > self.capacity[0]
            || new.offsets.len() > self.capacity[1]
            || new.indices.len() > self.capacity[2]
        {
            return Ok(false);
        }
        let next_layer = match (&old.layer, &new.layer, &self.layer) {
            (None, None, None) => None,
            (Some(old), Some(new), Some(resident))
                if old.id == new.id
                    && old.state.width == new.state.width
                    && old.state.height == new.state.height
                    && old.paint.commands == new.paint.commands =>
            {
                // The bitmap is unchanged. Its position, clip or paint order can
                // change with the surrounding layout while playback continues.
                let mut state = new.state;
                state.motion = resident.state.get().motion;
                Some((resident, state))
            }
            _ => return Ok(false),
        };
        // A driver failure partway through invalidates the snapshot. The
        // caller discards the document, and render refuses a partial table.
        self.version = 0;
        let mut stats = (0usize, 0usize);
        let mut submit = |buffer: &Buffer<'ctx, u32>, at: usize, words: &[u32]| {
            self.session.write_range(buffer, at, words)?;
            stats.0 += 1;
            stats.1 += words.len() * 4;
            Ok::<(), String>(())
        };
        let records = (0..new.commands.len())
            .step_by(WORDS)
            .map(|start| start..start + WORDS);
        changed_ranges(&old.commands, &new.commands, records, |at, data| {
            submit(&self.commands, at, data)
        })?;
        let offsets = (0..new.offsets.len()).map(|i| i..i + 1);
        changed_ranges(&old.offsets, &new.offsets, offsets, |at, data| {
            submit(&self.offsets, at, data)
        })?;
        let tiles = new
            .offsets
            .windows(2)
            .map(|ends| ends[0] as usize..ends[1] as usize);
        changed_ranges(&old.indices, &new.indices, tiles, |at, data| {
            submit(&self.indices, at, data)
        })?;
        if let Some((resident, state)) = next_layer {
            let words = state.words();
            if words != resident.state.get().words() {
                submit(&resident.params, 0, &words)?;
                resident.state.set(state);
            }
        }
        self.height = new.height;
        self.command_count = (new.commands.len() / WORDS) as u32;
        self.index_count = new.indices.len() as u32;
        self.names.clone_from(&new.names);
        self.boxes.clone_from(&new.boxes);
        self.last_patch = stats;
        self.version = new.version;
        Ok(true)
    }
    pub(super) fn last_patch(&self) -> (usize, usize) {
        self.last_patch
    }
    pub(super) fn hit_test(
        &self,
        x: i32,
        window_y: i32,
        scroll_y: u32,
        now_ms: u32,
    ) -> Option<&str> {
        if x < 0 || window_y < 0 || x >= WIDTH as i32 || window_y >= HEIGHT as i32 {
            return None;
        }
        let [width, height] = self.frame.map(|d| d as i32);
        let x = x * width / WIDTH as i32;
        let y = window_y * height / HEIGHT as i32 + self.scroll_pixels(scroll_y) as i32;
        let state = self.layer.as_ref().map(|l| l.state.get());
        for b in self.boxes.iter().rev() {
            let px = if b.moving {
                let s = state?;
                if !within(s.clip, x, y) {
                    continue;
                }
                x - s.motion.sample(now_ms).0
            } else {
                x
            };
            if within(b.clip, px, y) && within(b.rect, px, y) {
                return b.owner.map(|i| self.names[i].as_str());
            }
        }
        None
    }
    pub(super) fn start_animation(&self, id: &str, animation: Animation) -> Result<(), String> {
        let Animation {
            start_ms,
            duration_ms,
            offsets: [from_x, to_x],
            opacity: [from_opacity, to_opacity],
        } = animation;
        let layer = self
            .layer
            .as_ref()
            .filter(|l| l.id == id)
            .ok_or("animation target is not the resident layer")?;
        if !(1..=60000).contains(&duration_ms)
            || start_ms.checked_add(duration_ms).is_none()
            || from_x.unsigned_abs() > 4096
            || to_x.unsigned_abs() > 4096
            || !(0.0..=1.0).contains(&from_opacity)
            || !(0.0..=1.0).contains(&to_opacity)
        {
            return Err("animation parameters outside supported range".into());
        }
        let mut state = layer.state.get();
        state.motion = Motion {
            start: start_ms,
            duration: duration_ms,
            from: (from_x as f32 * self.frame[0] as f32 / WIDTH as f32).round() as i32,
            to: (to_x as f32 * self.frame[0] as f32 / WIDTH as f32).round() as i32,
            alpha_from: (from_opacity * 255.).round() as u32,
            alpha_to: (to_opacity * 255.).round() as u32,
        };
        self.session.write(&layer.params, &state.words())?;
        layer.state.set(state);
        Ok(())
    }
    pub(super) fn render(&self, y: u32) -> Result<(), String> {
        self.render_at(y, 0)
    }
    fn scroll_pixels(&self, logical: u32) -> u32 {
        ((u64::from(logical) * u64::from(self.frame[1]) / HEIGHT as u64)
            .min(u64::from(self.height - self.frame[1]))) as u32
    }

    pub(super) fn render_at(&self, y: u32, now_ms: u32) -> Result<(), String> {
        self.render_frame(y, now_ms, 0)
    }

    fn render_frame(&self, y: u32, mut now_ms: u32, mut scroll_state: u64) -> Result<(), String> {
        if self.version == 0 {
            return Err("CSS page invalidated by failed device update".into());
        }
        let mut y = self.scroll_pixels(y);
        let mut commands = self.commands.address();
        let mut offsets = self.offsets.address();
        let mut indices = self.indices.address();
        let mut coverage = self.coverage.address();
        let mut rgba = self.rgba.address();
        let mut command_count = self.command_count;
        let mut index_count = self.index_count;
        let mut coverage_bytes = self.coverage_bytes;
        let mut images = self.images.as_ref().map_or(0, Buffer::address);
        let mut image_pixels = self.image_pixels;
        let mut height = self.height;
        let [mut frame_width, mut frame_height] = self.frame;
        let grid = [(frame_width * frame_height).div_ceil(BLOCK), 1, 1];
        let mut args = [
            arg(&mut commands),
            arg(&mut command_count),
            arg(&mut offsets),
            arg(&mut indices),
            arg(&mut index_count),
            arg(&mut coverage),
            arg(&mut coverage_bytes),
            arg(&mut height),
            arg(&mut y),
            arg(&mut frame_width),
            arg(&mut frame_height),
            arg(&mut rgba),
            arg(&mut scroll_state),
            arg(&mut images),
            arg(&mut image_pixels),
        ];
        if let Some(layer) = &self.layer {
            let mut state = layer.params.address();
            let mut tex = layer.texture.address();
            let mut animated = [std::ptr::null_mut(); 18];
            animated[..15].copy_from_slice(&args);
            animated[15..].copy_from_slice(&[arg(&mut state), arg(&mut tex), arg(&mut now_ms)]);
            return unsafe {
                self.session
                    .launch(&layer.kernel, grid, [BLOCK, 1, 1], &mut animated)
            };
        }
        // The font atlas and page buffers are already in VRAM. A View only
        // submits scalar kernel parameters. Frame export is a separate call.
        unsafe {
            self.session
                .launch(&self.kernel, grid, [BLOCK, 1, 1], &mut args)
        }
    }

    pub(super) fn pixels(&self) -> Result<Vec<u32>, String> {
        if self.version == 0 {
            return Err("CSS page invalidated by failed device update".into());
        }
        self.session.download(&self.rgba)
    }

    pub(super) fn surface(&self) -> Result<&Buffer<'ctx, u32>, String> {
        if self.version == 0 {
            return Err("CSS page invalidated by failed device update".into());
        }
        Ok(&self.rgba)
    }

    pub(super) fn info(&self) -> [u32; 4] {
        [
            self.frame[0],
            self.height,
            self.command_count + self.layer_commands,
            self.resident_bytes,
        ]
    }
}

fn changed_ranges(
    old: &[u32],
    new: &[u32],
    units: impl Iterator<Item = std::ops::Range<usize>>,
    mut write: impl FnMut(usize, &[u32]) -> Result<(), String>,
) -> Result<(), String> {
    let mut pending: Option<std::ops::Range<usize>> = None;
    for unit in units.filter(|r| !r.is_empty()) {
        let changed = old.get(unit.clone()) != Some(&new[unit.clone()]);
        if changed {
            if let Some(span) = pending.as_mut() {
                span.end = unit.end;
            } else {
                pending = Some(unit);
            }
        } else if let Some(span) = pending.take() {
            write(span.start, &new[span])?;
        }
    }
    if let Some(span) = pending {
        write(span.start, &new[span])?;
    }
    Ok(())
}
fn nonempty(words: &[u32]) -> &[u32] {
    if words.is_empty() { &[0] } else { words }
}
