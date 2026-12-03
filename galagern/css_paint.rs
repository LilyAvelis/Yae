//! Packed paint commands and integer pixel rules shared by host and device.

pub const WIDTH: usize = 1200;
pub const HEIGHT: usize = 820;
pub const TILE: usize = 32;
pub const WORDS: usize = 12;
pub fn glyph_dimensions(packed: u32) -> (usize, usize) {
    ((packed & 0xffff) as usize, (packed >> 16) as usize)
}

pub const SCROLL_MS: u32 = 145;

#[repr(C)]
pub struct ScrollState {
    pub from: u32,
    pub to: u32,
    pub start: u32,
    pub offset: u32,
}

const _: () = assert!(core::mem::size_of::<ScrollState>() == 16);

impl ScrollState {
    pub fn position(&self, now: u32) -> u32 {
        let remaining = i64::from(SCROLL_MS - now.saturating_sub(self.start).min(SCROLL_MS));
        let numerator = remaining * remaining * remaining;
        let denominator = i64::from(SCROLL_MS) * i64::from(SCROLL_MS) * i64::from(SCROLL_MS);
        let delta = i64::from(self.from) - i64::from(self.to);
        (i64::from(self.to) + delta * numerator / denominator) as u32
    }

    pub fn update(&mut self, target: Option<u32>, now: u32) {
        self.offset = self.position(now);
        if let Some(to) = target {
            self.from = self.offset;
            self.to = to;
            self.start = now;
        }
    }
}
#[cfg(any(test, target_arch = "nvptx64"))]
const CANVAS: u32 = 0xff_ff_ff_ff;

#[cfg(any(test, target_arch = "nvptx64"))]
pub struct PaintLists<'a> {
    pub tiles_x: usize,
    pub commands: &'a [u32],
    pub offsets: &'a [u32],
    pub indices: &'a [u32],
    pub coverage: &'a [u8],
    pub images: &'a [u32],
}

#[cfg(any(test, target_arch = "nvptx64"))]
impl PaintLists<'_> {
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> u32 {
        self.raster::<true>(x, y)
    }
    #[inline]
    fn tile(&self, x: usize, y: usize) -> &[u32] {
        let at = y / TILE * self.tiles_x + x / TILE;
        &self.indices[self.offsets[at] as usize..self.offsets[at + 1] as usize]
    }
    #[inline]
    pub fn raster<const OPAQUE: bool>(&self, x: usize, y: usize) -> u32 {
        let mut dst = if OPAQUE { CANVAS } else { 0 };
        for &index in self.tile(x, y) {
            dst = self.paint::<OPAQUE>(index, x as i32, y as i32, dst);
        }
        dst
    }
    #[inline]
    fn paint<const OPAQUE: bool>(&self, index: u32, x: i32, y: i32, dst: u32) -> u32 {
        let at = index as usize * WORDS;
        if x < self.commands[at + 4] as i32
            || y < self.commands[at + 5] as i32
            || x >= self.commands[at + 6] as i32
            || y >= self.commands[at + 7] as i32
        {
            return dst;
        }
        let rect = [
            self.commands[at] as i32,
            self.commands[at + 1] as i32,
            self.commands[at + 2] as i32,
            self.commands[at + 3] as i32,
        ];
        let mut color = self.commands[at + 8];
        let kind = self.commands[at + 9];
        let data = self.commands[at + 10];
        let extra = self.commands[at + 11];
        let mask = match kind {
            0 => rounded(rect, data as i32, x, y),
            1 => {
                let (width, height) = glyph_dimensions(extra);
                let offset = data as usize;
                glyph(
                    &self.coverage[offset..offset + width * height],
                    width,
                    height,
                    rect,
                    x,
                    y,
                )
            }
            2 => {
                let border = extra as i32;
                let inner = [
                    rect[0] + border,
                    rect[1] + border,
                    rect[2] - border,
                    rect[3] - border,
                ];
                let radius = corner_radius(rect, data as i32);
                rounded(rect, radius, x, y).saturating_sub(rounded(
                    inner,
                    (radius - border).max(0),
                    x,
                    y,
                ))
            }
            3 => {
                let height = (rect[3] - rect[1] - 1).max(1) as u32;
                let step = (y - rect[1]) as u32 * 255 / height;
                color = interpolate(color, extra, step);
                rounded(rect, data as i32, x, y)
            }
            4 => {
                let (width, height) = glyph_dimensions(extra);
                let u = (x - rect[0]) as usize * width / (rect[2] - rect[0]) as usize;
                let v = (y - rect[1]) as usize * height / (rect[3] - rect[1]) as usize;
                color = self.images[data as usize + v * width + u];
                255
            }
            _ => 0,
        };
        let alpha = (mask * (color >> 24) + 127) / 255;
        if alpha == 0 {
            return dst;
        }
        let rgb = interpolate(dst, color, alpha) & 0x00ffffff;
        let a = if OPAQUE {
            255
        } else {
            alpha + ((dst >> 24) * (255 - alpha) + 127) / 255
        };
        rgb | (a << 24)
    }
    pub fn animated_pixel(
        &self,
        x: usize,
        y: usize,
        layer: &LayerState,
        sample: (i32, u32),
        texture: &[u32],
    ) -> u32 {
        let (dx, opacity) = sample;
        let (px, py) = (x as i32, y as i32);
        let (sx, sy) = (px - layer.x - dx, py - layer.y);
        if opacity == 0
            || px < layer.clip[0]
            || py < layer.clip[1]
            || px >= layer.clip[2]
            || py >= layer.clip[3]
            || sx < 0
            || sy < 0
            || sx >= layer.width as i32
            || sy >= layer.height as i32
        {
            return self.pixel(x, y);
        }
        let src = texture[sy as usize * layer.width as usize + sx as usize];
        if src >> 24 == 0 {
            return self.pixel(x, y);
        }
        let mut dst = CANVAS;
        let list = self.tile(x, y);
        let mut pos = 0;
        while pos < list.len() && list[pos] < layer.order {
            dst = self.paint::<true>(list[pos], px, py, dst);
            pos += 1;
        }
        // Texture RGB already includes all child coverages. Applying layer
        // opacity once avoids double darkening where text overlaps its panel.
        let alpha = ((src >> 24) * opacity + 127) / 255;
        let channel = |shift: u32| {
            ((((src >> shift) & 255) * opacity + ((dst >> shift) & 255) * (255 - alpha) + 127)
                / 255)
                .min(255)
                << shift
        };
        dst = 0xff000000 | channel(0) | channel(8) | channel(16);
        for &index in &list[pos..] {
            dst = self.paint::<true>(index, px, py, dst);
        }
        dst
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub start: u32,
    pub duration: u32,
    pub from: i32,
    pub to: i32,
    pub alpha_from: u32,
    pub alpha_to: u32,
}
impl Motion {
    pub const STILL: Self = Self {
        start: 0,
        duration: 1,
        from: 0,
        to: 0,
        alpha_from: 255,
        alpha_to: 255,
    };
    pub fn sample(self, time: u32) -> (i32, u32) {
        let t = time.saturating_sub(self.start).min(self.duration) as i32;
        let d = self.duration as i32;
        let lerp = |a: i32, b: i32| {
            let v = (b - a) * t;
            a + (v + if v < 0 { -(d / 2) } else { d / 2 }) / d
        };
        (
            lerp(self.from, self.to),
            lerp(self.alpha_from as i32, self.alpha_to as i32) as u32,
        )
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LayerState {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub clip: [i32; 4],
    pub order: u32,
    pub motion: Motion,
}
impl LayerState {
    pub fn words(self) -> [u32; 15] {
        [
            self.x as u32,
            self.y as u32,
            self.width,
            self.height,
            self.clip[0] as u32,
            self.clip[1] as u32,
            self.clip[2] as u32,
            self.clip[3] as u32,
            self.order,
            self.motion.start,
            self.motion.duration,
            self.motion.from as u32,
            self.motion.to as u32,
            self.motion.alpha_from,
            self.motion.alpha_to,
        ]
    }
}
const _: () = assert!(core::mem::size_of::<LayerState>() == 15 * 4);

#[cfg(any(test, target_arch = "nvptx64"))]
fn corner_radius(rect: [i32; 4], radius: i32) -> i32 {
    radius.min((rect[2] - rect[0]).min(rect[3] - rect[1]) / 2)
}

#[cfg(any(test, target_arch = "nvptx64"))]
fn rounded(rect: [i32; 4], radius: i32, x: i32, y: i32) -> u32 {
    let [left, top, right, bottom] = rect;
    if x < left || x >= right || y < top || y >= bottom {
        return 0;
    }
    let radius = corner_radius(rect, radius);
    let dx = (left + radius - x).max(x + 1 - (right - radius));
    let dy = (top + radius - y).max(y + 1 - (bottom - radius));
    if dx <= 0 || dy <= 0 {
        return 255;
    }
    let (dx, dy, r) = (i64::from(dx) * 4, i64::from(dy) * 4, i64::from(radius) * 4);
    let inside = |a: i64, b: i64| ((dx - a).pow(2) + (dy - b).pow(2) <= r * r) as u32;
    (inside(1, 1) + inside(1, 3) + inside(3, 1) + inside(3, 3)) * 255 / 4
}

#[cfg(any(test, target_arch = "nvptx64"))]
fn glyph(coverage: &[u8], width: usize, height: usize, rect: [i32; 4], x: i32, y: i32) -> u32 {
    let w = (rect[2] - rect[0]) as usize;
    let h = (rect[3] - rect[1]) as usize;
    let x = (x - rect[0]) as usize;
    let y = (y - rect[1]) as usize;
    let coordinate = |p: usize, size: usize, span: usize, quarter: usize| {
        ((4 * p + quarter) * size * 64 / span)
            .saturating_sub(128)
            .min((size - 1) * 256)
    };
    let sample = |u, v| {
        bilinear(
            coverage,
            width,
            height,
            coordinate(x, width, w, u),
            coordinate(y, height, h, v),
        )
    };
    // Sample four points when minifying small text. Normal-sized text uses
    // a single bilinear lookup within its own tightly packed glyph.
    if width > 2 * w || height > 2 * h {
        (sample(1, 1) + sample(3, 1) + sample(1, 3) + sample(3, 3) + 2) / 4
    } else {
        sample(2, 2)
    }
}

#[cfg(any(test, target_arch = "nvptx64"))]
fn bilinear(coverage: &[u8], width: usize, height: usize, fx: usize, fy: usize) -> u32 {
    let (x, y) = (fx / 256, fy / 256);
    let (x1, y1) = ((x + 1).min(width - 1), (y + 1).min(height - 1));
    let texel = |x, y: usize| u32::from(coverage[y * width + x]);
    let (wx, wy) = ((fx % 256) as u32, (fy % 256) as u32);
    let a = texel(x, y) * (256 - wx) + texel(x1, y) * wx;
    let b = texel(x, y1) * (256 - wx) + texel(x1, y1) * wx;
    (a * (256 - wy) + b * wy + 32768) / 65536
}

#[cfg(any(test, target_arch = "nvptx64"))]
fn interpolate(from: u32, to: u32, step: u32) -> u32 {
    let channel = |shift: u32| {
        (((from >> shift & 255) * (255 - step) + (to >> shift & 255) * step + 127) / 255) << shift
    };
    channel(0) | channel(8) | channel(16) | channel(24)
}
