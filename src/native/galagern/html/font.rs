//! Rasterize a compact coverage atlas from the installed Windows font.

use super::draw::{GLYPH_HEIGHT, GLYPH_SIZE, GLYPH_WIDTH};
use std::{ffi::c_void, ptr, slice};

const MAX_GLYPHS: usize = 2048;
const COLUMNS: usize = 64;

pub struct Font {
    pub codepoints: Vec<u32>,
    pub coverage: Vec<u8>,
}

impl Font {
    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut present = vec![false; 0x11_0000];
        present[32..127].fill(true);
        for ch in text.chars().filter(|ch| !ch.is_control()) {
            present[ch as usize] = true;
        }
        let mut codepoints = vec![0];
        codepoints.extend(
            present
                .iter()
                .enumerate()
                .filter_map(|(cp, &used)| used.then_some(cp as u32))
                .take(MAX_GLYPHS - 1),
        );
        Self::rasterize(codepoints)
    }

    /// A fixed input resource for the device parser. It is independent of the
    /// document bytes and uses the same fixed-size glyph cells as the CPU path.
    pub fn browser_set() -> Result<Self, String> {
        let codepoints = std::iter::once(0)
            .chain(0x20..=0x7e)
            .chain(0xa0..=0xff)
            .chain(0x400..=0x45f)
            .chain([
                0x2013, 0x2014, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2026, 0x2116,
            ])
            .chain([0x65e5, 0x672c, 0x8a9e, 0x1f40c])
            .collect();
        Self::rasterize(codepoints)
    }

    fn rasterize(codepoints: Vec<u32>) -> Result<Self, String> {
        let surface_width = COLUMNS * GLYPH_WIDTH;
        let surface_height = codepoints.len().div_ceil(COLUMNS) * GLYPH_HEIGHT;
        let (surface, pixels) = Surface::new(surface_width, surface_height)?;
        for (glyph, &cp) in codepoints.iter().enumerate() {
            let ch = if cp == 0 {
                '?'
            } else {
                char::from_u32(cp).unwrap_or('?')
            };
            surface.draw(
                ch,
                (glyph % COLUMNS) * GLYPH_WIDTH,
                (glyph / COLUMNS) * GLYPH_HEIGHT,
            )?;
        }
        // No other thread owns the DC or its DIB. Finish GDI's batched writes
        // before reading pixels directly from the mapped bitmap.
        if unsafe { GdiFlush() } == 0 {
            return Err("GDI did not finish drawing the font atlas".into());
        }
        let pixels = unsafe { slice::from_raw_parts(pixels, surface_width * surface_height * 4) };
        let mut coverage = Vec::with_capacity(codepoints.len() * GLYPH_SIZE);
        for glyph in 0..codepoints.len() {
            let left = (glyph % COLUMNS) * GLYPH_WIDTH;
            let top = (glyph / COLUMNS) * GLYPH_HEIGHT;
            for y in top..top + GLYPH_HEIGHT {
                for x in left..left + GLYPH_WIDTH {
                    coverage.push(pixels[(y * surface_width + x) * 4 + 2]);
                }
            }
        }
        Ok(Self {
            codepoints,
            coverage,
        })
    }
}

type Handle = *mut c_void;

#[repr(C)]
struct BitmapInfo {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bits: u16,
    compression: u32,
    image_size: u32,
    x_density: i32,
    y_density: i32,
    used: u32,
    important: u32,
}

#[repr(C)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(dc: Handle) -> Handle;
    fn CreateDIBSection(
        dc: Handle,
        info: *const BitmapInfo,
        usage: u32,
        bits: *mut *mut c_void,
        section: Handle,
        offset: u32,
    ) -> Handle;
    fn CreateFontW(
        height: i32,
        width: i32,
        escapement: i32,
        orientation: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strikeout: u32,
        charset: u32,
        out_precision: u32,
        clip_precision: u32,
        quality: u32,
        pitch_and_family: u32,
        face: *const u16,
    ) -> Handle;
    fn SelectObject(dc: Handle, object: Handle) -> Handle;
    fn SetBkMode(dc: Handle, mode: i32) -> i32;
    fn SetTextColor(dc: Handle, color: u32) -> u32;
    fn ExtTextOutW(
        dc: Handle,
        x: i32,
        y: i32,
        options: u32,
        rect: *const Rect,
        text: *const u16,
        count: u32,
        spacing: *const i32,
    ) -> i32;
    fn DeleteObject(object: Handle) -> i32;
    fn DeleteDC(dc: Handle) -> i32;
    fn GdiFlush() -> i32;
}

struct Surface {
    dc: Handle,
    bitmap: Handle,
    old_bitmap: Handle,
    font: Handle,
    old_font: Handle,
}

impl Surface {
    fn new(width: usize, height: usize) -> Result<(Self, *const u8), String> {
        let null = ptr::null_mut();
        let mut result = Self {
            dc: unsafe { CreateCompatibleDC(null) },
            bitmap: null,
            old_bitmap: null,
            font: null,
            old_font: null,
        };
        if result.dc.is_null() {
            return Err("GDI could not create the font device context".into());
        }
        let info = BitmapInfo {
            size: std::mem::size_of::<BitmapInfo>() as u32,
            width: width as i32,
            height: -(height as i32),
            planes: 1,
            bits: 32,
            compression: 0,
            image_size: 0,
            x_density: 0,
            y_density: 0,
            used: 0,
            important: 0,
        };
        let mut pixels = null;
        let face: Vec<u16> = "Consolas\0".encode_utf16().collect();
        // BI_RGB, DIB_RGB_COLORS, transparent text background, antialiased glyphs.
        unsafe {
            result.bitmap = CreateDIBSection(result.dc, &info, 0, &mut pixels, null, 0);
            result.font = CreateFontW(-16, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 4, 0, face.as_ptr());
            if result.bitmap.is_null() || pixels.is_null() || result.font.is_null() {
                return Err("GDI could not allocate the font atlas".into());
            }
            ptr::write_bytes(pixels.cast::<u8>(), 0, width * height * 4);
            result.old_bitmap = SelectObject(result.dc, result.bitmap);
            result.old_font = SelectObject(result.dc, result.font);
            if result.old_bitmap.is_null()
                || result.old_font.is_null()
                || SetBkMode(result.dc, 1) == 0
                || SetTextColor(result.dc, 0x00ff_ffff) == u32::MAX
            {
                return Err("GDI could not configure the font atlas".into());
            }
        }
        Ok((result, pixels.cast()))
    }

    fn draw(&self, ch: char, x: usize, y: usize) -> Result<(), String> {
        let mut units = [0u16; 2];
        let text = ch.encode_utf16(&mut units);
        let rect = Rect {
            left: x as i32,
            top: y as i32,
            right: (x + GLYPH_WIDTH) as i32,
            bottom: (y + GLYPH_HEIGHT) as i32,
        };
        const ETO_CLIPPED: u32 = 4;
        let drawn = unsafe {
            ExtTextOutW(
                self.dc,
                rect.left,
                rect.top,
                ETO_CLIPPED,
                &rect,
                text.as_ptr(),
                text.len() as u32,
                ptr::null(),
            )
        };
        if drawn == 0 {
            return Err("GDI could not rasterize a glyph".into());
        }
        Ok(())
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe {
            for (created, old) in [(self.font, self.old_font), (self.bitmap, self.old_bitmap)] {
                if !old.is_null() {
                    SelectObject(self.dc, old);
                }
                if !created.is_null() {
                    DeleteObject(created);
                }
            }
            if !self.dc.is_null() {
                DeleteDC(self.dc);
            }
        }
    }
}
