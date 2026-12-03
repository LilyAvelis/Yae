use super::{
    Atlas, EM, FACE_COUNT, FAMILIES, Face, Glyph, MAX_COVERAGE_BYTES, MAX_GLYPH_DIM, MAX_SYMBOLS,
    Metrics, SYMBOL_EM, Symbols, charset,
};
use std::{os::windows::ffi::OsStrExt, path::PathBuf, ptr};
use windows::{
    Win32::Graphics::DirectWrite::{
        DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_FACE_TYPE_TRUETYPE, DWRITE_FONT_SIMULATIONS_NONE,
        DWriteCreateFactory, IDWriteFactory,
    },
    core::PCWSTR,
};
use windows_sys::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, AddFontResourceExW, CreateCompatibleDC, CreateFontW, DEFAULT_CHARSET,
    DeleteDC, DeleteObject, FIXED, FR_PRIVATE, FW_BOLD, FW_NORMAL, GDI_ERROR,
    GGI_MARK_NONEXISTING_GLYPHS, GGO_GLYPH_INDEX, GGO_GRAY8_BITMAP, GLYPHMETRICS, GetGlyphIndicesW,
    GetGlyphOutlineW, GetTextFaceW, GetTextMetricsW, HDC, HGDIOBJ, MAT2, OUT_TT_ONLY_PRECIS,
    RemoveFontResourceExW, SelectObject, TEXTMETRICW,
};

const ERROR: u32 = GDI_ERROR as u32;
const IDENTITY: MAT2 = MAT2 {
    eM11: FIXED { value: 1, fract: 0 },
    eM12: FIXED { value: 0, fract: 0 },
    eM21: FIXED { value: 0, fract: 0 },
    eM22: FIXED { value: 1, fract: 0 },
};

struct SelectedFont {
    em: u8,
    dc: HDC,
    font: HGDIOBJ,
    previous: HGDIOBJ,
}

impl SelectedFont {
    fn open(name: &str, bold: bool, italic: bool, em: i32) -> Result<Option<Self>, String> {
        let mut selected = Self {
            em: em as u8,
            dc: unsafe { CreateCompatibleDC(ptr::null_mut()) },
            font: ptr::null_mut(),
            previous: ptr::null_mut(),
        };
        if selected.dc.is_null() {
            return Err("Windows could not create a CSS font device context".into());
        }
        let face: Vec<_> = name.encode_utf16().chain([0]).collect();
        let weight = if bold { FW_BOLD } else { FW_NORMAL } as i32;
        unsafe {
            selected.font = CreateFontW(
                -em,
                0,
                0,
                0,
                weight,
                italic.into(),
                0,
                0,
                DEFAULT_CHARSET.into(),
                OUT_TT_ONLY_PRECIS.into(),
                0,
                ANTIALIASED_QUALITY.into(),
                0,
                face.as_ptr(),
            );
            if selected.font.is_null() {
                return Err(format!("Windows could not open the {name} font"));
            }
            selected.previous = SelectObject(selected.dc, selected.font);
        }
        if selected.previous.is_null() {
            return Err(format!("Windows could not select the {name} font"));
        }
        let mut actual = [0u16; 64];
        if unsafe { GetTextFaceW(selected.dc, actual.len() as i32, actual.as_mut_ptr()) } <= 0 {
            return Err(format!("Windows could not identify the {name} font"));
        }
        let actual = String::from_utf16_lossy(
            &actual[..actual.iter().position(|&n| n == 0).unwrap_or(actual.len())],
        );
        Ok(actual.eq_ignore_ascii_case(name).then_some(selected))
    }

    fn vertical_metrics(&self) -> Result<(u16, u16), String> {
        let mut metrics = TEXTMETRICW::default();
        if unsafe { GetTextMetricsW(self.dc, &mut metrics) } == 0 {
            return Err("Windows could not read CSS font metrics".into());
        }
        Ok((
            u16::try_from(metrics.tmAscent).map_err(|_| "Invalid font ascent")?,
            u16::try_from(metrics.tmDescent).map_err(|_| "Invalid font descent")?,
        ))
    }

    fn face(&self, codepoints: &[u16], coverage: &mut Vec<u8>) -> Result<Face, String> {
        let (ascent, descent) = self.vertical_metrics()?;
        let mut indices = vec![0u16; codepoints.len()];
        let result = unsafe {
            GetGlyphIndicesW(
                self.dc,
                codepoints.as_ptr(),
                codepoints.len() as i32,
                indices.as_mut_ptr(),
                GGI_MARK_NONEXISTING_GLYPHS,
            )
        };
        if result != codepoints.len() as u32 {
            return Err("Windows could not resolve CSS glyph indices".into());
        }
        let mut bitmap = Vec::new();
        let glyphs = indices
            .into_iter()
            .map(|index| self.glyph(index, &mut bitmap, coverage))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Face {
            ascent,
            descent,
            glyphs,
        })
    }

    fn glyph(
        &self,
        index: u16,
        bitmap: &mut Vec<u8>,
        coverage: &mut Vec<u8>,
    ) -> Result<Glyph, String> {
        if index == u16::MAX {
            return Ok(Glyph::MISSING);
        }
        let mut metrics = GLYPHMETRICS::default();
        let format = GGO_GRAY8_BITMAP | GGO_GLYPH_INDEX;
        // GDI reports the required stride-padded bitmap length and the ink
        // rectangle relative to the baseline before writing any pixels.
        let bytes = unsafe {
            GetGlyphOutlineW(
                self.dc,
                index.into(),
                format,
                &mut metrics,
                0,
                ptr::null_mut(),
                &IDENTITY,
            )
        };
        let edge = usize::from(MAX_GLYPH_DIM);
        if bytes == ERROR || bytes as usize > edge * (edge + 2) {
            return Err("Windows could not size a CSS glyph".into());
        }
        let copied = if bytes == 0 {
            0
        } else {
            bitmap.clear();
            bitmap.resize(bytes as usize, 0);
            unsafe {
                GetGlyphOutlineW(
                    self.dc,
                    index.into(),
                    format,
                    &mut metrics,
                    bytes,
                    bitmap.as_mut_ptr().cast(),
                    &IDENTITY,
                )
            }
        };
        if copied > bytes {
            return Err("Windows could not rasterize a CSS glyph".into());
        }
        // Use the returned bitmap metrics. GDI can reserve more bytes
        // during the size query than the bitmap's final rectangle requires.
        let (width, height) = (metrics.gmBlackBoxX as usize, metrics.gmBlackBoxY as usize);
        let stride = width.next_multiple_of(4);
        let mut glyph = Glyph {
            em: self.em,
            offset: coverage.len() as u32,
            width: u16::try_from(width).map_err(|_| "Invalid CSS glyph width")?,
            height: u16::try_from(height).map_err(|_| "Invalid CSS glyph height")?,
            left: i16::try_from(metrics.gmptGlyphOrigin.x)
                .map_err(|_| "Invalid CSS glyph origin")?,
            top: i16::try_from(metrics.gmptGlyphOrigin.y)
                .map_err(|_| "Invalid CSS glyph origin")?,
            advance: u16::try_from(metrics.gmCellIncX).map_err(|_| "Invalid CSS glyph advance")?,
        };
        if copied == 0 || width == 0 || height == 0 {
            glyph.width = 0;
            glyph.height = 0;
            return Ok(glyph);
        }
        if width > edge
            || height > edge
            || (copied as usize) < stride * height
            || coverage.len() + width * height > MAX_COVERAGE_BYTES
        {
            return Err("Windows CSS glyph exceeds the atlas bounds".into());
        }
        for row in bitmap[..stride * height].chunks_exact(stride) {
            coverage.extend(
                row[..width]
                    .iter()
                    .map(|&level| ((u32::from(level.min(64)) * 255 + 32) / 64) as u8),
            );
        }
        Ok(glyph)
    }
}

struct PrivateFont(Vec<u16>);

impl Drop for PrivateFont {
    fn drop(&mut self) {
        unsafe {
            RemoveFontResourceExW(self.0.as_ptr(), FR_PRIVATE, ptr::null_mut());
        }
    }
}

fn nerd_symbols(coverage: &mut Vec<u8>) -> Result<Symbols, String> {
    let Some(windows) = std::env::var_os("SystemRoot") else {
        return Ok(Symbols::default());
    };
    let path = PathBuf::from(windows).join("Fonts/JetBrainsMonoNerdFontMono-Regular.ttf");
    if !path.is_file() {
        return Ok(Symbols::default());
    }
    let wide: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    if unsafe { AddFontResourceExW(wide.as_ptr(), FR_PRIVATE, ptr::null_mut()) } == 0 {
        return Err("Windows could not load JetBrainsMono Nerd Font Mono".into());
    }
    let resource = PrivateFont(wide);
    let raster = SelectedFont::open("JetBrainsMono NFM", false, false, SYMBOL_EM)?
        .ok_or("Windows selected a different symbol face")?;
    let (ascent, descent) = raster.vertical_metrics()?;
    let codepoints: Vec<u32> = (0xe000..=0xf8ff)
        .chain(0xf0000..=0xffffd)
        .chain(0x100000..=0x10fffd)
        .collect();
    // Use the physical font's 32-bit cmap, including the supplementary
    // private-use planes that cannot fit in GDI's UCS-2 input.
    let mut indices = vec![0u16; codepoints.len()];
    unsafe {
        let factory: IDWriteFactory =
            DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).map_err(|e| e.to_string())?;
        let file = factory
            .CreateFontFileReference(PCWSTR(resource.0.as_ptr()), None)
            .map_err(|e| e.to_string())?;
        let face = factory
            .CreateFontFace(
                DWRITE_FONT_FACE_TYPE_TRUETYPE,
                &[Some(file)],
                0,
                DWRITE_FONT_SIMULATIONS_NONE,
            )
            .map_err(|e| e.to_string())?;
        face.GetGlyphIndices(
            codepoints.as_ptr(),
            codepoints.len() as u32,
            indices.as_mut_ptr(),
        )
        .map_err(|e| e.to_string())?;
    }
    let mut bitmap = Vec::new();
    let mut glyphs = Vec::new();
    for (cp, index) in codepoints
        .into_iter()
        .zip(indices)
        .filter(|(_, index)| *index != 0)
    {
        let glyph = raster.glyph(index, &mut bitmap, coverage)?;
        if glyph.has_ink() {
            if glyphs.len() == MAX_SYMBOLS {
                return Err("Nerd Font exceeds the symbol budget".into());
            }
            glyphs.push((cp, glyph));
        }
    }
    Ok(Symbols {
        ascent,
        descent,
        glyphs,
    })
}

impl Drop for SelectedFont {
    fn drop(&mut self) {
        unsafe {
            if !self.previous.is_null() {
                SelectObject(self.dc, self.previous);
            }
            if !self.font.is_null() {
                DeleteObject(self.font);
            }
            if !self.dc.is_null() {
                DeleteDC(self.dc);
            }
        }
    }
}

pub(super) fn rasterize() -> Result<Atlas, String> {
    let codepoints = charset();
    let mut faces = Vec::with_capacity(FACE_COUNT);
    let mut coverage = Vec::new();
    for (_, name) in FAMILIES {
        for italic in [false, true] {
            for bold in [false, true] {
                let face = if let Some(selected) = SelectedFont::open(name, bold, italic, EM)? {
                    selected.face(&codepoints, &mut coverage)?
                } else {
                    Face::missing(codepoints.len())
                };
                faces.push(face);
            }
        }
    }
    let symbols = nerd_symbols(&mut coverage)?;
    Ok(Atlas {
        metrics: Metrics {
            codepoints,
            faces,
            symbols,
        },
        coverage,
    })
}
