//! Windows font resources for CSS. Only metrics and coverage enter the worker.

use crate::cuda::native::{Buffer, Session};

mod windows;

const EM: i32 = 54;
const SYMBOL_EM: i32 = 32;
pub(super) const MAX_GLYPH_DIM: u16 = 128;
const VARIANTS: usize = 4;
const FACE_COUNT: usize = FAMILIES.len() * VARIANTS;
const GLYPH_BYTES: usize = 14;
const ABSENT: u32 = u32::MAX;
const MAX_COVERAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_SYMBOLS: usize = 16_384;
const SYMBOL_BYTES: usize = 4 + GLYPH_BYTES;
pub(in super::super) const MAX_PACKET_BYTES: usize = MAX_COVERAGE_BYTES + 512 * 1024;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Family {
    #[default]
    Segoe,
    Arial,
    Georgia,
    Consolas,
}

const FAMILIES: [(Family, &str); 4] = [
    (Family::Segoe, "Segoe UI"),
    (Family::Arial, "Arial"),
    (Family::Georgia, "Georgia"),
    (Family::Consolas, "Consolas"),
];

impl Family {
    pub(super) fn named(name: &str) -> Option<Self> {
        FAMILIES
            .iter()
            .find(|(_, label)| name.eq_ignore_ascii_case(label))
            .map(|(family, _)| *family)
    }

    fn variant(self, bold: bool, italic: bool) -> usize {
        self as usize * VARIANTS + usize::from(bold) + 2 * usize::from(italic)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct FamilyList {
    families: [Family; FAMILIES.len()],
    len: usize,
}

impl Default for FamilyList {
    fn default() -> Self {
        Self::single(Family::Segoe)
    }
}

impl FamilyList {
    pub(super) fn empty() -> Self {
        Self {
            families: [Family::Segoe; FAMILIES.len()],
            len: 0,
        }
    }

    pub(super) fn single(family: Family) -> Self {
        let mut list = Self::empty();
        list.push(family);
        list
    }

    pub(super) fn push(&mut self, family: Family) {
        if !self.families[..self.len].contains(&family) {
            self.families[self.len] = family;
            self.len += 1;
        }
    }

    fn iter(self) -> impl Iterator<Item = Family> {
        self.families.into_iter().take(self.len)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Glyph {
    em: u8,
    pub offset: u32,
    pub width: u16,
    pub height: u16,
    pub left: i16,
    pub top: i16,
    pub advance: u16,
}

impl Glyph {
    const MISSING: Self = Self {
        em: EM as u8,
        offset: ABSENT,
        width: 0,
        height: 0,
        left: 0,
        top: 0,
        advance: 0,
    };

    pub(super) fn has_ink(self) -> bool {
        self.width != 0 && self.height != 0
    }

    pub(super) fn scale(self, size: f32) -> f32 {
        size / f32::from(self.em)
    }

    pub(super) fn paint_data(self) -> [u32; 2] {
        [
            self.offset,
            u32::from(self.width) | (u32::from(self.height) << 16),
        ]
    }

    fn valid(self, bytes: usize) -> bool {
        if self.offset == ABSENT {
            return self.width == 0 && self.height == 0 && self.advance == 0;
        }
        let area = usize::from(self.width) * usize::from(self.height);
        self.width <= MAX_GLYPH_DIM
            && self.height <= MAX_GLYPH_DIM
            && (self.width == 0) == (self.height == 0)
            && self.left.unsigned_abs() <= MAX_GLYPH_DIM
            && self.top.unsigned_abs() <= MAX_GLYPH_DIM
            && self.advance <= MAX_GLYPH_DIM
            && self.offset as usize <= bytes.saturating_sub(area)
            && area <= bytes
    }

    fn encode(self, packet: &mut Vec<u8>) {
        packet.extend(self.offset.to_le_bytes());
        packet.extend(self.width.to_le_bytes());
        packet.extend(self.height.to_le_bytes());
        packet.extend(self.left.to_le_bytes());
        packet.extend(self.top.to_le_bytes());
        packet.extend(self.advance.to_le_bytes());
    }

    fn decode(bytes: &[u8], em: u8) -> Self {
        Self {
            em,
            offset: u32::from_le_bytes(bytes[..4].try_into().unwrap()),
            width: u16::from_le_bytes(bytes[4..6].try_into().unwrap()),
            height: u16::from_le_bytes(bytes[6..8].try_into().unwrap()),
            left: i16::from_le_bytes(bytes[8..10].try_into().unwrap()),
            top: i16::from_le_bytes(bytes[10..12].try_into().unwrap()),
            advance: u16::from_le_bytes(bytes[12..14].try_into().unwrap()),
        }
    }
}

struct Face {
    ascent: u16,
    descent: u16,
    glyphs: Vec<Glyph>,
}

impl Face {
    fn missing(count: usize) -> Self {
        Self {
            ascent: 0,
            descent: 0,
            glyphs: vec![Glyph::MISSING; count],
        }
    }
}

pub(super) struct Metrics {
    codepoints: Vec<u16>,
    faces: Vec<Face>,
    symbols: Symbols,
}

#[derive(Default)]
struct Symbols {
    ascent: u16,
    descent: u16,
    glyphs: Vec<(u32, Glyph)>,
}

fn private_use(cp: u32) -> bool {
    matches!(cp, 0xe000..=0xf8ff | 0xf0000..=0xffffd | 0x100000..=0x10fffd)
}

impl Metrics {
    pub(super) fn glyph(
        &self,
        families: FamilyList,
        bold: bool,
        italic: bool,
        ch: char,
    ) -> (Glyph, u16, u16) {
        if let Ok(index) = self
            .symbols
            .glyphs
            .binary_search_by_key(&(ch as u32), |s| s.0)
        {
            return (
                self.symbols.glyphs[index].1,
                self.symbols.ascent,
                self.symbols.descent,
            );
        }
        let index = u16::try_from(ch as u32)
            .ok()
            .and_then(|cp| self.codepoints.binary_search(&cp).ok());
        let select = |family: Family, index: usize, bold, italic| {
            let face = &self.faces[family.variant(bold, italic)];
            let glyph = face.glyphs[index];
            (glyph.offset != ABSENT).then_some((glyph, face.ascent, face.descent))
        };
        let stack = || {
            families
                .iter()
                .chain(FAMILIES.iter().map(|(family, _)| *family))
        };
        if let Some(value) =
            index.and_then(|index| stack().find_map(|family| select(family, index, bold, italic)))
        {
            return value;
        }
        let replacement = self.codepoints.binary_search(&(b'?' as u16)).unwrap();
        stack()
            .find_map(|family| select(family, replacement, bold, italic))
            .or_else(|| stack().find_map(|family| select(family, replacement, false, false)))
            .expect("font atlas has a validated replacement glyph")
    }

    #[cfg(test)]
    pub(super) fn test_pattern() -> Self {
        let codepoints = charset();
        let faces = (0..FACE_COUNT)
            .map(|_| Face {
                ascent: EM as u16,
                descent: 0,
                glyphs: codepoints
                    .iter()
                    .map(|&cp| Glyph {
                        em: EM as u8,
                        offset: u32::from(cp),
                        width: if cp == 32 { 0 } else { 30 },
                        height: if cp == 32 { 0 } else { 54 },
                        left: 0,
                        top: EM as i16,
                        advance: 30,
                    })
                    .collect(),
            })
            .collect();
        Self {
            codepoints,
            faces,
            symbols: Symbols::default(),
        }
    }
}

pub(in super::super) struct Atlas {
    metrics: Metrics,
    coverage: Vec<u8>,
}

fn charset() -> Vec<u16> {
    (0x20..=0x7e)
        .chain(0xa0..=0xff)
        .chain(0x100..=0x17f)
        .chain([0x0301])
        .chain(0x370..=0x3ff)
        .chain(0x400..=0x45f)
        .chain(0x1f00..=0x1fff)
        .chain([
            0x2013, 0x2014, 0x2018, 0x2019, 0x201c, 0x201d, 0x201e, 0x2020, 0x2022, 0x2026, 0x20ac,
            0x2116, 0x2191, 0x2212, 0xfffd,
        ])
        .collect()
}

impl Atlas {
    pub(in super::super) fn windows() -> Result<Self, String> {
        windows::rasterize()
    }

    pub(in super::super) fn encode(self) -> Vec<u8> {
        let symbols = self.metrics.symbols;
        let mut packet = Vec::with_capacity(
            FACE_COUNT * (4 + self.metrics.codepoints.len() * GLYPH_BYTES)
                + 8
                + symbols.glyphs.len() * SYMBOL_BYTES
                + self.coverage.len(),
        );
        for face in self.metrics.faces {
            packet.extend(face.ascent.to_le_bytes());
            packet.extend(face.descent.to_le_bytes());
            for glyph in face.glyphs {
                glyph.encode(&mut packet);
            }
        }
        packet.extend((symbols.glyphs.len() as u32).to_le_bytes());
        packet.extend(symbols.ascent.to_le_bytes());
        packet.extend(symbols.descent.to_le_bytes());
        for (codepoint, glyph) in symbols.glyphs {
            packet.extend(codepoint.to_le_bytes());
            glyph.encode(&mut packet);
        }
        packet.extend(self.coverage);
        packet
    }

    pub(super) fn decode(packet: &[u8]) -> Result<(Metrics, &[u8]), String> {
        let codepoints = charset();
        let face_bytes = 4 + codepoints.len() * GLYPH_BYTES;
        let (table, tail) = packet
            .split_at_checked(FACE_COUNT * face_bytes)
            .ok_or("Truncated CSS font atlas")?;
        let (header, tail) = tail
            .split_at_checked(8)
            .ok_or("Missing CSS symbol header")?;
        let count = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        let ascent = u16::from_le_bytes(header[4..6].try_into().unwrap());
        let descent = u16::from_le_bytes(header[6..8].try_into().unwrap());
        if count > MAX_SYMBOLS
            || ascent > MAX_GLYPH_DIM
            || descent > MAX_GLYPH_DIM
            || (count != 0 && ascent == 0)
        {
            return Err("Invalid CSS symbol font metrics".into());
        }
        let (records, coverage) = tail
            .split_at_checked(count * SYMBOL_BYTES)
            .ok_or("Truncated CSS symbol font")?;
        if coverage.is_empty() || coverage.len() > MAX_COVERAGE_BYTES {
            return Err("CSS font atlas exceeds its coverage bound".into());
        }
        let mut faces = Vec::with_capacity(FACE_COUNT);
        for face in table.chunks_exact(face_bytes) {
            let ascent = u16::from_le_bytes(face[..2].try_into().unwrap());
            let descent = u16::from_le_bytes(face[2..4].try_into().unwrap());
            let glyphs: Vec<_> = face[4..]
                .chunks_exact(GLYPH_BYTES)
                .map(|bytes| Glyph::decode(bytes, EM as u8))
                .collect();
            if ascent > MAX_GLYPH_DIM
                || descent > MAX_GLYPH_DIM
                || !glyphs.iter().all(|glyph| {
                    glyph.valid(coverage.len()) && (ascent != 0 || glyph.offset == ABSENT)
                })
            {
                return Err("Invalid CSS font metrics".into());
            }
            faces.push(Face {
                ascent,
                descent,
                glyphs,
            });
        }
        let mut glyphs = Vec::with_capacity(count);
        for record in records.chunks_exact(SYMBOL_BYTES) {
            let cp = u32::from_le_bytes(record[..4].try_into().unwrap());
            let glyph = Glyph::decode(&record[4..], SYMBOL_EM as u8);
            if !private_use(cp)
                || glyphs.last().is_some_and(|(previous, _)| cp <= *previous)
                || !glyph.has_ink()
                || !glyph.valid(coverage.len())
            {
                return Err("Invalid CSS symbol record".into());
            }
            glyphs.push((cp, glyph));
        }
        let index = codepoints.binary_search(&(b'?' as u16)).unwrap();
        if !faces
            .iter()
            .step_by(VARIANTS)
            .any(|face| face.glyphs[index].has_ink())
        {
            return Err("Missing CSS font replacement glyph".into());
        }
        let symbols = Symbols {
            ascent,
            descent,
            glyphs,
        };
        Ok((
            Metrics {
                codepoints,
                faces,
                symbols,
            },
            coverage,
        ))
    }
}

pub(in super::super) struct Resident<'a> {
    pub(super) metrics: Metrics,
    pub(super) coverage: Buffer<'a, u8>,
    pub(super) bytes: usize,
}

impl<'a> Resident<'a> {
    pub(in super::super) fn load(session: &Session<'a>, packet: &[u8]) -> Result<Self, String> {
        let (metrics, coverage) = Atlas::decode(packet)?;
        Ok(Self {
            metrics,
            coverage: session.upload(coverage)?,
            bytes: coverage.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn css_fonts_local_metrics_and_masks() {
        let mut packet = Atlas::windows().unwrap().encode();
        let (metrics, coverage) = Atlas::decode(&packet).unwrap();
        let at = |family, weight, italic, ch| {
            metrics
                .glyph(FamilyList::single(family), weight, italic, ch)
                .0
        };
        let roman = at(Family::Segoe, false, false, 'W');
        let substitute = at(Family::Segoe, false, false, '?').offset;
        for ch in ['\u{0301}', 'ō', 'ὀ', 'ώ', 'ύ', '†', '↑', '•'] {
            let glyph = at(Family::Segoe, false, false, ch);
            assert!(
                glyph.has_ink() && glyph.offset != substitute,
                "missing {ch:?}"
            );
        }
        if !metrics.symbols.glyphs.is_empty() {
            for ch in ['\u{f17c}', '\u{f0375}'] {
                let glyph = at(Family::Segoe, false, false, ch);
                assert!(
                    glyph.has_ink() && glyph.em == SYMBOL_EM as u8,
                    "missing {ch:?}"
                );
            }
        }
        let bold = at(Family::Segoe, true, false, 'W');
        let italic = at(Family::Segoe, false, true, 'W');
        assert!(at(Family::Segoe, false, false, 'i').advance < roman.advance);
        assert!(at(Family::Georgia, false, false, 'Ж').has_ink());
        assert_ne!(
            at(Family::Georgia, false, false, 'Ж').offset,
            at(Family::Georgia, false, false, '?').offset
        );
        assert_ne!(roman.offset, bold.offset);
        assert_ne!(roman.offset, italic.offset);
        assert_eq!(
            at(Family::Consolas, false, false, 'W').advance,
            at(Family::Consolas, false, false, 'i').advance
        );
        let area = usize::from(roman.width) * usize::from(roman.height);
        let mask = &coverage[roman.offset as usize..roman.offset as usize + area];
        assert!(mask.iter().any(|&a| a > 0 && a < 255));
        let invalid_offset = coverage.len() as u32 + 1;
        packet[4..8].copy_from_slice(&invalid_offset.to_le_bytes());
        assert!(Atlas::decode(&packet).is_err());
    }
}
