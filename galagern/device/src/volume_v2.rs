pub const NODE_COUNT: usize = 128;
pub const PACKAGE_COUNT: usize = 8;
pub const PAYLOAD_BYTES: usize = 20 + NODE_COUNT * 5384 + 4 + PACKAGE_COUNT * 396;

/// The v2 field sequence is shared by the reader and writer, independently
/// of the offsets chosen by Rust for device state.
pub trait Fields {
    fn bytes(&mut self, field: &mut [u8]);
    fn word(&mut self, field: &mut u32) {
        let mut bytes = field.to_le_bytes();
        self.bytes(&mut bytes);
        *field = u32::from_le_bytes(bytes);
    }
    fn words(&mut self, fields: &mut [u32]) {
        for field in fields {
            self.word(field);
        }
    }
}

pub struct Writer<'a>(pub &'a mut [u8]);
impl Fields for Writer<'_> {
    fn bytes(&mut self, field: &mut [u8]) {
        let (target, rest) = core::mem::take(&mut self.0).split_at_mut(field.len());
        target.copy_from_slice(field);
        self.0 = rest;
    }
}

pub struct Reader<'a>(pub &'a [u8]);
impl Fields for Reader<'_> {
    fn bytes(&mut self, field: &mut [u8]) {
        let (source, rest) = self.0.split_at(field.len());
        field.copy_from_slice(source);
        self.0 = rest;
    }
}

impl crate::atlas::Layout {
    pub(crate) fn v2(&mut self, io: &mut impl crate::volume_v2::Fields) {
        const { assert!(crate::atlas::MAX_RANK == 8 && crate::atlas::MAX_PLANES == 8) };
        io.word(&mut self.rank);
        io.word(&mut self.plane_count);
        io.words(&mut self.dimensions);
        for layer in &mut self.layers {
            io.word(&mut layer.role);
            io.word(&mut layer.kind);
        }
    }
}
