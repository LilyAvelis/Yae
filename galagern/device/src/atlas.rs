use super::abi::{INVALID, TOO_LARGE};

pub const MAX_RANK: usize = 8;
pub const MAX_PLANES: usize = 8;

pub const U8: u32 = 1;
pub const U16: u32 = 2;
pub const U32: u32 = 3;
pub const I32: u32 = 4;
pub const F32: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Plane {
    pub role: u32,
    pub kind: u32,
}

impl Plane {
    const EMPTY: Self = Self { role: 0, kind: 0 };

    fn width(&self) -> Result<u32, u32> {
        match self.kind {
            U8 => Ok(1),
            U16 => Ok(2),
            U32 | I32 | F32 => Ok(4),
            _ => Err(INVALID),
        }
    }
}

// A native Yae layout stores x first and keeps each role in a contiguous plane.
// Unused dimensions and planes must be zero for a canonical volume image.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Layout {
    pub(super) rank: u32,
    pub(super) plane_count: u32,
    pub(super) dimensions: [u32; MAX_RANK],
    pub(super) layers: [Plane; MAX_PLANES],
}

const _: () = {
    assert!(core::mem::size_of::<Plane>() == 8);
    assert!(core::mem::size_of::<Layout>() == 8 + 4 * MAX_RANK + 8 * MAX_PLANES);
    assert!(core::mem::align_of::<Layout>() == 4);
};

impl Layout {
    pub const EMPTY: Self = Self {
        rank: 0,
        plane_count: 0,
        dimensions: [0; MAX_RANK],
        layers: [Plane::EMPTY; MAX_PLANES],
    };

    pub fn new(dims: &[u32], planes: &[Plane]) -> Result<Self, u32> {
        if dims.len() > MAX_RANK || planes.len() > MAX_PLANES {
            return Err(TOO_LARGE);
        }
        let mut layout = Self::EMPTY;
        layout.rank = dims.len() as u32;
        layout.plane_count = planes.len() as u32;
        layout.dimensions[..dims.len()].copy_from_slice(dims);
        layout.layers[..planes.len()].copy_from_slice(planes);
        layout.measure()?;
        Ok(layout)
    }

    pub const fn linear(bytes: u32) -> Self {
        Self::linear_role(bytes, '值' as u32)
    }

    pub const fn program(bytes: u32) -> Self {
        Self::linear_role(bytes, '码' as u32)
    }

    const fn linear_role(bytes: u32, role: u32) -> Self {
        let mut result = Self::EMPTY;
        if bytes != 0 {
            result.rank = 1;
            result.plane_count = 1;
            result.dimensions[0] = bytes;
            result.layers[0] = Plane { role, kind: U8 };
        }
        result
    }

    pub fn valid(&self, data_len: usize) -> bool {
        self.measure()
            .is_ok_and(|(_, bytes)| bytes as usize == data_len)
    }

    pub fn dims(&self) -> &[u32] {
        self.dimensions
            .get(..self.rank as usize)
            .unwrap_or_default()
    }

    pub fn planes(&self) -> &[Plane] {
        self.layers
            .get(..self.plane_count as usize)
            .unwrap_or_default()
    }

    pub fn sample(&self, data: &[u8], coords: &[u32], plane: usize) -> Result<u32, u32> {
        let bytes = self.plane_bytes(data, plane)?;
        let dims = self.dims();
        if coords.len() != dims.len() {
            return Err(INVALID);
        }
        let mut slot = 0;
        for (&dim, &coord) in dims.iter().zip(coords).rev() {
            if coord >= dim {
                return Err(INVALID);
            }
            // The complete shape already fits in u32. Valid coordinates
            // keep each suffix index below that suffix's element count.
            slot = slot * dim + coord;
        }
        let width = self.layers[plane].width()? as usize;
        let start = slot as usize * width;
        let mut raw = [0; 4];
        raw[..width].copy_from_slice(&bytes[start..start + width]);
        Ok(u32::from_le_bytes(raw))
    }

    pub fn plane_bytes<'a>(&self, data: &'a [u8], index: usize) -> Result<&'a [u8], u32> {
        let (cells, bytes) = self.measure()?;
        if bytes as usize != data.len() {
            return Err(INVALID);
        }
        let plane = self.planes().get(index).ok_or(INVALID)?;
        let mut preceding_width = 0;
        for old in &self.layers[..index] {
            preceding_width += old.width()?;
        }
        let start = (cells * preceding_width) as usize;
        let len = (cells * plane.width()?) as usize;
        Ok(&data[start..start + len])
    }

    fn measure(&self) -> Result<(u32, u32), u32> {
        let rank = self.rank as usize;
        let count = self.plane_count as usize;
        if rank > MAX_RANK || count > MAX_PLANES {
            return Err(INVALID);
        }
        if rank == 0 || count == 0 {
            return if *self == Self::EMPTY {
                Ok((0, 0))
            } else {
                Err(INVALID)
            };
        }
        if self.dimensions[rank..].iter().any(|&dim| dim != 0)
            || self.layers[count..]
                .iter()
                .any(|&plane| plane != Plane::EMPTY)
        {
            return Err(INVALID);
        }
        let mut cells = 1u32;
        for &dim in self.dims() {
            if dim == 0 {
                return Err(INVALID);
            }
            cells = cells.checked_mul(dim).ok_or(TOO_LARGE)?;
        }
        let mut width = 0;
        for (index, plane) in self.planes().iter().enumerate() {
            if char::from_u32(plane.role).is_none()
                || self.layers[..index]
                    .iter()
                    .any(|old| old.role == plane.role)
            {
                return Err(INVALID);
            }
            width += plane.width()?;
        }
        let bytes = cells.checked_mul(width).ok_or(TOO_LARGE)?;
        Ok((cells, bytes))
    }
}
