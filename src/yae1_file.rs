use std::{fs::File, io::Read, path::Path};

const MAX_CELLS: usize = 1_048_576;
const HEADER: usize = 12;

pub struct Atlas(Vec<u8>);

impl Atlas {
    pub fn read(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|error| error.to_string())?;
        let mut header = [0; HEADER];
        file.read_exact(&mut header)
            .map_err(|_| "Incomplete YAE1 header")?;
        if &header[..4] != b"YAE1" {
            return Err("Invalid YAE1 magic".into());
        }
        let width = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let height = u32::from_le_bytes(header[8..].try_into().unwrap());
        let cells = u64::from(width) * u64::from(height);
        if !(1..=MAX_CELLS as u64).contains(&cells) {
            return Err("Invalid YAE1 dimensions (limit 1,048,576 cells)".into());
        }
        let length = HEADER + cells as usize * 8;
        if file.metadata().map_err(|e| e.to_string())?.len() != length as u64 {
            return Err("YAE1 dimensions do not match file length".into());
        }
        let mut bytes = vec![0; length];
        bytes[..HEADER].copy_from_slice(&header);
        file.read_exact(&mut bytes[HEADER..])
            .map_err(|e| e.to_string())?;
        if file.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("Unexpected trailing YAE1 data".into());
        }
        Ok(Self(bytes))
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}
#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn rejects_invalid_dimensions_magic_and_trailing_data() {
        for (magic, width, height, payload) in [
            (*b"YAE1", 0u32, 1u32, 8),
            (*b"YAE1", u32::MAX, u32::MAX, 0),
            (*b"YAE2", 1, 1, 8),
            (*b"YAE1", 1, 1, 7),
            (*b"YAE1", 1, 1, 9),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            file.write_all(&magic).unwrap();
            file.write_all(&width.to_le_bytes()).unwrap();
            file.write_all(&height.to_le_bytes()).unwrap();
            file.write_all(&vec![0; payload]).unwrap();
            assert!(Atlas::read(file.path()).is_err());
        }
    }
}
