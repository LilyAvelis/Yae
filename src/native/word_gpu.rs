use crate::cuda::native::{Buffer, Session};
use std::ffi::c_void;

pub(super) const SOURCE: &str = include_str!("../../word-search.cu");

/// A corpus remains on the device across searches; each result is returned as
/// ascending token positions. The reusable masks buffer is overwritten per call.
pub(super) struct Search<'a> {
    tokens: Option<Buffer<'a, u32>>,
    masks: Option<Buffer<'a, u32>>,
    len: u32,
}

impl<'a> Search<'a> {
    pub(super) fn new(g: &'a Session<'_>, ids: &[u32]) -> Result<Self, String> {
        let len = u32::try_from(ids.len())
            .map_err(|_| "Word corpus exceeds u32 token positions".to_owned())?;
        if len == 0 {
            return Ok(Self {
                tokens: None,
                masks: None,
                len,
            });
        }
        let words = ids.len().div_ceil(32);
        Ok(Self {
            tokens: Some(g.upload(ids)?),
            masks: Some(g.allocate(words)?),
            len,
        })
    }

    pub(super) fn find(&self, g: &Session<'_>, id: u32) -> Result<Vec<u32>, String> {
        let (Some(tokens_buffer), Some(mask_buffer)) = (&self.tokens, &self.masks) else {
            return Ok(Vec::new());
        };
        let kernel = g.kernel(c"word_match_masks")?;
        let mut tokens = tokens_buffer.address();
        let mut length = self.len;
        let mut needle = id;
        let mut masks = mask_buffer.address();
        let mut args: [*mut c_void; 4] = [
            (&mut tokens as *mut u64).cast(),
            (&mut length as *mut u32).cast(),
            (&mut needle as *mut u32).cast(),
            (&mut masks as *mut u64).cast(),
        ];
        let words = length.div_ceil(32);
        // Each warp writes its own complete mask, so no reset or atomics are needed.
        unsafe { g.launch(&kernel, [words.div_ceil(8), 1, 1], [256, 1, 1], &mut args)? };
        g.sync()?;
        let words = g.download(mask_buffer)?;
        let mut positions = Vec::new();
        for (index, mut mask) in words.into_iter().enumerate() {
            while mask != 0 {
                let bit = mask.trailing_zeros();
                positions.push((index as u32) * 32 + bit);
                mask &= mask - 1;
            }
        }
        Ok(positions)
    }
}
