//! A preorder DOM image. Cell (x, y) stores node y * pitch + x in every plane.
//! Only cells below count are nodes. Cell count holds the final text rank and
//! byte offset, so every exclusive subtree end has a readable prefix entry.

pub const NO_PARENT: u32 = u32::MAX;
pub const PARENT: usize = 0;
pub const END: usize = 1;
pub const DEPTH: usize = 2;
pub const TEXT_START: usize = 3;
pub const TEXT_LEN: usize = 4;
pub const KIND: usize = 5;
pub const BACKGROUND: usize = 6;
pub const TEXT_RANK: usize = 7;
pub const PLANE_COUNT: usize = 8;
pub const TEXT_KIND: u32 = 1;

#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub struct DomNode {
    pub parent: u32,
    /// Exclusive preorder boundary of this subtree, including for leaves.
    pub end: u32,
    pub depth: u32,
    pub text_start: u32,
    pub text_len: u32,
    pub kind: u32,
    pub background: u32,
}

/// Count a node once, even when the exact, case-sensitive bytes occur repeatedly.
/// The caller provides valid UTF-8 data and a UTF-8 query. Empty queries match nothing.
#[inline]
pub fn contains_text(text: &[u8], query: &[u8]) -> bool {
    let Some((&first, tail)) = query.split_first() else {
        return false;
    };
    if query.len() > text.len() {
        return false;
    }
    let last_start = text.len() - query.len();
    for (offset, &byte) in text[..=last_start].iter().enumerate() {
        if byte == first && text[offset + 1..offset + query.len()] == *tail {
            return true;
        }
    }
    false
}

#[cfg(not(target_arch = "nvptx64"))]
pub use host::HtmlAtlas;

#[cfg(not(target_arch = "nvptx64"))]
mod host {
    use super::super::atlas_layout::{Layout, Plane, U32};
    use super::*;

    pub struct HtmlAtlas {
        pub layout: Layout,
        pub words: Vec<u32>,
        pub pitch: u32,
        pub height: u32,
        pub stride: u32,
        pub count: u32,
    }

    impl HtmlAtlas {
        /// Pack an ordered forest. Text nodes own consecutive slices that cover the
        /// entire external pool in preorder. UTF-8 validity is the producer's contract.
        pub fn pack(nodes: &[DomNode], pool_len: usize) -> Result<Self, String> {
            let count = u32::try_from(nodes.len()).map_err(|_| "too many DOM nodes")?;
            let pool_len = u32::try_from(pool_len).map_err(|_| "text pool exceeds 4 GiB")?;
            let cells = count.checked_add(1).ok_or("atlas sentinel overflow")?;
            let pitch = cells.min(256);
            let height = cells.div_ceil(pitch);
            let stride = pitch.checked_mul(height).ok_or("atlas stride overflow")?;
            let planes = ['父', '终', '深', '始', '长', '类', '色', '序'].map(|role| Plane {
                role: role as u32,
                kind: U32,
            });
            let layout = Layout::new(&[pitch, height], &planes)
                .map_err(|code| format!("invalid DOM atlas dimensions (Galagern status {code})"))?;
            validate(nodes, count, pool_len)?;
            // Layout checked that the complete image fits its u32 byte addressing.
            let plane_words = stride as usize;
            let length = plane_words * PLANE_COUNT;
            let mut words = Vec::new();
            words
                .try_reserve_exact(length)
                .map_err(|_| "cannot allocate DOM atlas")?;
            words.resize(length, 0);
            for (index, node) in nodes.iter().enumerate() {
                words[PARENT * plane_words + index] = node.parent;
                words[END * plane_words + index] = node.end;
                words[DEPTH * plane_words + index] = node.depth;
                words[TEXT_START * plane_words + index] = node.text_start;
                words[TEXT_LEN * plane_words + index] = node.text_len;
                words[KIND * plane_words + index] = node.kind;
                words[BACKGROUND * plane_words + index] = node.background;
            }
            // TEXT_RANK stays zero until the GPU builds its index after upload.
            words[TEXT_START * plane_words + nodes.len()] = pool_len;
            Ok(Self {
                layout,
                words,
                pitch,
                height,
                stride,
                count,
            })
        }

        /// Populate the independent CPU benchmark's private copy after GPU upload.
        pub fn init_reference_rank(&mut self) {
            let stride = self.stride as usize;
            let mut rank = 0;
            for node in 0..self.count as usize {
                self.words[TEXT_RANK * stride + node] = rank;
                rank += u32::from(self.words[KIND * stride + node] == TEXT_KIND);
            }
            self.words[TEXT_RANK * stride + self.count as usize] = rank;
        }
    }

    fn validate(nodes: &[DomNode], count: u32, pool_len: u32) -> Result<(), String> {
        let mut ancestor = NO_PARENT;
        let mut total_text = 0u32;
        for (index, node) in nodes.iter().enumerate() {
            let index = index as u32;
            // Unwind once per completed node, with no stack allocation even for deep trees.
            while ancestor != NO_PARENT && nodes[ancestor as usize].end == index {
                ancestor = nodes[ancestor as usize].parent;
            }
            let (depth, boundary) = if ancestor == NO_PARENT {
                (0, count)
            } else {
                let parent = &nodes[ancestor as usize];
                (parent.depth + 1, parent.end)
            };
            if node.parent != ancestor
                || node.depth != depth
                || node.end <= index
                || node.end > boundary
            {
                return Err(format!("invalid preorder subtree at node {index}"));
            }
            if node.text_start != total_text || node.text_len > pool_len - total_text {
                return Err(format!("noncanonical text range at node {index}"));
            }
            if node.kind == TEXT_KIND {
                if node.end != index + 1 {
                    return Err(format!("text node {index} has children"));
                }
                total_text += node.text_len;
            } else if node.text_len != 0 {
                return Err(format!("element {index} has a text payload"));
            }
            ancestor = index;
        }
        if total_text != pool_len {
            return Err("unclaimed bytes at end of text pool".into());
        }
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "nvptx64")))]
mod tests {
    use super::*;

    fn leaf(text_start: u32, text_len: u32, end: u32) -> DomNode {
        DomNode {
            parent: NO_PARENT,
            end,
            depth: 0,
            text_start,
            text_len,
            kind: TEXT_KIND,
            background: 0,
        }
    }

    #[test]
    fn prefix_sentinel_crosses_a_full_atlas_row() {
        let nodes: Vec<_> = (0..256).map(|i| leaf(i / 2, i % 2, i + 1)).collect();
        let mut atlas = HtmlAtlas::pack(&nodes, 128).unwrap();
        assert_eq!((atlas.pitch, atlas.height, atlas.count), (256, 2, 256));
        let stride = atlas.stride as usize;
        assert!(
            atlas.words[TEXT_RANK * stride..]
                .iter()
                .all(|&rank| rank == 0)
        );
        atlas.init_reference_rank();
        for i in 0..=nodes.len() {
            assert_eq!(atlas.words[TEXT_RANK * stride + i], i as u32);
            assert_eq!(atlas.words[TEXT_START * stride + i], i as u32 / 2);
        }
        let empty = HtmlAtlas::pack(&[], 0).unwrap();
        assert_eq!(empty.words, vec![0; PLANE_COUNT]);
    }

    #[test]
    fn prefix_index_requires_unique_contiguous_byte_ownership() {
        let mut nodes = [leaf(0, 3, 1), leaf(3, 2, 2)];
        assert!(HtmlAtlas::pack(&nodes, 5).is_ok());
        assert!(HtmlAtlas::pack(&nodes, 6).is_err());
        nodes[1].text_start = 2;
        assert!(HtmlAtlas::pack(&nodes, 5).is_err());
        nodes[1].text_start = 4;
        assert!(HtmlAtlas::pack(&nodes, 6).is_err());
        nodes[1].kind = 0;
        nodes[1].text_len = 0;
        assert!(HtmlAtlas::pack(&nodes, 4).is_err());
    }
}
