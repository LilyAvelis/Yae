use super::ROOT;
use rayon::prelude::*;

/// Each row is a depth-first preorder forest. Parent indices are row-local;
/// ROOT marks each root. Children occupy contiguous preorder subtrees.
pub(super) struct Fixture {
    pub(super) profile: &'static str,
    pub(super) size: usize,
    pub(super) batch: usize,
    pub(super) parents: Vec<u32>,
}

pub(super) fn fixture(profile: &'static str, size: usize, batch: usize) -> Fixture {
    let mut parents = Vec::with_capacity(size * batch);
    for row in 0..batch {
        let shape = match profile {
            "mixed" => ["balanced", "forest", "star", "random"][row % 4],
            other => other,
        };
        let mut children = vec![Vec::new(); size];
        let mut roots = vec![0];
        let mut state = 0x6a09e667f3bcc909u64.wrapping_add(row as u64);
        for child in 1..size {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let parent = match shape {
                "path" => child - 1,
                "star" => 0,
                "balanced" => (child - 1) / 2,
                "forest" if state.is_multiple_of(13) => {
                    roots.push(child);
                    continue;
                }
                _ => (state as usize) % child,
            };
            children[parent].push(child);
        }
        let first = parents.len();
        let mut visit: Vec<_> = roots.into_iter().rev().map(|node| (node, ROOT)).collect();
        while let Some((node, parent)) = visit.pop() {
            let index = (parents.len() - first) as u32;
            parents.push(parent);
            visit.extend(children[node].iter().rev().map(|&child| (child, index)));
        }
    }
    Fixture {
        profile,
        size,
        batch,
        parents,
    }
}

impl Fixture {
    pub(super) fn map<T: Send>(
        &self,
        parallel: bool,
        compute: impl Fn(&[u32], bool) -> Result<T, String> + Sync,
    ) -> Result<Vec<T>, String> {
        if parallel && self.batch > 1 {
            self.parents
                .par_chunks_exact(self.size)
                .map(|row| compute(row, false))
                .collect()
        } else {
            self.parents
                .chunks_exact(self.size)
                .map(|row| compute(row, parallel))
                .collect()
        }
    }
}
