use super::native::with_gpu;
use std::time::{Duration, Instant};

pub struct Run {
    pub final_frame: Vec<u32>,
    pub frames: Vec<Vec<u32>>,
    pub upload: Duration,
    pub update: Duration,
    pub download: Duration,
    pub launches: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Replay {
    None,
    PerFrame,
    Batched,
}

/// Recover the coefficients of a homogeneous linear rule from its truth table.
pub fn linear_taps(rule: u8) -> Option<u32> {
    (0u32..8).find(|taps| {
        (0u32..8).all(|input| u32::from((rule >> input) & 1) == (input & taps).count_ones() % 2)
    })
}

pub fn run(
    expression: &str,
    initial: &[u32],
    stride: u32,
    generations: usize,
    replay: Replay,
    taps: Option<u32>,
) -> Result<Run, String> {
    if !(1..=512).contains(&stride)
        || initial.is_empty()
        || !initial.len().is_multiple_of(stride as usize)
        || initial.len() / stride as usize > 16_384
    {
        return Err("Expected a nonempty packed rectangular field".into());
    }
    let source = include_str!("../../field.cu").replace("YAE_EXPRESSION", expression);
    let grid = [
        stride.div_ceil(32),
        (initial.len() as u32 / stride).div_ceil(4),
        1,
    ];
    with_gpu(&source, |gpu| {
        let mut current = gpu.allocate::<u32>(initial.len())?;
        let history_words = initial
            .len()
            .checked_mul(generations)
            .ok_or("Replay size overflow")?;
        if replay != Replay::None
            && history_words
                .checked_add(initial.len())
                .is_none_or(|total| total > 8_000_000)
        {
            return Err("Replay is too large. Use a smaller field or fewer generations.".into());
        }
        let batched = replay == Replay::Batched && history_words != 0;
        let mut next = gpu.allocate::<u32>(if batched {
            history_words
        } else {
            initial.len()
        })?;
        let start = Instant::now();
        gpu.write(&current, initial)?;
        let upload = start.elapsed();
        let taps = taps.filter(|_| replay == Replay::None);
        let kernel = gpu.kernel(if taps.is_some() {
            c"field_linear_jump"
        } else {
            c"field_step"
        })?;
        let mut frames = Vec::new();
        if replay != Replay::None {
            frames.push(initial.to_vec());
        }
        let width = stride * 32;
        // Over GF(2), raising the sum of the taps to 2^k doubles each
        // shift without cross terms. Compose only the set bits of time.
        let jumps: Vec<u32> = if taps.is_some() {
            let mut distance = 1;
            let mut pending = generations;
            let mut jumps = Vec::with_capacity(generations.count_ones() as usize);
            while pending != 0 {
                if pending & 1 != 0 {
                    jumps.push(distance);
                }
                pending >>= 1;
                distance = distance * 2 % width;
            }
            jumps
        } else {
            Vec::new()
        };
        let launches = if taps.is_some() {
            jumps.len()
        } else {
            generations
        };
        let start = Instant::now();
        for i in 0..launches {
            let mut src = current.address();
            let mut dst = next.address();
            if batched {
                let frame_bytes = size_of_val(initial) as u64;
                dst += i as u64 * frame_bytes;
                if i != 0 {
                    src = dst - frame_bytes;
                }
            }
            let mut row_words = stride;
            let mut rows = initial.len() as u32 / stride;
            let mut selected_taps = taps.unwrap_or_default();
            let mut distance = jumps.get(i).copied().unwrap_or_default();
            let mut args = [
                std::ptr::from_mut(&mut src).cast(),
                std::ptr::from_mut(&mut dst).cast(),
                std::ptr::from_mut(&mut row_words).cast(),
                std::ptr::from_mut(&mut rows).cast(),
                std::ptr::from_mut(&mut selected_taps).cast(),
                std::ptr::from_mut(&mut distance).cast(),
            ];
            let arity = if taps.is_some() { 6 } else { 4 };
            // The grid covers the packed rectangle. The kernel guards both
            // dimensions and reads only from the disjoint previous frame.
            unsafe { gpu.launch(&kernel, grid, [32, 4, 1], &mut args[..arity])? };
            if !batched {
                std::mem::swap(&mut current, &mut next);
            }
            if replay == Replay::PerFrame {
                frames.push(gpu.download(&current)?);
            }
        }
        gpu.sync()?;
        let update = start.elapsed();
        let start = Instant::now();
        if batched {
            let words = gpu.download(&next)?;
            frames.extend(words.chunks_exact(initial.len()).map(<[u32]>::to_vec));
        }
        let final_frame = match frames.last() {
            Some(frame) => frame.clone(),
            None => gpu.download(&current)?,
        };
        Ok(Run {
            final_frame,
            frames,
            upload,
            update,
            download: start.elapsed(),
            launches,
        })
    })
}
