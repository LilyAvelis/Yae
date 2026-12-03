use crate::html_atlas::{END, KIND, TEXT_KIND, TEXT_LEN, TEXT_RANK, TEXT_START};
use core::arch::asm;

// The scan kernels use complete warps and require cleared counters.
// Both indexed kernels overwrite their outputs directly.
#[inline(always)]
fn grid_threads() -> usize {
    let (blocks, threads): (u32, u32);
    unsafe {
        asm!("mov.u32 {blocks}, %nctaid.x;", "mov.u32 {threads}, %ntid.x;",
            blocks = out(reg32) blocks, threads = out(reg32) threads,
            options(pure, nomem, nostack));
    }
    blocks as usize * threads as usize
}

#[inline(always)]
unsafe fn plane(atlas: *const u32, stride: u32, field: usize, node: usize) -> u32 {
    unsafe { *atlas.add(field * stride as usize + node) }
}

// One warp owns 256 consecutive cells, including the final, non-text sentinel.
// The mask counts preceding text lanes without moving any counts to the CPU.
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_rank_tiles(
    atlas: *mut u32,
    stride: u32,
    count: u32,
    tiles: *mut u32,
) {
    let thread = crate::intrinsics::thread_index();
    let tile = thread / 32;
    let lane = thread % 32;
    let first = tile * 256;
    if first > count as usize {
        return;
    }
    let rank = unsafe { atlas.add(TEXT_RANK * stride as usize) };
    let preceding_lanes = (1u32 << lane) - 1;
    let mut tile_total = 0;
    for row in 0..8 {
        let node = first + row * 32 + lane;
        let is_text =
            node < count as usize && unsafe { plane(atlas, stride, KIND, node) } == TEXT_KIND;
        let mask: u32;
        unsafe {
            asm!(
                "{{ .reg .pred p; setp.ne.u32 p, {value}, 0; vote.sync.ballot.b32 {mask}, p, 0xffffffff; }}",
                mask = out(reg32) mask, value = in(reg32) u32::from(is_text),
                options(nomem, nostack)
            );
            if node <= count as usize {
                rank.add(node)
                    .write(tile_total + (mask & preceding_lanes).count_ones());
            }
        }
        tile_total += mask.count_ones();
    }
    if lane == 0 {
        unsafe { tiles.add(tile).write(tile_total) };
    }
}

// Exactly one 256-thread block. Each thread owns a disjoint interval of tile
// totals (at most 31 at the two-million-node input limit). Scan the interval
// sums across threads, then replace each tile total with its global offset.
// Eight slots after the totals share the eight warp sums across this block.
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_rank_offsets(tiles: *mut u32, tile_count: u32) {
    let thread = crate::intrinsics::thread_index();
    let lane = thread % 32;
    let warp = thread / 32;
    let tiles_len = tile_count as usize;
    let interval = tiles_len.div_ceil(256);
    let start = thread * interval;
    let end = (start + interval).min(tiles_len);
    let mut local = 0;
    for tile in start..end {
        local += unsafe { *tiles.add(tile) };
    }
    let mut inclusive = local;
    for distance in [1u32, 2, 4, 8, 16] {
        let previous: u32;
        unsafe {
            asm!("shfl.sync.up.b32 {previous}, {value}, {distance}, 0, 0xffffffff;",
                previous = out(reg32) previous, value = in(reg32) inclusive,
                distance = in(reg32) distance, options(nomem, nostack));
        }
        if lane >= distance as usize {
            inclusive += previous;
        }
    }
    let warp_sums = unsafe { tiles.add(tiles_len) };
    if lane == 31 {
        unsafe { warp_sums.add(warp).write(inclusive) };
    }
    unsafe { asm!("bar.sync 0;", options(nostack)) };
    let mut offset = inclusive - local;
    for earlier in 0..warp {
        offset += unsafe { *warp_sums.add(earlier) };
    }
    for tile in start..end {
        unsafe {
            let total = *tiles.add(tile);
            tiles.add(tile).write(offset);
            offset += total;
        }
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_rank_apply(
    atlas: *mut u32,
    stride: u32,
    count: u32,
    tiles: *const u32,
) {
    let mut node = crate::intrinsics::thread_index();
    let step = grid_threads();
    let rank = unsafe { atlas.add(TEXT_RANK * stride as usize) };
    while node <= count as usize {
        unsafe { *rank.add(node) += *tiles.add(node / 256) };
        node += step;
    }
}

#[inline(always)]
unsafe fn add_warp_total(index: usize, local: u32, output: *mut u32) {
    let total: u32;
    unsafe {
        asm!(
            "redux.sync.add.u32 {total}, {local}, 0xffffffff;",
            total = out(reg32) total, local = in(reg32) local, options(nomem, nostack)
        );
        if index % 32 == 0 && total != 0 {
            (*output.cast::<core::sync::atomic::AtomicU32>())
                .fetch_add(total, core::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[inline(always)]
unsafe fn matches_at(candidate: *const u8, query: *const u8, last: usize) -> bool {
    if unsafe { *candidate.add(last) != *query.add(last) } {
        return false;
    }
    for byte in 1..last {
        if unsafe { *candidate.add(byte) != *query.add(byte) } {
            return false;
        }
    }
    true
}

// Read four possible start bytes per aligned load. The zero-byte test may
// mark an adjacent byte because of a borrow; validate every marked lane.
#[inline(always)]
unsafe fn contains(text: *const u8, len: usize, query: *const u8, query_len: usize) -> bool {
    let last = query_len - 1;
    let first = unsafe { *query };
    let repeated = u32::from(first) * 0x01010101;
    let candidates = len - last;
    let mut offset = 0;
    let prefix = (text as usize).wrapping_neg() & 3;
    while offset < prefix.min(candidates) {
        let candidate = unsafe { text.add(offset) };
        if unsafe { *candidate == first && matches_at(candidate, query, last) } {
            return true;
        }
        offset += 1;
    }
    while candidates - offset >= 4 {
        let group = unsafe { text.add(offset) };
        let diffs = unsafe { *group.cast::<u32>() } ^ repeated;
        let mut mask = diffs.wrapping_sub(0x01010101) & !diffs & 0x80808080;
        while mask != 0 {
            let byte = (mask.trailing_zeros() / 8) as usize;
            let candidate = unsafe { group.add(byte) };
            if unsafe { *candidate == first && matches_at(candidate, query, last) } {
                return true;
            }
            mask &= mask - 1;
        }
        offset += 4;
    }
    while offset < candidates {
        let candidate = unsafe { text.add(offset) };
        if unsafe { *candidate == first && matches_at(candidate, query, last) } {
            return true;
        }
        offset += 1;
    }
    false
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_find(
    atlas: *const u32,
    stride: u32,
    count: u32,
    pool: *const u8,
    pool_len: u32,
    query: *const u8,
    query_len: u32,
    out: *mut u32,
    marks: *mut u8,
) {
    unsafe {
        find(
            atlas, stride, count, pool, pool_len, query, query_len, out, marks,
        )
    };
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_find_parsed(
    atlas: *const u32,
    stride: u32,
    pool: *const u8,
    query: *const u8,
    query_len: u32,
    marks: *mut u8,
    meta: *const u32,
) {
    if unsafe { *meta } == 0 {
        unsafe {
            find(
                atlas,
                stride,
                *meta.add(1),
                pool,
                *meta.add(2),
                query,
                query_len,
                core::ptr::null_mut(),
                marks,
            )
        };
    }
}

#[inline(always)]
unsafe fn find(
    atlas: *const u32,
    stride: u32,
    count: u32,
    pool: *const u8,
    pool_len: u32,
    query: *const u8,
    query_len: u32,
    out: *mut u32,
    marks: *mut u8,
) {
    let index = crate::intrinsics::thread_index();
    let step = grid_threads();
    let mut node = index;
    let mut local = 0u32;
    while node < count as usize {
        let mut matched = false;
        let len = unsafe { plane(atlas, stride, TEXT_LEN, node) };
        if query_len != 0 && len >= query_len {
            let start = unsafe { plane(atlas, stride, TEXT_START, node) };
            if start <= pool_len && len <= pool_len - start {
                let text = unsafe { pool.add(start as usize) };
                matched = unsafe { contains(text, len as usize, query, query_len as usize) };
            }
        }
        unsafe { marks.add(node).write(u8::from(matched)) };
        local += u32::from(matched);
        node += step;
    }
    if !out.is_null() {
        unsafe { add_warp_total(index, local, out) };
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_subtree(
    atlas: *const u32,
    stride: u32,
    count: u32,
    root: u32,
    out: *mut u32,
) {
    if root >= count {
        return;
    }
    let end = unsafe { plane(atlas, stride, END, root as usize) };
    if end <= root || end > count {
        return;
    }
    let index = crate::intrinsics::thread_index();
    let step = grid_threads();
    if index == 0 {
        unsafe { out.write(end - root) };
    }
    let mut node = root as usize + index;
    let mut text_nodes = 0;
    let mut text_bytes = 0;
    while node < end as usize {
        // The packer guarantees that element nodes have zero text length.
        text_nodes += (unsafe { plane(atlas, stride, KIND, node) } == TEXT_KIND) as u32;
        text_bytes += unsafe { plane(atlas, stride, TEXT_LEN, node) };
        node += step;
    }
    unsafe {
        add_warp_total(index, text_nodes, out.add(1));
        add_warp_total(index, text_bytes, out.add(2));
    }
}

// Both prefixes include a terminal entry at count. The byte prefix comes from
// the validated input, and the rank prefix is constructed on device.
#[inline(always)]
unsafe fn indexed_subtree(atlas: *const u32, stride: u32, count: u32, root: u32) -> [u32; 3] {
    if root >= count || count >= stride {
        return [0; 3];
    }
    let node = root as usize;
    let end = unsafe { plane(atlas, stride, END, node) };
    if end <= root || end > count {
        return [0; 3];
    }
    let boundary = end as usize;
    unsafe {
        [
            end - root,
            plane(atlas, stride, TEXT_RANK, boundary) - plane(atlas, stride, TEXT_RANK, node),
            plane(atlas, stride, TEXT_START, boundary) - plane(atlas, stride, TEXT_START, node),
        ]
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_subtree_indexed(
    atlas: *const u32,
    stride: u32,
    count: u32,
    root: u32,
    out: *mut u32,
) {
    if crate::intrinsics::thread_index() == 0 {
        unsafe {
            out.cast::<[u32; 3]>()
                .write(indexed_subtree(atlas, stride, count, root))
        };
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_subtree_parsed(
    atlas: *const u32,
    stride: u32,
    root: u32,
    out: *mut u32,
    meta: *mut u32,
) {
    if crate::intrinsics::thread_index() == 0 && unsafe { *meta } == 0 {
        let count = unsafe { *meta.add(1) };
        if root >= count {
            unsafe { *meta = 3 };
            return;
        }
        unsafe {
            out.cast::<[u32; 3]>()
                .write(indexed_subtree(atlas, stride, count, root))
        };
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_all_subtrees(
    atlas: *const u32,
    stride: u32,
    count: u32,
    out: *mut u32,
) {
    let mut node = crate::intrinsics::thread_index();
    let step = grid_threads();
    let output_stride = count as usize;
    while node < output_stride {
        unsafe {
            let [nodes, text_nodes, bytes] = indexed_subtree(atlas, stride, count, node as u32);
            out.add(node).write(nodes);
            out.add(output_stride + node).write(text_nodes);
            out.add(2 * output_stride + node).write(bytes);
        }
        node += step;
    }
}
