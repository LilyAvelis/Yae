use crate::{html_atlas as atlas, intrinsics::thread_index};
use core::{ptr, slice};

#[path = "../../html_draw.rs"]
mod draw;
use draw::*;

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_layout(
    planes: *const u32,
    stride: u32,
    pool: *const u8,
    pool_len: u32,
    lines: *const u32,
    line_count: u32,
    scroll: u32,
    codepoints: *const u32,
    glyph_count: u32,
    marks: *const u8,
    count: u32,
    root: u32,
    subtree: *const u32,
    rows: *mut u32,
    glyphs: *mut u32,
) {
    unsafe {
        layout(
            planes,
            stride,
            pool,
            pool_len,
            lines,
            line_count,
            scroll,
            codepoints,
            glyph_count,
            marks,
            count,
            root,
            subtree,
            rows,
            glyphs,
        )
    };
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_layout_parsed(
    planes: *const u32,
    stride: u32,
    pool: *const u8,
    lines: *const u32,
    scroll: u32,
    codepoints: *const u32,
    glyph_count: u32,
    marks: *const u8,
    root: u32,
    subtree: *const u32,
    rows: *mut u32,
    glyphs: *mut u32,
    meta: *const u32,
) {
    if unsafe { *meta } != 0 {
        let row = thread_index();
        if row < ROWS {
            unsafe {
                rows.add(row * ROW_WORDS).write_bytes(0, ROW_WORDS);
                glyphs.add(row * COLS).write_bytes(0, COLS);
            }
        }
        return;
    }
    unsafe {
        layout(
            planes,
            stride,
            pool,
            *meta.add(2),
            lines,
            *meta.add(3),
            scroll,
            codepoints,
            glyph_count,
            marks,
            *meta.add(1),
            root,
            subtree,
            rows,
            glyphs,
        )
    };
}

#[inline(always)]
unsafe fn layout(
    planes: *const u32,
    stride: u32,
    pool: *const u8,
    pool_len: u32,
    lines: *const u32,
    line_count: u32,
    scroll: u32,
    codepoints: *const u32,
    glyph_count: u32,
    marks: *const u8,
    count: u32,
    root: u32,
    subtree: *const u32,
    rows: *mut u32,
    glyphs: *mut u32,
) {
    let row = thread_index();
    if row >= ROWS {
        return;
    }
    let stride = stride as usize;
    // The host validates the atlas plane and text ranges. Each active thread
    // writes one disjoint row and its corresponding glyph span.
    unsafe {
        let dom = DomView {
            planes: slice::from_raw_parts(planes, stride * atlas::PLANE_COUNT),
            stride,
            pool: slice::from_raw_parts(pool, pool_len as usize),
            lines: slice::from_raw_parts(lines, line_count as usize),
        };
        let codepoints = slice::from_raw_parts(codepoints, glyph_count as usize);
        let glyphs = slice::from_raw_parts_mut(glyphs.add(row * COLS), COLS);
        let highlights = Highlights {
            matches: slice::from_raw_parts(marks, count as usize),
            root,
            subtree_nodes: *subtree,
        };
        let values = dom.layout_line(scroll as usize + row, codepoints, glyphs, &highlights);
        ptr::copy_nonoverlapping(values.as_ptr(), rows.add(row * ROW_WORDS), ROW_WORDS);
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_paint(
    rows: *const u32,
    glyphs: *const u32,
    coverage: *const u8,
    glyph_count: u32,
    rgba: *mut u32,
) {
    let i = thread_index();
    if i >= WIDTH * HEIGHT {
        return;
    }
    // Prior layout initialises every visible row in this stream. Glyph IDs are
    // either inside the coverage atlas or marked empty.
    unsafe {
        let rows = slice::from_raw_parts(rows, ROWS * ROW_WORDS);
        let glyphs = slice::from_raw_parts(glyphs, ROWS * COLS);
        let coverage = slice::from_raw_parts(coverage, glyph_count as usize * GLYPH_SIZE);
        rgba.add(i)
            .write(pixel(i % WIDTH, i / WIDTH, rows, glyphs, coverage));
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_verify(
    actual: *const u8,
    expected: *const u8,
    len: u32,
    bit: u32,
    errors: *mut core::sync::atomic::AtomicU32,
) {
    let i = thread_index();
    if i < len as usize && unsafe { *actual.add(i) != *expected.add(i) } {
        unsafe { (*errors).fetch_or(bit, core::sync::atomic::Ordering::Relaxed) };
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_html_verify_atlas(
    actual: *const u32,
    actual_stride: u32,
    expected: *const u32,
    expected_stride: u32,
    count: u32,
    errors: *mut core::sync::atomic::AtomicU32,
) {
    let i = thread_index();
    let span = count as usize + 1;
    let plane = i / span;
    let node = i % span;
    if plane >= atlas::PLANE_COUNT
        || (node == count as usize && !matches!(plane, atlas::TEXT_START | atlas::TEXT_RANK))
    {
        return;
    }
    if unsafe {
        *actual.add(plane * actual_stride as usize + node)
            != *expected.add(plane * expected_stride as usize + node)
    } {
        unsafe { (*errors).fetch_or(2, core::sync::atomic::Ordering::Relaxed) };
    }
}
