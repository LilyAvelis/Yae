use crate::intrinsics::thread_index;
use core::slice;

#[path = "../../css_paint.rs"]
mod paint;
use paint::*;

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_css_scroll(state: *mut ScrollState, target: u32, now: u32) {
    if thread_index() == 0 {
        unsafe { &mut *state }.update((target != u32::MAX).then_some(target), now);
    }
}

#[inline]
unsafe fn scroll_offset(scroll: u32, state: *const ScrollState) -> usize {
    if state.is_null() {
        scroll as usize
    } else {
        unsafe { (*state).offset as usize }
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_css_paint(
    commands: *const u32,
    command_count: u32,
    offsets: *const u32,
    indices: *const u32,
    index_count: u32,
    coverage: *const u8,
    coverage_bytes: u32,
    document_height: u32,
    scroll: u32,
    frame_width: u32,
    frame_height: u32,
    rgba: *mut u32,
    scroll_state: *const ScrollState,
    images: *const u32,
    image_pixels: u32,
) {
    let pixel = thread_index();
    let width = frame_width as usize;
    if pixel >= width * frame_height as usize {
        return;
    }
    let lists = unsafe {
        lists(
            commands,
            command_count,
            offsets,
            indices,
            index_count,
            coverage,
            coverage_bytes,
            document_height,
            width,
            images,
            image_pixels,
        )
    };
    let y = pixel / width + unsafe { scroll_offset(scroll, scroll_state) };
    let color = lists.pixel(pixel % width, y);
    unsafe { rgba.add(pixel).write(color) };
}

unsafe fn lists<'a>(
    commands: *const u32,
    command_count: u32,
    offsets: *const u32,
    indices: *const u32,
    index_count: u32,
    coverage: *const u8,
    coverage_bytes: u32,
    document_height: u32,
    document_width: usize,
    images: *const u32,
    image_pixels: u32,
) -> PaintLists<'a> {
    let tiles_x = document_width.div_ceil(TILE);
    let tiles = (document_height as usize).div_ceil(TILE) * tiles_x;
    // The host validates every command and creates offsets and references
    // together before uploading these immutable buffers.
    unsafe {
        PaintLists {
            tiles_x,
            commands: slice::from_raw_parts(commands, command_count as usize * WORDS),
            offsets: slice::from_raw_parts(offsets, tiles + 1),
            indices: slice::from_raw_parts(indices, index_count as usize),
            coverage: slice::from_raw_parts(coverage, coverage_bytes as usize),
            images: if image_pixels == 0 {
                &[]
            } else {
                slice::from_raw_parts(images, image_pixels as usize)
            },
        }
    }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_css_layer_raster(
    commands: *const u32,
    command_count: u32,
    offsets: *const u32,
    indices: *const u32,
    index_count: u32,
    coverage: *const u8,
    coverage_bytes: u32,
    width: u32,
    height: u32,
    document_width: u32,
    texture: *mut u32,
) {
    let pixel = thread_index();
    if pixel >= width as usize * height as usize {
        return;
    }
    let lists = unsafe {
        lists(
            commands,
            command_count,
            offsets,
            indices,
            index_count,
            coverage,
            coverage_bytes,
            height,
            document_width as usize,
            core::ptr::null(),
            0,
        )
    };
    let color = lists.raster::<false>(pixel % width as usize, pixel / width as usize);
    unsafe { texture.add(pixel).write(color) }
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn yae_css_anim_paint(
    commands: *const u32,
    command_count: u32,
    offsets: *const u32,
    indices: *const u32,
    index_count: u32,
    coverage: *const u8,
    coverage_bytes: u32,
    height: u32,
    scroll: u32,
    frame_width: u32,
    frame_height: u32,
    rgba: *mut u32,
    scroll_state: *const ScrollState,
    images: *const u32,
    image_pixels: u32,
    state: *const LayerState,
    texture: *const u32,
    now: u32,
) {
    let pixel = thread_index();
    let width = frame_width as usize;
    if pixel >= width * frame_height as usize {
        return;
    }
    let lists = unsafe {
        lists(
            commands,
            command_count,
            offsets,
            indices,
            index_count,
            coverage,
            coverage_bytes,
            height,
            width,
            images,
            image_pixels,
        )
    };
    let state = unsafe { &*state };
    let sample = state.motion.sample(now);
    let tex =
        unsafe { slice::from_raw_parts(texture, state.width as usize * state.height as usize) };
    let y = pixel / width + unsafe { scroll_offset(scroll, scroll_state) };
    let color = lists.animated_pixel(pixel % width, y, state, sample, tex);
    unsafe { rgba.add(pixel).write(color) }
}
