use crate::{
    State,
    abi::{DESKTOP_WAVE_SIDE as SIDE, INVALID, OK},
    atlas::{Plane, U8},
    fs::Fs,
};
use core::arch::asm;

const CELLS: usize = SIDE * SIDE;
const ROLES: [Plane; 4] = [
    Plane {
        role: '高' as u32,
        kind: U8,
    },
    Plane {
        role: '红' as u32,
        kind: U8,
    },
    Plane {
        role: '绿' as u32,
        kind: U8,
    },
    Plane {
        role: '蓝' as u32,
        kind: U8,
    },
];

fn desktop_atlas(fs: &Fs) -> Result<&[u8], u32> {
    let node = fs.lookup(0, "@根木".as_bytes())?;
    let (layout, data) = fs.atlas(0, node)?;
    if layout.dims() != [SIDE as u32; 2] || layout.planes() != ROLES || data.len() != CELLS * 4 {
        return Err(INVALID);
    }
    Ok(data)
}

#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_display_pack(
    state: *const State,
    output: *mut u32,
    status: *mut u32,
) {
    let (block, thread, width): (u32, u32, u32);
    unsafe {
        asm!(
            "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {thread}, %tid.x;",
            "mov.u32 {width}, %ntid.x;",
            block = out(reg32) block, thread = out(reg32) thread, width = out(reg32) width,
            options(pure, nomem, nostack),
        );
    }
    let index = (block * width + thread) as usize;
    if index >= CELLS {
        return;
    }
    let atlas = desktop_atlas(unsafe { &(*state).volume.fs });
    if index == 0 {
        unsafe { status.write(atlas.as_ref().err().copied().unwrap_or(OK)) };
    }
    if let Ok(data) = atlas {
        let rgba = u32::from_le_bytes([
            data[CELLS + index],
            data[2 * CELLS + index],
            data[3 * CELLS + index],
            data[index],
        ]);
        unsafe { output.add(index).write(rgba) };
    }
}
