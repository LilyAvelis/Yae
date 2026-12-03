// LLVM lowers some slice equality checks to this bytewise comparison.
#[unsafe(no_mangle)]
unsafe extern "C" fn memcmp(left: *const u8, right: *const u8, len: usize) -> i32 {
    for offset in 0..len {
        // The caller provides both readable ranges for the requested length.
        let (left, right) = unsafe { (*left.add(offset), *right.add(offset)) };
        if left != right {
            return i32::from(left) - i32::from(right);
        }
    }
    0
}
use core::arch::asm;

pub fn thread_index() -> usize {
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
    (block * width + thread) as usize
}

pub fn sqrt(value: f32) -> f32 {
    let result: f32;
    unsafe {
        asm!("sqrt.rn.f32 {out}, {value};", out = out(reg32) result,
            value = in(reg32) value, options(pure, nomem, nostack));
    }
    result
}

pub fn sin(value: f32) -> f32 {
    let result: f32;
    unsafe {
        asm!("sin.approx.f32 {out}, {value};", out = out(reg32) result,
            value = in(reg32) value, options(pure, nomem, nostack));
    }
    result
}

pub fn cos(value: f32) -> f32 {
    let result: f32;
    unsafe {
        asm!("cos.approx.f32 {out}, {value};", out = out(reg32) result,
            value = in(reg32) value, options(pure, nomem, nostack));
    }
    result
}
