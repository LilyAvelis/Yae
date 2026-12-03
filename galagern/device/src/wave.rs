use crate::{
    abi::DESKTOP_WAVE_SIDE as SIDE,
    atlas::{Layout, Plane, U8},
    fs::Fs,
};

pub const CELLS: usize = SIDE * SIDE;
const ROLES: [char; 4] = ['高', '红', '绿', '蓝'];

#[repr(C)]
pub struct Job {
    output: u64,
    spiral_time: f32,
    ripple_time: f32,
}

impl Job {
    pub fn clear(&mut self) {
        self.output = 0;
    }
}

pub fn prepare(fs: &mut Fs, job: &mut Job, node: u32, millis: u32) -> Result<(), u32> {
    let output = reserve_output(fs, node)?;
    let seconds = f64::from(millis) * 0.001;
    *job = Job {
        output,
        spiral_time: wrap_turn(-3.1 * seconds),
        ripple_time: wrap_turn(2.2 * seconds),
    };
    Ok(())
}

pub fn reserve_output(fs: &mut Fs, node: u32) -> Result<u64, u32> {
    let layout = Layout::new(
        &[SIDE as u32, SIDE as u32],
        &ROLES.map(|role| Plane {
            role: role as u32,
            kind: U8,
        }),
    )?;
    let output = fs.prepare_atlas(0, node, layout, ROLES.len() * CELLS)?;
    Ok(output.as_mut_ptr() as u64)
}

pub fn wrap_turn(value: f64) -> f32 {
    // Milliseconds fit in u32, so the quotient always fits in i32.
    const TURN: f64 = core::f64::consts::TAU;
    (value - f64::from((value / TURN) as i32) * TURN) as f32
}

#[cfg(target_arch = "nvptx64")]
mod device {
    use super::*;
    use crate::{
        State,
        intrinsics::{cos, sin, sqrt, thread_index},
    };

    #[unsafe(no_mangle)]
    unsafe extern "ptx-kernel" fn galagern_wave_compute(state: *const State) {
        let index = thread_index();
        let job = unsafe { &(*state).wave };
        if job.output == 0 || index >= CELLS {
            return;
        }
        let color = cell(index, job);
        let output = job.output as *mut u8;
        // Preparation reserves four complete planes. Each lane owns one cell.
        for (plane, value) in color.into_iter().enumerate() {
            unsafe { output.add(plane * CELLS + index).write(value) };
        }
    }

    fn cell(index: usize, job: &Job) -> [u8; 4] {
        const CENTER: f32 = (SIDE as f32 - 1.0) * 0.5;
        let x = (index % SIDE) as f32 - CENTER;
        let z = (index / SIDE) as f32 - CENTER;
        let radius_sq = x * x + z * z;
        let radius = sqrt(radius_sq);
        // The even grid has no center cell at radius zero. The double-angle
        // identities recover the angular phase directly from x and z.
        let cos_angle = (x * x - z * z) / radius_sq;
        let sin_angle = (2.0 * x * z) / radius_sq;
        let phase = 1.02 * radius + job.spiral_time;
        let crest = cos(phase) * cos_angle + sin(phase) * sin_angle;
        let tinted = phase + 0.7;
        let color_wave = sin(tinted) * cos_angle - cos(tinted) * sin_angle;
        let ripple = sin(0.39 * (x + z) + job.ripple_time);
        let envelope = (radius / 3.0).min(1.0);
        let mix = 0.5 + 0.5 * color_wave * envelope;
        let glow = (0.7 + crest * 0.25 * envelope).clamp(0.0, 1.0);
        [
            (86.0 + 49.0 * crest * envelope + 23.0 * ripple) as u8,
            ((113.0 - 83.0 * mix) * glow) as u8,
            ((76.0 + 160.0 * mix) * glow) as u8,
            ((246.0 - 24.0 * mix) * glow) as u8,
        ]
    }
}
