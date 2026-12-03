use crate::{
    abi::INVALID,
    atlas::{Plane, U32},
    atlas_program::{MAX_CELLS, Node, OUTPUTS, Op, ROLES},
    fs::Fs,
    wave,
};

#[repr(C)]
pub struct Job {
    output: u64,
    program_id: [u8; 32],
    version: u32,
    len: u32,
    phase_count: u32,
    phases: [u32; MAX_CELLS],
    outputs: [u32; OUTPUTS],
    nodes: [Node; MAX_CELLS],
}

impl Job {
    pub fn clear(&mut self) {
        self.output = 0;
    }
}

fn load(fs: &Fs, slot: u32, job: &mut Job, id: [u8; 32], version: u32) -> Result<(), u32> {
    let (layout, data) = fs.atlas(0, slot)?;
    let &[len] = layout.dims() else {
        return Err(INVALID);
    };
    let len = len as usize;
    let planes = ROLES.map(|role| Plane {
        role: role as u32,
        kind: U32,
    });
    if len == 0 || len > MAX_CELLS || layout.planes() != planes || data.len() != len * 20 {
        return Err(INVALID);
    }
    // A node's ID is its cell index. Only backward edges are valid, so the
    // stored order also serves as the topological execution order.
    let mut nodes = [Node::EMPTY; MAX_CELLS];
    let mut outputs = [0; OUTPUTS];
    let mut output_bits = 0;
    let mut phases = [0; MAX_CELLS];
    let mut phase_count = 0;
    for (index, node) in nodes[..len].iter_mut().enumerate() {
        let word = |plane: usize| {
            let offset = 4 * (plane * len + index);
            u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
        };
        let op = Op::decode(word(0)).ok_or(INVALID)?;
        *node = Node {
            op,
            left: word(1),
            right: word(2),
            parameter: word(3),
            output: word(4),
        };
        let argc = op.operands();
        if (argc >= 1 && node.left as usize >= index) || (argc == 2 && node.right as usize >= index)
        {
            return Err(INVALID);
        }
        if matches!(op, Op::Phase) {
            if node.phase_rate().abs() > 1000.0 || !node.phase_rate().is_finite() {
                return Err(INVALID);
            }
            phases[phase_count] = index as u32;
            phase_count += 1;
        }
        if node.output != 0 {
            let plane = (node.output - 1) as usize;
            let output = outputs.get_mut(plane).ok_or(INVALID)?;
            let bit = 1 << plane;
            if output_bits & bit != 0 {
                return Err(INVALID);
            }
            output_bits |= bit;
            *output = index as u32;
        }
    }
    if output_bits != (1 << OUTPUTS) - 1 {
        return Err(INVALID);
    }
    job.nodes = nodes;
    job.phases = phases;
    job.outputs = outputs;
    job.phase_count = phase_count as u32;
    job.len = len as u32;
    job.program_id = id;
    job.version = version;
    Ok(())
}

pub fn prepare(
    fs: &mut Fs,
    job: &mut Job,
    program: u32,
    target: u32,
    millis: u32,
) -> Result<(), u32> {
    if program == target {
        return Err(INVALID);
    }
    let (id, version) = fs.identity(program)?;
    if job.len == 0 || job.program_id != id || job.version != version {
        load(fs, program, job, id, version)?;
    }
    let seconds = f64::from(millis) * 0.001;
    for &index in &job.phases[..job.phase_count as usize] {
        let node = &mut job.nodes[index as usize];
        node.parameter = wave::wrap_turn(node.phase_rate() * seconds).to_bits();
    }
    job.output = wave::reserve_output(fs, target)?;
    Ok(())
}

#[cfg(target_arch = "nvptx64")]
mod device {
    use super::*;
    use crate::{
        State,
        abi::DESKTOP_WAVE_SIDE as SIDE,
        intrinsics::{cos, sin, sqrt, thread_index},
    };

    #[unsafe(no_mangle)]
    unsafe extern "ptx-kernel" fn galagern_pointwise_compute(state: *const State) {
        let index = thread_index();
        let job = unsafe { &(*state).pointwise };
        if index >= wave::CELLS || job.output == 0 {
            return;
        }
        const CENTER: f32 = (SIDE as f32 - 1.0) * 0.5;
        let x = (index % SIDE) as f32 - CENTER;
        let z = (index / SIDE) as f32 - CENTER;
        let mut values = [0.0f32; MAX_CELLS];
        for (cell, node) in job.nodes[..job.len as usize].iter().enumerate() {
            let a = || values[node.left as usize];
            let b = || values[node.right as usize];
            values[cell] = match node.op {
                Op::X => x,
                Op::Z => z,
                Op::Constant | Op::Phase => f32::from_bits(node.parameter),
                Op::Add => a() + b(),
                Op::Subtract => a() - b(),
                Op::Multiply => a() * b(),
                Op::Divide => a() / b(),
                Op::Sqrt => sqrt(a()),
                Op::Sin => sin(a()),
                Op::Cos => cos(a()),
                Op::Min => a().min(b()),
                Op::Clamp01 => a().clamp(0.0, 1.0),
            };
        }
        let out = job.output as *mut u8;
        for (plane, node) in job.outputs.iter().enumerate() {
            unsafe {
                out.add(plane * wave::CELLS + index)
                    .write(values[*node as usize] as u8)
            };
        }
    }
}
