use crate::{
    State,
    abi::*,
    atlas::{Layout, Plane, U8, U16, U32},
    dao::{self, Args, Command, Error, Token},
    fs::{Fs, MAX_NODES},
    reply::Json,
};

#[path = "../../yae1.rs"]
mod yae1;

const INPUTS: u32 = 1;
const EXECUTE: u32 = 2;
const BRIGHT_INPUT: u32 = 3;
const BRIGHT_SUM: u32 = 4;
const BRIGHT_PREVIEW: u32 = 5;
const BATCH: u32 = 6;
const MAX_READ: u32 = 64;
const PATH_BYTES: usize = 4 + 3 * (MAX_NODES - 1);

#[repr(C)]
pub struct Workspace {
    inputs: Layout,
    results: Layout,
}

#[repr(C)]
struct Job {
    operation: u32,
    count: u32,
    cells: u32,
    first: u32,
    period: u32,
    stride: u32,
    input_offset: u32,
    stage_count: u32,
    opcodes: u64,
    operands: u64,
    stages: [Stage; MATH_BATCH_LIMIT],
}

#[repr(C)]
struct Stage {
    cells: u32,
    reserved: u32,
    opcodes: u64,
    operands: u64,
}

const _: () = assert!(core::mem::size_of::<Job>() == MATH_JOB_BYTES);

fn plane(name: char) -> Plane {
    Plane {
        role: name as u32,
        kind: U32,
    }
}

fn error(value: Error) -> u32 {
    if value == Error::OutputTooSmall {
        TOO_LARGE
    } else {
        INVALID
    }
}

fn number(args: &mut Args<'_>) -> Result<u32, u32> {
    args.required().map_err(error)?.u32().map_err(error)
}

fn instruction_stage(fs: &Fs, token: Token<'_>) -> Result<Stage, u32> {
    let mut path = [0; PATH_BYTES];
    let bytes = token.copy_utf8(&mut path).map_err(error)?;
    let id = fs.lookup(0, &path[..bytes])?;
    let (layout, data) = fs.atlas(0, id)?;
    if layout.dims().is_empty() || layout.planes() != [plane('令'), plane('参')] {
        return Err(INVALID);
    }
    let codes = layout.plane_bytes(data, 0)?.as_ptr().cast::<u32>();
    let operands = layout.plane_bytes(data, 1)?.as_ptr().cast::<u32>();
    if !codes.is_aligned() || !operands.is_aligned() {
        return Err(INVALID);
    }
    Ok(Stage {
        cells: (data.len() / 8) as u32,
        reserved: 0,
        opcodes: codes as u64,
        operands: operands as u64,
    })
}

fn result_layout(count: u32) -> Result<Layout, u32> {
    Layout::new(&[count], &[plane('态'), plane('值'), plane('步')])
}

fn prepare(
    state: &mut State,
    data: &[u8],
    job: &mut Job,
    reply: &mut Reply,
    arena: *mut u32,
) -> Result<u32, u32> {
    let (command, mut args) = dao::parse(data).map_err(error)?;
    let mut json = Json::new(reply);
    match command {
        Command::MathInputs => {
            let (count, first, period, stride) = (
                number(&mut args)?,
                number(&mut args)?,
                number(&mut args)?,
                number(&mut args)?,
            );
            args.finish().map_err(error)?;
            if count == 0 || period == 0 {
                return Err(INVALID);
            }
            if count as usize > MATH_LIMIT {
                return Err(TOO_LARGE);
            }
            let layout = Layout::new(&[count], &[plane('值')])?;
            state.math.inputs = layout;
            state.math.results = Layout::EMPTY;
            job.operation = INPUTS;
            job.count = count;
            job.first = first;
            job.period = period;
            job.stride = stride;
            json.raw("{\"数\":");
            json.number(count);
            json.raw("}");
        }
        Command::MathExecute => {
            let stage = instruction_stage(&state.volume.fs, args.required().map_err(error)?)?;
            let reuse = match args.next().map_err(error)? {
                None => false,
                Some(token) if token.raw() == "值".as_bytes() => true,
                Some(_) => return Err(INVALID),
            };
            args.finish().map_err(error)?;
            let &[count] = state.math.inputs.dims() else {
                return Err(INVALID);
            };
            if reuse {
                if state.math.results.dims() != [count] {
                    return Err(INVALID);
                }
                // Each lane reads its own previous value before replacing it.
                job.input_offset = MATH_LIMIT as u32 + count;
            }
            state.math.results = result_layout(count)?;
            job.count = count;
            job.operation = EXECUTE;
            job.cells = stage.cells;
            job.opcodes = stage.opcodes;
            job.operands = stage.operands;
            json.raw("{\"数\":");
            json.number(count);
            json.raw(",\"层\":[\"态\",\"值\",\"步\"]}");
        }
        Command::MathBatch => {
            let mut stages = 0;
            while let Some(path) = args.next().map_err(error)? {
                let slot = job.stages.get_mut(stages).ok_or(TOO_LARGE)?;
                *slot = instruction_stage(&state.volume.fs, path)?;
                stages += 1;
            }
            if stages == 0 {
                return Err(INVALID);
            }
            let &[count] = state.math.inputs.dims() else {
                return Err(INVALID);
            };
            state.math.results = result_layout(count)?;
            job.count = count;
            job.stage_count = stages as u32;
            job.operation = BATCH;
            json.raw("{\"数\":");
            json.number(job.count);
            json.raw(",\"阶段\":");
            json.number(job.stage_count);
            json.raw(",\"层\":[\"态\",\"值\",\"步\"]}");
        }
        Command::MathRead => {
            let start = number(&mut args)?;
            let count = number(&mut args)?;
            args.finish().map_err(error)?;
            let &[size] = state.math.results.dims() else {
                return Err(INVALID);
            };
            if count > MAX_READ || start > size || count > size - start {
                return Err(INVALID);
            }
            let output = unsafe { arena.add(MATH_LIMIT) };
            json.raw("{\"数据\":[");
            for index in start..start + count {
                if index != start {
                    json.raw(",");
                }
                let a = unsafe { output.add(index as usize) };
                json.raw("[");
                for layer in 0..3 {
                    if layer != 0 {
                        json.raw(",");
                    }
                    json.number(unsafe { *a.add(layer * size as usize) });
                }
                json.raw("]");
            }
            json.raw("]}");
        }
        Command::BrightInputs => {
            let width = number(&mut args)?;
            args.finish().map_err(error)?;
            if width == 0 || width > BRIGHT_MAX_WIDTH {
                return Err(INVALID);
            }
            state.math.inputs = Layout::new(
                &[width, width],
                &[
                    Plane {
                        role: '甲' as u32,
                        kind: U8,
                    },
                    Plane {
                        role: '乙' as u32,
                        kind: U8,
                    },
                ],
            )?;
            state.math.results = Layout::EMPTY;
            job.operation = BRIGHT_INPUT;
            job.count = width * width;
            job.first = width;
            json.raw("{\"宽\":");
            json.number(width);
            json.raw("}");
        }
        Command::BrightSum | Command::BrightPreview => {
            args.finish().map_err(error)?;
            let &[width, height] = state.math.inputs.dims() else {
                return Err(INVALID);
            };
            let precise = command == Command::BrightSum;
            let kind = if precise { U16 } else { U8 };
            state.math.results = Layout::new(
                &[width, height],
                &[Plane {
                    role: '亮' as u32,
                    kind,
                }],
            )?;
            job.operation = if precise { BRIGHT_SUM } else { BRIGHT_PREVIEW };
            job.count = width * height;
            json.raw("{\"格\":");
            json.number(job.count);
            json.raw(if precise {
                ",\"亮\":\"u16\"}"
            } else {
                ",\"亮\":\"u8\"}"
            });
        }
        Command::BrightRead => {
            let (x, y) = (number(&mut args)?, number(&mut args)?);
            args.finish().map_err(error)?;
            let &[width, height] = state.math.results.dims() else {
                return Err(INVALID);
            };
            let size = (width * height) as usize;
            let bytes = if state.math.results.planes()[0].kind == U16 {
                2 * size
            } else {
                size
            };
            let layer =
                unsafe { core::slice::from_raw_parts(arena.cast::<u8>().add(2 * size), bytes) };
            let value = state.math.results.sample(layer, &[x, y], 0)?;
            json.raw("{\"亮\":");
            json.number(value);
            json.raw("}");
        }
        _ => return Err(INVALID),
    }
    json.length()
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_math_prepare(
    state: *mut State,
    packet: *const u8,
    job: *mut Job,
    reply: *mut Reply,
    arena: *mut u32,
) {
    // The graph launches one preparation thread, followed by a parallel kernel.
    let (state, job, reply) = unsafe { (&mut *state, &mut *job, &mut *reply) };
    job.operation = 0;
    job.input_offset = 0;
    reply.kind = REPLY_JSON;
    reply.status = OK;
    reply.len = 0;
    reply.reserved = 0;
    let length = unsafe { *packet.cast::<u32>() } as usize;
    if length > REQUEST_BYTES - WORD_BYTES {
        reply.status = TOO_LARGE;
        return;
    }
    let input = unsafe { core::slice::from_raw_parts(packet.add(WORD_BYTES), length) };
    match prepare(state, input, job, reply, arena) {
        Ok(length) => {
            reply.len = length;
            if matches!(job.operation, INPUTS | BRIGHT_INPUT) {
                reply.reserved = job.count;
            }
        }
        Err(status) => reply.status = status,
    }
}

#[cfg(target_arch = "nvptx64")]
#[inline(always)]
fn lane() -> (usize, usize) {
    let (thread, block, grid, width): (u32, u32, u32, u32);
    unsafe {
        core::arch::asm!(
            "mov.u32 {thread}, %tid.x;",
            "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {grid}, %nctaid.x;",
            "mov.u32 {width}, %ntid.x;",
            thread = out(reg32) thread,
            block = out(reg32) block,
            grid = out(reg32) grid,
            width = out(reg32) width,
            options(nomem, nostack)
        );
    }
    ((block * width + thread) as usize, (grid * width) as usize)
}

#[cfg(target_arch = "nvptx64")]
#[inline(always)]
fn execute_stage(
    input: u32,
    codes: *const u32,
    operands: *const u32,
    cells: usize,
    cell_stride: usize,
) -> [u32; 3] {
    yae1::evaluate(input, |pc| {
        if pc >= cells {
            return None;
        }
        Some(unsafe {
            [
                *codes.add(pc * cell_stride),
                *operands.add(pc * cell_stride),
            ]
        })
    })
}

#[cfg(target_arch = "nvptx64")]
#[inline(always)]
unsafe fn evaluate(
    values: *mut u32,
    input_offset: usize,
    codes: *const u32,
    operands: *const u32,
    cells: usize,
    count: usize,
    cell_stride: usize,
) {
    let (mut index, stride) = lane();
    let input_plane = unsafe { values.add(input_offset) };
    let output = unsafe { values.add(MATH_LIMIT) };
    while index < count {
        let input = unsafe { *input_plane.add(index) };
        let result = execute_stage(input, codes, operands, cells, cell_stride);
        unsafe {
            *output.add(index) = result[0];
            *output.add(count + index) = result[1];
            *output.add(2 * count + index) = result[2];
        }
        index += stride;
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_math_compute(job: *const Job, values: *mut u32) {
    let job = unsafe { &*job };
    match job.operation {
        INPUTS => {
            let (mut index, stride) = lane();
            while index < job.count as usize {
                let value = job
                    .first
                    .wrapping_add((index as u32 % job.period).wrapping_mul(job.stride));
                unsafe { *values.add(index) = value };
                index += stride;
            }
        }
        EXECUTE => unsafe {
            evaluate(
                values,
                job.input_offset as usize,
                job.opcodes as *const u32,
                job.operands as *const u32,
                job.cells as usize,
                job.count as usize,
                1,
            );
        },
        _ => {}
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_math_batch(job: *const Job, values: *mut u32) {
    let job = unsafe { &*job };
    if job.operation != BATCH {
        return;
    }
    let (mut index, stride) = lane();
    let count = job.count as usize;
    let output = unsafe { values.add(MATH_LIMIT) };
    let stages = &job.stages[..job.stage_count as usize];
    while index < count {
        let mut result = [0, unsafe { *values.add(index) }, 0];
        // A stage has no cross-lane dependencies. Keep intermediate values in
        // this thread and publish only the final status, value and step count.
        for stage in stages {
            result = execute_stage(
                result[1],
                stage.opcodes as *const u32,
                stage.operands as *const u32,
                stage.cells as usize,
                1,
            );
        }
        unsafe {
            *output.add(index) = result[0];
            *output.add(count + index) = result[1];
            *output.add(2 * count + index) = result[2];
        }
        index += stride;
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_brightness_compute(job: *const Job, values: *mut u32) {
    let job = unsafe { &*job };
    match job.operation {
        BRIGHT_INPUT => {
            let (mut index, stride) = lane();
            let width = job.first as usize;
            let count = job.count as usize;
            let a = values.cast::<u8>();
            let b = unsafe { a.add(count) };
            while index < count {
                let (x, y) = (index % width, index / width);
                unsafe {
                    *a.add(index) = (x * 3 + y / 3) as u8;
                    *b.add(index) = (y * 3 + x / 3) as u8;
                }
                index += stride;
            }
        }
        BRIGHT_SUM | BRIGHT_PREVIEW => {
            let (index, _) = lane();
            let count = job.count as usize;
            if index >= count {
                return;
            }
            let a = values.cast::<u8>();
            let b = unsafe { a.add(count) };
            let out = unsafe { b.add(count) };
            let sum = unsafe { u16::from(*a.add(index)) + u16::from(*b.add(index)) };
            unsafe {
                if job.operation == BRIGHT_SUM {
                    *out.cast::<u16>().add(index) = sum;
                } else {
                    *out.add(index) = (sum >> 1) as u8;
                }
            }
        }
        _ => {}
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_math_compare(
    job: *const Job,
    values: *mut u32,
    packed: *const u32,
    pair_stride: u32,
) {
    // Control: the same evaluator and output planes, with the YAE1 paired cells.
    let job = unsafe { &*job };
    if job.operation != EXECUTE {
        return;
    }
    let (codes, operands) = if pair_stride == 2 {
        (packed, unsafe { packed.add(1) })
    } else {
        (job.opcodes as *const u32, job.operands as *const u32)
    };
    unsafe {
        evaluate(
            values,
            job.input_offset as usize,
            codes,
            operands,
            job.cells as usize,
            job.count as usize,
            pair_stride as usize,
        )
    };
}
