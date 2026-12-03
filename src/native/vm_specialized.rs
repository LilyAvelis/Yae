use crate::cuda::native::{Buffer, Context, Kernel, Session};
use std::fmt::Write;
use std::time::Instant;

const SOURCE: &str = include_str!("../../execute.cu");

fn specialize(file: &[u8]) -> Result<(String, u32), String> {
    let cells = file
        .strip_prefix(b"YAE1")
        .and_then(|rest| rest.get(8..))
        .filter(|cells| cells.len().is_multiple_of(8))
        .ok_or("Expected a complete YAE1 program")?;
    let width = u32::from_le_bytes(file[4..8].try_into().unwrap());
    let height = u32::from_le_bytes(file[8..12].try_into().unwrap());
    if width.checked_mul(height).map(|size| size as usize) != Some(cells.len() / 8)
        || !(1..=128).contains(&(cells.len() / 8))
    {
        return Err("Specialization requires 1–128 valid YAE1 cells".into());
    }
    let mut cases = String::new();
    for (pc, cell) in cells.chunks_exact(8).enumerate() {
        let opcode = u32::from_le_bytes(cell[..4].try_into().unwrap());
        let operand = u32::from_le_bytes(cell[4..].try_into().unwrap());
        writeln!(cases, "case {pc}: more = instruction({opcode}u, {operand}u, value, registers, pc, status); break;")
            .expect("writing to a String succeeds");
    }
    Ok((
        format!(
            "#define YAE1_SPECIALIZED\n{}",
            SOURCE.replace("/* YAE1_SPECIALIZED_CASES */", &cases)
        ),
        (cells.len() / 8) as u32,
    ))
}

struct Job<'a> {
    input: Buffer<'a, u32>,
    result: Buffer<'a, u32>,
    count: u32,
}

impl<'a> Job<'a> {
    fn new(session: &Session<'a>, input: &[u32]) -> Result<Self, String> {
        Ok(Self {
            input: session.upload(input)?,
            result: session.allocate(input.len() * 3)?,
            count: input.len() as u32,
        })
    }

    fn submit(
        &self,
        session: &Session<'_>,
        kernel: &Kernel<'_>,
        file: Option<&Buffer<'_, u32>>,
        mut cells: u32,
    ) -> Result<(), String> {
        let mut program = file.map_or(0, Buffer::address);
        let mut input = self.input.address();
        let mut result = self.result.address();
        let mut count = self.count;
        let mut args = [
            std::ptr::from_mut(&mut program).cast(),
            std::ptr::from_mut(&mut cells).cast(),
            std::ptr::from_mut(&mut input).cast(),
            std::ptr::from_mut(&mut result).cast(),
            std::ptr::from_mut(&mut count).cast(),
        ];
        // Only the specialized kernel receives a null program pointer.
        // Both kernels bounds-check the input index and write three words per input.
        unsafe { session.launch(kernel, [count.div_ceil(128), 1, 1], [128, 1, 1], &mut args) }
    }
}

fn measure(
    session: &Session<'_>,
    job: &Job<'_>,
    expected: &[u32],
    submit: impl Fn() -> Result<(), String>,
) -> Result<[f64; 2], String> {
    let mut device = [0.; 7];
    let mut exchange = [0.; 7];
    let mut actual = vec![0; expected.len()];
    for (device, exchange) in device.iter_mut().zip(&mut exchange) {
        *device = session.timed(&submit)?.1;
        let start = Instant::now();
        submit()?;
        session.download_into(&job.result, &mut actual)?;
        *exchange = start.elapsed().as_secs_f64() * 1000.;
        if actual != expected {
            return Err("YAE1 specialized results, statuses, or steps differ".into());
        }
    }
    device.sort_by(f64::total_cmp);
    exchange.sort_by(f64::total_cmp);
    Ok([device[3], exchange[3]])
}

fn words(file: &[u8]) -> Vec<u32> {
    file.chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn edge(opcode: u32, operand: u32) -> Vec<u8> {
    [0x3145_4159, 1, 1, opcode, operand]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

pub(super) fn run() -> Result<(), String> {
    let context = Context::open(0)?;
    let start = Instant::now();
    let vm = context.session(SOURCE)?;
    let baseline_setup = start.elapsed().as_secs_f64() * 1000.;
    let baseline = vm.kernel(c"execute")?;
    for (name, code, operand, status, steps) in [
        ("limit", 6, 0, 1, 4096),
        ("invalid-pc", 6, 1, 3, 1),
        ("opcode", 255, 0, 4, 1),
        ("register", 10, 4, 5, 1),
        ("divide-zero", 9, 0, 6, 1),
        ("wrapping", 1, u32::MAX, 3, 1),
    ] {
        let file = edge(code, operand);
        let (specialized, cells) = specialize(&file)?;
        let specialized = context.session(&specialized)?;
        let special_kernel = specialized.kernel(c"execute")?;
        let input = [0, 1, u32::MAX];
        let job = Job::new(&vm, &input)?;
        let file = vm.upload(&words(&file))?;
        job.submit(&vm, &baseline, Some(&file), cells)?;
        let reference = vm.download(&job.result)?;
        job.submit(&specialized, &special_kernel, None, cells)?;
        let actual = specialized.download(&job.result)?;
        for (row, value) in actual.chunks_exact(3).zip(input) {
            let value = if name == "wrapping" {
                value.wrapping_sub(1)
            } else {
                value
            };
            if row != [status, value, steps] || actual != reference {
                return Err(format!("Unexpected YAE1 result for {name}: {row:?}"));
            }
        }
    }
    for (name, file) in [
        ("first", include_bytes!("../../first.yae").as_slice()),
        ("gcd", include_bytes!("../../gcd.yae").as_slice()),
        (
            "fibonacci",
            include_bytes!("../../fibonacci.yae").as_slice(),
        ),
        ("collatz", include_bytes!("../../collatz.yae").as_slice()),
    ] {
        let start = Instant::now();
        let (source, cells) = specialize(file)?;
        let specialized = context.session(&source)?;
        let specialized_setup = start.elapsed().as_secs_f64() * 1000.;
        let special_kernel = specialized.kernel(c"execute")?;
        let file = vm.upload(&words(file))?;
        for jobs in [1, 4096, 262_144] {
            let input: Vec<_> = (0..jobs).map(|i| (i * 97 % 6171) as u32).collect();
            let job = Job::new(&vm, &input)?;
            let plain = || job.submit(&vm, &baseline, Some(&file), cells);
            let compiled = || job.submit(&specialized, &special_kernel, None, cells);
            plain()?;
            let expected = vm.download(&job.result)?;
            let [vm_ms, vm_return] = measure(&vm, &job, &expected, plain)?;
            let [special_ms, special_return] = measure(&specialized, &job, &expected, compiled)?;
            let benefit = vm_return - special_return;
            let extra = (specialized_setup - baseline_setup).max(0.);
            let payback = if benefit > 0. {
                (extra / benefit).ceil().max(1.)
            } else {
                f64::INFINITY
            };
            println!(
                "vm-specialized atlas={name} jobs={jobs} vm_setup={baseline_setup:.4} specialized_setup={specialized_setup:.4} vm_device={vm_ms:.4} specialized_device={special_ms:.4} vm_return={vm_return:.4} specialized_return={special_return:.4} estimated_payback_batches={payback:.0} parity=OK"
            );
        }
    }
    Ok(())
}
