use crate::cuda::native::{
    Context, Session,
    staging::{Exchange, PinnedDownload},
    with_gpu,
};
use std::{
    cell::OnceCell,
    io::{self, BufRead, IsTerminal, Write},
    path::Path,
    time::Instant,
};

pub(super) mod browser_sandbox;
pub(super) mod html;
pub(super) mod math_bench;
pub(super) mod media;
mod os;
pub(super) mod table;

const SOURCE: &str = concat!(
    include_str!("../../object-link.cu"),
    "\n",
    include_str!("../../object-program.cu"),
    "\n",
    include_str!("../../galagern.cu"),
    "\n",
    include_str!("../../galagern-table.cu")
);
const CAPACITY: usize = 256;
const PACKET_SIZE: usize = CAPACITY + 2;
const PIPELINE: &str = "作图样|作图链|作图行 16|查物述";

fn ptr<T>(value: &mut T) -> *mut std::ffi::c_void {
    std::ptr::from_mut(value).cast()
}
fn encode(command: &str) -> Result<[u8; PACKET_SIZE], String> {
    let bytes = command.as_bytes();
    if bytes.len() > CAPACITY {
        return Err(format!("Command exceeds {CAPACITY} UTF-8 bytes"));
    }
    let mut buffer = [0; PACKET_SIZE];
    buffer[..2].copy_from_slice(&(bytes.len() as u16).to_le_bytes());
    buffer[2..2 + bytes.len()].copy_from_slice(bytes);
    Ok(buffer)
}
fn json(result: &[u32; 6]) -> Result<String, String> {
    if result[0] != 0 {
        return Err(format!("GPU command error {}", result[0]));
    }
    if result[1] == 4 {
        return Ok(format!(
            "[{{\"id\":1,\"value\":{}}},{{\"id\":2,\"value\":{}}}]",
            result[4], result[5]
        ));
    }
    let kind = match result[1] {
        1 => "State",
        2 => "Map",
        3 => "Graph",
        n => return Err(format!("GPU returned unknown result type {n}")),
    };
    Ok(format!(
        "{{\"type\":\"{kind}\",\"objects\":{},\"tick\":{}}}",
        result[2], result[3]
    ))
}
fn enqueue(
    g: &Session<'_>,
    kernel: &crate::cuda::native::Kernel<'_>,
    command: u64,
    result: u64,
    resident: u64,
) -> Result<(), String> {
    let (mut command, mut result, mut resident) = (command, result, resident);
    let mut args = [ptr(&mut command), ptr(&mut result), ptr(&mut resident)];
    unsafe { g.launch(kernel, [1, 1, 1], [32, 1, 1], &mut args) }
}
struct GraphSession<'session, 'context> {
    exchange: Exchange<'session, 'context, PACKET_SIZE, 6>,
}

impl<'session, 'context: 'session> GraphSession<'session, 'context> {
    fn open(g: &'session Session<'context>) -> Result<Self, String> {
        let kernel = g.kernel(c"galagern_execute")?;
        let command = g.allocate::<u8>(PACKET_SIZE)?;
        let result = g.allocate::<u32>(6)?;
        let resident = g.upload(&[0u32; 192])?;
        // The buffer addresses remain live for every replay. Command length
        // travels in the packet, so the GPU graph is created once at startup.
        let exchange = unsafe {
            Exchange::<PACKET_SIZE, 6>::new(g, command, result, resident, |cmd, out, state| {
                enqueue(g, &kernel, cmd, out, state)
            })?
        };
        Ok(Self { exchange })
    }

    fn execute(&mut self, command: &str) -> Result<os::Answer, String> {
        let output = self.exchange.submit(&encode(command)?)?;
        let failed = output[0] != 0;
        let text = if failed {
            format!("{{\"error\":{}}}", output[0])
        } else {
            json(output)?
        };
        Ok(os::Answer { text, failed })
    }
}

fn graph_command(input: &str) -> bool {
    let first = input
        .trim_start()
        .split(|ch: char| ch.is_ascii_whitespace() || ch == '|')
        .next();
    matches!(
        first,
        Some("作图样" | "作图链" | "作图行" | "作态再" | "查物述" | "查态值")
    )
}

fn cached<'session, 'context>(
    slot: &'session OnceCell<Session<'context>>,
    load: impl FnOnce() -> Result<Session<'context>, String>,
) -> Result<&'session Session<'context>, String> {
    if let Some(module) = slot.get() {
        return Ok(module);
    }
    let module = load()?;
    Ok(slot.get_or_init(|| module))
}

pub fn cli(volume: Option<&Path>, command: Option<&str>) -> Result<u8, String> {
    let volume = volume.map(os::VolumeFile::open).transpose()?;
    let context = Context::open(0)?;
    let system_module = OnceCell::new();
    let graph_module = OnceCell::new();
    let mut system = None;
    let mut graph = None;
    let stdin = io::stdin();
    let interactive = command.is_none() && stdin.is_terminal();
    let open_system = || {
        let module = cached(&system_module, || os::module(&context))?;
        os::Device::boot(module, volume.as_ref())
    };
    if volume.is_some() || interactive {
        system = Some(open_system()?);
    }
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    let mut execute = |line: &str| {
        let graph_route = graph_command(line);
        let answer = if graph_route {
            if graph.is_none() {
                let module = cached(&graph_module, || context.session(SOURCE))?;
                graph = Some(GraphSession::open(module)?);
            }
            graph.as_mut().unwrap().execute(line)?
        } else {
            if system.is_none() {
                system = Some(open_system()?);
            }
            system.as_mut().unwrap().execute(line, volume.as_ref())?
        };
        writeln!(stdout, "{}", answer.text).map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        Ok::<_, String>((answer.failed, graph_route))
    };

    if let Some(command) = command {
        return execute(command).map(|(failed, _)| u8::from(failed));
    }
    if interactive {
        eprintln!("根 · 查命支");
    }
    let mut failed = false;
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| error.to_string())?;
        if !line.trim().is_empty() {
            let (command_failed, graph_route) = execute(&line)?;
            failed |= command_failed && !graph_route;
        }
    }
    Ok(u8::from(failed && !interactive))
}
fn percentile(samples: &mut [f64], percent: usize) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[(samples.len() * percent).div_ceil(100).saturating_sub(1)]
}

/// Three single-interpreter scripts plus a two-dispatch batched workload.
pub(super) fn bench() -> Result<(), String> {
    const INIT: &str = "作图样|作图链|作图行 1 -> 晨";
    const RESUME: &str = "作态再 $晨 15|查态值";
    struct Case {
        name: &'static str,
        commands: &'static [&'static str],
        expected: &'static [[u32; 6]],
    }
    let cases = [
        Case {
            name: "★",
            commands: &[PIPELINE],
            expected: &[[0, 1, 2, 16, 1, 2]],
        },
        Case {
            name: "★★",
            commands: &[INIT, "查态值 $晨", RESUME],
            expected: &[[0, 1, 2, 1, 2, 1], [0, 4, 2, 1, 2, 1], [0, 4, 2, 16, 1, 2]],
        },
        Case {
            name: "★★★",
            commands: &[INIT, "作态再 $晨 15 -> 暮", "查态值 $晨", "查态值 $暮"],
            expected: &[
                [0, 1, 2, 1, 2, 1],
                [0, 1, 2, 16, 1, 2],
                [0, 4, 2, 1, 2, 1],
                [0, 4, 2, 16, 1, 2],
            ],
        },
    ];
    with_gpu(SOURCE, |g| {
        let kernel = g.kernel(c"galagern_execute")?;
        println!(
            "Galagern scripts: prepared GPU session; warmup 10, median/p95 of 100; device events include complete script kernel dispatches; wall includes packing, upload, graph replay and six-word response for EACH source line. Resident reset to zero before each script is measured separately and excluded. Exact six-word values checked; no CPU parser."
        );
        for case in cases {
            let resident = g.allocate::<u32>(192)?;
            let reset = [0u32; 192];
            g.write(&resident, &reset)?;
            let result = g.allocate::<u32>(6)?;
            let command = g.allocate::<u8>(PACKET_SIZE)?;
            let mut exchange = unsafe {
                Exchange::<PACKET_SIZE, 6>::new(g, command, result, resident, |cmd, out, state| {
                    enqueue(g, &kernel, cmd, out, state)
                })?
            };
            let packets: Vec<_> = case
                .commands
                .iter()
                .map(|s| encode(s))
                .collect::<Result<_, _>>()?;
            let mut preloaded = Vec::new();
            for packet in &packets {
                preloaded.push(g.upload(packet)?);
            }
            let graph = unsafe {
                g.capture(|| {
                    for buffer in &preloaded {
                        enqueue(
                            g,
                            &kernel,
                            buffer.address(),
                            exchange.result().address(),
                            exchange.state().address(),
                        )?;
                    }
                    Ok(())
                })?
            };
            let validate = |actual: &[[u32; 6]]| -> Result<(), String> {
                if actual != case.expected {
                    return Err(format!(
                        "{} script mismatch: {actual:?} expected {:?}",
                        case.name, case.expected
                    ));
                }
                Ok(())
            };
            let mut last = Vec::new();
            for _ in 0..10 {
                g.write(exchange.state(), &reset)?;
                last.clear();
                for packet in &packets {
                    last.push(*exchange.submit(packet)?);
                }
                validate(&last)?;
            }
            let (mut device, mut full, mut reset_times) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..100 {
                let start = Instant::now();
                g.write(exchange.state(), &reset)?;
                reset_times.push(start.elapsed().as_secs_f64() * 1000.);
                device.push(g.timed(|| graph.launch())?.1);
                let actual = g.download(exchange.result())?;
                if actual.as_slice() != case.expected.last().unwrap() {
                    return Err(format!("{} device replay mismatch {actual:?}", case.name));
                }
                g.write(exchange.state(), &reset)?;
                let start = Instant::now();
                last.clear();
                for command in case.commands {
                    let packet = encode(command)?;
                    last.push(*exchange.submit(&packet)?);
                }
                full.push(start.elapsed().as_secs_f64() * 1000.);
                validate(&last)?;
            }
            let (mut d2, mut f2) = (device.clone(), full.clone());
            println!(
                "galagern level={} lines={} device_median_ms={:.6} device_p95_ms={:.6} script_wall_median_ms={:.6} script_wall_p95_ms={:.6} resident_reset_median_ms={:.6} exact_values=OK",
                case.name,
                case.commands.len(),
                percentile(&mut device, 50),
                percentile(&mut d2, 95),
                percentile(&mut full, 50),
                percentile(&mut f2, 95),
                percentile(&mut reset_times, 50)
            );
        }
        for batch in [1024usize, 16_384] {
            let residents = g.allocate::<u32>(192 * batch)?;
            let zeros = vec![0u32; 192 * batch];
            g.write(&residents, &zeros)?;
            let result = g.allocate::<u32>(6 * batch)?;
            let init = g.upload(&encode(INIT)?)?;
            let resume = g.upload(&encode(RESUME)?)?;
            let launch_batch = |packet: u64, active: usize| -> Result<(), String> {
                let (mut packet, mut out, mut store) =
                    (packet, result.address(), residents.address());
                let mut args = [ptr(&mut packet), ptr(&mut out), ptr(&mut store)];
                unsafe { g.launch(&kernel, [active as u32, 1, 1], [32, 1, 1], &mut args) }
            };
            let validate = |expected: [u32; 6]| -> Result<(), String> {
                let values = g.download(&result)?;
                for (i, row) in values.chunks_exact(6).enumerate() {
                    if row != expected {
                        return Err(format!("batch {batch} result {i} mismatch {row:?}"));
                    }
                }
                Ok(())
            };
            launch_batch(init.address(), batch)?;
            g.sync()?;
            validate([0, 1, 2, 1, 2, 1])?;
            launch_batch(resume.address(), batch)?;
            g.sync()?;
            validate([0, 4, 2, 16, 1, 2])?;
            g.write(&residents, &zeros)?;
            launch_batch(init.address(), batch - 1)?;
            launch_batch(resume.address(), batch)?;
            g.sync()?;
            let isolated = g.download(&result)?;
            for (i, row) in isolated.chunks_exact(6).enumerate() {
                if (i + 1 == batch && row[0] != 5) || (i + 1 < batch && row != [0, 4, 2, 16, 1, 2])
                {
                    return Err(format!("batch isolation mismatch at {i}: {row:?}"));
                }
            }
            println!("galagern isolation batch={batch} last_status=5 other_sessions=OK");
            let graph = unsafe {
                g.capture(|| {
                    launch_batch(init.address(), batch)?;
                    launch_batch(resume.address(), batch)
                })?
            };
            for _ in 0..3 {
                g.write(&residents, &zeros)?;
                graph.launch()?;
                g.sync()?;
                validate([0, 4, 2, 16, 1, 2])?;
            }
            let mut download = PinnedDownload::new(g, 6 * batch)?;
            let (mut device, mut wall, mut with_results, mut reset_times) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for _ in 0..21 {
                let start = Instant::now();
                g.write(&residents, &zeros)?;
                reset_times.push(start.elapsed().as_secs_f64() * 1000.);
                device.push(g.timed(|| graph.launch())?.1);
                validate([0, 4, 2, 16, 1, 2])?;
                g.write(&residents, &zeros)?;
                let start = Instant::now();
                graph.launch()?;
                g.sync()?;
                wall.push(start.elapsed().as_secs_f64() * 1000.);
                validate([0, 4, 2, 16, 1, 2])?;
                g.write(&residents, &zeros)?;
                let start = Instant::now();
                graph.launch()?;
                g.sync()?;
                let actual = download.read(&result)?;
                with_results.push(start.elapsed().as_secs_f64() * 1000.);
                if actual.chunks_exact(6).any(|row| row != [0, 4, 2, 16, 1, 2]) {
                    return Err(format!("batch {batch} pinned readback mismatch"));
                }
            }
            let (mut d2, mut w2, mut r2) = (device.clone(), wall.clone(), with_results.clone());
            println!(
                "galagern level=★★★★ batch={batch} dispatches=2 samples=21 device_median_ms={:.6} device_p95_ms={:.6} resident_wall_median_ms={:.6} resident_wall_p95_ms={:.6} with_results_median_ms={:.6} with_results_p95_ms={:.6} reset_median_ms={:.6} result_bytes={} verified_outside_timing=OK",
                percentile(&mut device, 50),
                percentile(&mut d2, 95),
                percentile(&mut wall, 50),
                percentile(&mut w2, 95),
                percentile(&mut with_results, 50),
                percentile(&mut r2, 95),
                percentile(&mut reset_times, 50),
                24 * batch
            );
        }
        Ok(())
    })
}
