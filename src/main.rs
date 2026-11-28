#[cfg(windows)]
mod benchmark;
#[cfg(windows)]
mod cuda;
#[cfg(windows)]
mod field;
#[cfg(windows)]
mod native;
#[cfg(windows)]
mod neural;

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "Usage: yae run <file.yae> <input>...
       yae bench
       yae matrix-demo
       yae matmul-demo
       yae atlas-net [view.html]
       yae atlas-series [report.html]
       yae heat2d [width steps]
       yae heat2d-view <output.ppm>
       yae native <pde|discrete|graph|all>
       yae native <scale-pde|scale-discrete|scale-graph|scale|word>
       yae native graph-overlay
       yae native index-count
       yae native index-range
       yae native <number-atlas|number-add|number-mul|prime-atlas|prime-chain|forest>
       yae atlas-compare
       yae atlas-export <stars> <model.yaenet|model.safetensors>
       yae atlas-convert <input> <output>
       yae atlas-run-model <model.yaenet> [input...]
       yae swarm [inputs]
       yae field <rule.yae> <state.pgm> <generations> [replay.html]
       yae field-seed <width> <height> <state.pgm>";

fn main() -> ExitCode {
    match command() {
        Ok(code) => ExitCode::from(code),
        Err((code, message)) => {
            eprintln!("{message}");
            ExitCode::from(code)
        }
    }
}

fn command() -> Result<u8, (u8, String)> {
    let mut args = env::args_os().skip(1);
    match args.next().as_deref().and_then(|arg| arg.to_str()) {
        Some("-h" | "--help") => {
            println!("{USAGE}");
            return Ok(0);
        }
        Some("run") => {}
        #[cfg(windows)]
        Some("heat2d-view") if args.len() == 1 => {
            return native::heat::view(Path::new(&args.next().unwrap()))
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("heat2d") if matches!(args.len(), 0 | 2) => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- heat2d".into()));
            }
            let pair = if args.len() == 2 {
                let number = |arg: std::ffi::OsString| {
                    arg.to_str()
                        .and_then(|n| n.parse().ok())
                        .ok_or_else(|| (2, "Expected integer width and steps".into()))
                };
                Some((number(args.next().unwrap())?, number(args.next().unwrap())?))
            } else {
                None
            };
            return native::heat::run(pair)
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("native") if args.len() == 1 => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- native all".into()));
            }
            let suite = args.next().unwrap();
            return native::run(suite.to_str().unwrap_or(""))
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("atlas-compare") if args.len() == 0 => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- atlas-compare".into()));
            }
            return neural::compare()
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("atlas-export") if args.len() == 2 => {
            let stars = args.next().unwrap();
            let path = args.next().unwrap();
            let stars = stars
                .to_str()
                .and_then(|arg| arg.parse().ok())
                .filter(|stars| (1..=4).contains(stars))
                .ok_or_else(|| (2, "Expected one to four stars".into()))?;
            return neural::export(stars, Path::new(&path))
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("atlas-convert") if args.len() == 2 => {
            let source = args.next().unwrap();
            let output = args.next().unwrap();
            return neural::convert(Path::new(&source), Path::new(&output))
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("atlas-run-model") if args.len() >= 1 => {
            let model = args.next().unwrap();
            let values = args
                .map(|arg| {
                    arg.to_str()
                        .and_then(|value| value.parse::<f32>().ok())
                        .filter(|value| value.is_finite())
                        .ok_or_else(|| {
                            (2, format!("Invalid FP32 input: {}", arg.to_string_lossy()))
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            return neural::run_model(Path::new(&model), &values)
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("atlas-series") if args.len() <= 1 => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- atlas-series".into()));
            }
            let report = args.next();
            return neural::series(report.as_deref().map(Path::new))
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("atlas-net") if args.len() <= 1 => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- atlas-net".into()));
            }
            let view = args.next();
            return neural::demo(view.as_deref().map(Path::new))
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("matmul-demo") if args.len() == 0 => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- matmul-demo".into()));
            }
            return cuda::matmul::benchmark()
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("matrix-demo") if args.len() == 0 => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- matrix-demo".into()));
            }
            return cuda::matrix::benchmark()
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("field") if (3..=4).contains(&args.len()) => {
            let program = args.next().unwrap();
            let seed = args.next().unwrap();
            let steps = args.next().unwrap();
            let replay = args.next();
            let steps = steps
                .to_str()
                .and_then(|arg| arg.parse().ok())
                .filter(|steps| (1..=10_000).contains(steps))
                .ok_or_else(|| (2, "Expected 1 to 10000 generations".into()))?;
            return field::run(
                Path::new(&program),
                Path::new(&seed),
                steps,
                replay.as_deref().map(Path::new),
            )
            .map(|()| 0)
            .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("field-seed") if args.len() == 3 => {
            let number = |arg: std::ffi::OsString| {
                arg.to_str()
                    .and_then(|arg| arg.parse().ok())
                    .ok_or_else(|| (2, "Expected numeric width and height".into()))
            };
            let width = number(args.next().unwrap())?;
            let height = number(args.next().unwrap())?;
            let path = args.next().unwrap();
            return field::write_seed(Path::new(&path), width, height)
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("bench") if args.len() == 0 => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- bench".into()));
            }
            return benchmark::run().map(|()| 0).map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("swarm") if args.len() <= 1 => {
            if cfg!(debug_assertions) {
                return Err((2, "Use cargo run --release -- swarm".into()));
            }
            let count = match args.next() {
                None => 1_048_576,
                Some(arg) => arg
                    .to_str()
                    .and_then(|arg| arg.parse::<u32>().ok())
                    .filter(|count| (1..=4_194_304).contains(count))
                    .ok_or_else(|| (2, "Expected between 1 and 4,194,304 inputs".into()))?,
            };
            return benchmark::swarm(count)
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
        _ => return Err((2, USAGE.into())),
    }
    let file = args.next().ok_or_else(|| (2, USAGE.into()))?;
    if file == "--help" || file == "-h" {
        println!("{USAGE}");
        return Ok(0);
    }
    let inputs = args
        .map(|arg| {
            arg.to_str()
                .and_then(|value| value.parse::<u32>().ok())
                .ok_or_else(|| {
                    (
                        2,
                        format!(
                            "Inputs must fit in unsigned 32-bit integers: {}",
                            arg.to_string_lossy()
                        ),
                    )
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if inputs.is_empty() {
        return Err((2, USAGE.into()));
    }
    run(Path::new(&file), &inputs).map_err(|message| (1, message))
}

fn run(path: &Path, inputs: &[u32]) -> Result<u8, String> {
    let atlas = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if atlas.len() < 20 || !(atlas.len() - 12).is_multiple_of(8) {
        return Err("Expected a 12-byte header and one or more 8-byte cells".into());
    }
    if (atlas.len() - 12) / 8 > 1_048_576 || inputs.len() > 65_536 {
        return Err("Prototype limit is 1,048,576 cells and 65,536 inputs".into());
    }

    let results = execute(&atlas, inputs)?;
    let mut failed = false;
    for (input, [status, value, steps]) in inputs.iter().zip(results) {
        let message = match status {
            0 => "ok",
            1 => "step limit",
            2 => "bad header",
            3 => "invalid cell address",
            4 => "unknown opcode",
            5 => "invalid register",
            6 => "division by zero",
            _ => return Err(format!("Unexpected GPU status: {status}")),
        };
        println!("{input} -> {value} ({steps} steps, {message})");
        failed |= status != 0;
    }
    Ok(u8::from(failed))
}

#[cfg(windows)]
use cuda::execute;

#[cfg(not(windows))]
fn execute(_atlas: &[u8], _inputs: &[u32]) -> Result<Vec<[u32; 3]>, String> {
    Err("This CUDA runner currently supports Windows".into())
}
