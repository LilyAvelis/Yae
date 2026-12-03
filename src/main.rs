#[cfg(windows)]
mod benchmark;
#[cfg(windows)]
mod cuda;
#[cfg(windows)]
mod dao_host;
#[cfg(windows)]
mod field;
#[cfg(windows)]
mod native;
#[cfg(windows)]
mod neural;

use std::env;
mod yae1_file;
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
       yae heat-render-view <output.ppm>
       yae native <heat-fft|heat-tiles|heat-render>
       yae native <poisson-residual|session-upload>
       yae native <vm-specialized|field-replay|neural-batch>
       yae native <object-link|object-program>
       yae galagern [命令]
       yae galagern --html <file|-> [--parser cpu|gpu] [--frame output.bmp] [--query text] [--root id] [--scroll row] [--samples N]
       yae galagern --browser-api
       yae galagern --browser-window [--expedition] [--check]
       yae galagern --browser-window --wikipedia
       yae galagern --browser-window --wikipedia-full
       yae galagern --browser-sandbox <check|render|css|js|navigate> [<HTML file>] [--frame output.bmp]
       yae galagern 查算验 [指令|亮度|批量]
       yae galagern 通盘开 <卷文件> [命令]
       yae galagern 通盘映 <快照> <目录库> <查物寻|作物迁|作会开|媒名查|媒名改|媒名添|媒式汇|媒库建> [参数]
       yae native galagern
       yae native galagern-table
       yae native <pde|discrete|graph|all>
       yae native <scale-pde|scale-discrete|scale-graph|scale|word>
       yae native <subset-active|polynomial-grouped>
       yae native <graph-overlay|graph-rounds|graph-validate|graph-methods|graph-ring>
       yae native index-count
       yae native <index-range|index-fused|query-diversity>
       yae native <number-atlas|number-add|number-mul|prime-atlas|prime-chain|forest>
       yae native <number-reuse|number-carry|forest-species>
       yae native number-add-local
       yae native forest-factorial-cache
       yae native <factorial-atlas|prime-compressed>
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
        Some("--build-info") if args.next().is_none() => {
            println!(
                "yae {} {} {} galagern={}",
                env!("CARGO_PKG_VERSION"),
                env::consts::OS,
                env::consts::ARCH,
                env!("YAE_GALAGERN_BUILT_ARTIFACT")
            );
            return Ok(0);
        }
        Some("run") => {}
        #[cfg(windows)]
        Some("galagern") => {
            let first = args.next();
            if let Some(
                mode @ ("--browser-api" | "--browser-window" | "--browser-sandbox"
                | "--browser-worker" | "--browser-probe"),
            ) = first.as_deref().and_then(|arg| arg.to_str())
            {
                return native::galagern_browser(mode, args)
                    .map(|()| 0)
                    .map_err(|message| (1, message));
            }
            if first.as_deref().is_some_and(|arg| arg == "--html") {
                return native::galagern_html(args)
                    .map(|()| 0)
                    .map_err(|message| (1, message));
            }
            if first.as_ref().is_some_and(|arg| arg == "查算验") && args.len() <= 1 {
                let suite = args.next();
                let suite = suite
                    .as_deref()
                    .map(|argument| argument.to_str().unwrap_or(""));
                return native::galagern_math_bench(suite)
                    .map(|()| 0)
                    .map_err(|message| (1, message));
            }
            if first.as_deref().is_some_and(|arg| arg == "作媒服") && args.len() == 0 {
                return native::galagern_media_worker()
                    .map(|()| 0)
                    .map_err(|message| (1, message));
            }
            if first.as_deref().is_some_and(|arg| arg == "通盘映") {
                let items: Vec<_> = args.collect();
                let action = match items.get(2).and_then(|arg| arg.to_str()) {
                    Some("查物寻") if items.len() == 4 => "--lookup",
                    Some("作物迁") if items.len() == 5 => "--move",
                    Some("作会开") if items.len() == 3 => "--serve",
                    Some(command) if items.len() == 3 && command.starts_with('媒') => {
                        "--dao-media"
                    }
                    _ => return Err((2, USAGE.into())),
                };
                let trailing = if action == "--dao-media" {
                    &items[2..]
                } else {
                    &items[3..]
                };
                let status = dao_host::run(&items[..2], action, trailing)
                    .map_err(|error| (1, format!("无法启动目录映射：{error}")))?;
                return Ok(status
                    .code()
                    .and_then(|code| u8::try_from(code).ok())
                    .unwrap_or(1));
            }
            let (volume, command) = if first.as_deref().is_some_and(|arg| arg == "通盘开") {
                let Some(path) = args.next() else {
                    return Err((2, USAGE.into()));
                };
                (Some(path), args.next())
            } else {
                (None, first)
            };
            if args.len() != 0 {
                return Err((2, USAGE.into()));
            }
            let command = command
                .as_deref()
                .map(|text| text.to_str().ok_or((2, "命令必须是有效的 UTF-8".into())))
                .transpose()?;
            return native::galagern_cli(volume.as_deref().map(Path::new), command)
                .map_err(|message| (1, message));
        }
        #[cfg(windows)]
        Some("heat-render-view") if args.len() == 1 => {
            return native::heat_render_preview(Path::new(&args.next().unwrap()))
                .map(|()| 0)
                .map_err(|message| (1, message));
        }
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
    if inputs.len() > 65_536 {
        return Err("Prototype limit is 65,536 inputs".into());
    }
    let atlas = yae1_file::Atlas::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let results = execute(atlas.bytes(), inputs)?;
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
