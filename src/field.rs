use crate::cuda::field::{self as gpu, Replay};
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{Duration, Instant};

const REPEATS: usize = 3;

struct Program {
    expression: String,
    rule: u8,
}

impl Program {
    fn parse(source: &str) -> Result<Self, String> {
        let mut lines = source.lines().enumerate().filter_map(|(number, line)| {
            let command = line.split('#').next().unwrap().trim();
            (!command.is_empty()).then_some((number + 1, command))
        });
        if !matches!(lines.next(), Some((_, "YAE-FIELD 1"))) {
            return Err("Expected a YAE-FIELD 1 header".into());
        }
        let mut stack = Vec::<(String, u8)>::new();
        for _ in 0..128 {
            let Some((line, instruction)) = lines.next() else {
                break;
            };
            let problem = |description: &str| format!("Line {line}: {description}");
            let source = match instruction {
                "LOAD left" => Some(("left", 0xf0)),
                "LOAD center" => Some(("center", 0xcc)),
                "LOAD right" => Some(("right", 0xaa)),
                _ => None,
            };
            if let Some((name, pattern)) = source {
                stack.push((name.to_owned(), pattern));
                continue;
            }
            match instruction {
                "NOT" => {
                    let (expression, rule) =
                        stack.pop().ok_or_else(|| problem("missing operand"))?;
                    stack.push((format!("(~{expression})"), !rule));
                }
                "AND" | "OR" | "XOR" => {
                    let (right, b) = stack
                        .pop()
                        .ok_or_else(|| problem("missing right operand"))?;
                    let (left, a) = stack.pop().ok_or_else(|| problem("missing left operand"))?;
                    let (op, rule) = match instruction {
                        "AND" => ('&', a & b),
                        "OR" => ('|', a | b),
                        "XOR" => ('^', a ^ b),
                        _ => unreachable!(),
                    };
                    stack.push((format!("({left} {op} {right})"), rule));
                }
                "STORE" => {
                    let [(expression, rule)] = stack.as_slice() else {
                        return Err(problem("STORE expects exactly one result"));
                    };
                    if lines.next().is_some() {
                        return Err(problem("STORE must be the last instruction"));
                    }
                    return Ok(Self {
                        expression: expression.clone(),
                        rule: *rule,
                    });
                }
                _ => return Err(problem("unknown Yae field instruction")),
            }
        }
        Err("Expected STORE within 128 instructions".into())
    }
}

struct Image {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

fn dimensions(width: usize, height: usize) -> Result<usize, String> {
    if width < 32 || !width.is_multiple_of(32) || width > 16_384 || !(1..=16_384).contains(&height)
    {
        return Err(
            "Width must be a multiple of 32 from 32 to 16384. Height must be 1 to 16384.".into(),
        );
    }
    Ok(width * height)
}

fn pgm_token<'a>(data: &'a [u8], offset: &mut usize) -> Option<&'a [u8]> {
    loop {
        while data.get(*offset).is_some_and(u8::is_ascii_whitespace) {
            *offset += 1;
        }
        if data.get(*offset) != Some(&b'#') {
            break;
        }
        while data.get(*offset).is_some_and(|byte| *byte != b'\n') {
            *offset += 1;
        }
    }
    let start = *offset;
    while data
        .get(*offset)
        .is_some_and(|byte| !byte.is_ascii_whitespace() && *byte != b'#')
    {
        *offset += 1;
    }
    (*offset > start).then(|| &data[start..*offset])
}

fn read_pgm(path: &Path) -> Result<Image, String> {
    let source = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut offset = 0;
    if pgm_token(&source, &mut offset) != Some(b"P5") {
        return Err("Expected a binary grayscale PGM (P5)".into());
    }
    let mut number = || {
        pgm_token(&source, &mut offset)
            .and_then(|value| std::str::from_utf8(value).ok())
            .and_then(|value| value.parse::<usize>().ok())
            .ok_or_else(|| "Invalid PGM header".to_owned())
    };
    let (width, height, max) = (number()?, number()?, number()?);
    let count = dimensions(width, height)?;
    if !(1..=255).contains(&max) || !source.get(offset).is_some_and(u8::is_ascii_whitespace) {
        return Err("Expected an 8-bit PGM raster".into());
    }
    offset += usize::from(source.get(offset..offset + 2) == Some(b"\r\n")) + 1;
    let pixels = &source[offset..];
    if pixels.len() != count || pixels.iter().any(|&pixel| pixel as usize > max) {
        return Err("PGM raster does not match its header".into());
    }
    Ok(Image {
        width,
        height,
        pixels: pixels.iter().map(|&pixel| u8::from(pixel != 0)).collect(),
    })
}

pub fn write_seed(path: &Path, width: usize, height: usize) -> Result<(), String> {
    let count = dimensions(width, height)?;
    let pixels: Vec<u8> = (0..count)
        .map(|index| {
            let (x, y) = (index % width, index / width);
            let ribbon = (y * (y + 17) / 11 + y * 3) % width;
            let period = 59 + (y / 8) % 39;
            let row_x = (x + width - ribbon) % width;
            u8::from(row_x.is_multiple_of(period) || (row_x + y / 3) % (period + 19) == 3)
        })
        .collect();
    let file = File::create_new(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut file = BufWriter::new(file);
    write!(file, "P5\n{width} {height}\n1\n")
        .and_then(|()| file.write_all(&pixels))
        .and_then(|()| file.flush())
        .map_err(|error| error.to_string())
}

pub fn run(
    program: &Path,
    image: &Path,
    steps: usize,
    replay: Option<&Path>,
) -> Result<(), String> {
    let overall = Instant::now();
    let source =
        fs::read_to_string(program).map_err(|error| format!("{}: {error}", program.display()))?;
    let program = Program::parse(&source)?;
    let image = read_pgm(image)?;
    let stride = image.width / 32;
    let initial: Vec<u32> = image
        .pixels
        .chunks_exact(32)
        .map(|word| {
            word.iter().enumerate().fold(0, |bits, (offset, &pixel)| {
                bits | (u32::from(pixel) << offset)
            })
        })
        .collect();
    let preparation = overall.elapsed();
    if replay.is_some() && initial.len() * (steps + 1) > 8_000_000 {
        return Err("Replay is too large. Use a smaller field or fewer generations.".into());
    }

    let mut cpu = [Duration::ZERO; REPEATS];
    let mut resident = [Duration::ZERO; REPEATS];
    let mut full = [Duration::ZERO; REPEATS];
    let mut uploads = [Duration::ZERO; REPEATS];
    let mut downloads = [Duration::ZERO; REPEATS];
    let mut ordinary_gpu = [Duration::ZERO; REPEATS];
    let taps = gpu::linear_taps(program.rule);
    let mut launches = 0;
    let mut reference = vec![0; initial.len()];
    let mut packed_next = vec![0; initial.len()];
    for time in &mut cpu {
        reference.copy_from_slice(&initial);
        let start = Instant::now();
        cpu_packed(
            black_box(&mut reference),
            &mut packed_next,
            stride,
            steps,
            program.rule,
        );
        *time = start.elapsed();
        black_box(&reference);
    }
    // A byte-per-cell version is a second single-threaded baseline.
    let mut byte_cpu = [Duration::ZERO; REPEATS];
    let mut pixels = vec![0; image.pixels.len()];
    let mut pixel_next = vec![0; image.pixels.len()];
    for time in &mut byte_cpu {
        pixels.copy_from_slice(&image.pixels);
        let start = Instant::now();
        cpu_bytes(
            black_box(&mut pixels),
            &mut pixel_next,
            image.width,
            steps,
            program.rule,
        );
        *time = start.elapsed();
        if !pixels
            .iter()
            .enumerate()
            .all(|(index, &pixel)| (reference[index / 32] >> (index % 32)) & 1 == u32::from(pixel))
        {
            return Err("CPU pixel and packed implementations differ".into());
        }
    }
    for index in 0..REPEATS {
        let start = Instant::now();
        let run = gpu::run(
            &program.expression,
            &initial,
            stride as u32,
            steps,
            Replay::None,
            taps,
        )?;
        full[index] = start.elapsed();
        if run.final_frame != reference {
            return Err("GPU and CPU final frames differ".into());
        }
        resident[index] = run.update;
        uploads[index] = run.upload;
        downloads[index] = run.download;
        launches = run.launches;
        if taps.is_some() {
            let baseline = gpu::run(
                &program.expression,
                &initial,
                stride as u32,
                steps,
                Replay::None,
                None,
            )?;
            if baseline.final_frame != reference {
                return Err("Ordinary GPU field differs from CPU".into());
            }
            ordinary_gpu[index] = baseline.update;
        }
    }
    let cpu_packed = median(cpu);
    let cpu_bytes = median(byte_cpu);
    let gpu_resident = median(resident);
    let gpu_full = median(full);
    let ms = |time: Duration| time.as_secs_f64() * 1000.;
    let ratio = |cpu: Duration, gpu: Duration| cpu.as_secs_f64() / gpu.as_secs_f64();
    println!("rule: {}", program.rule);
    println!(
        "verified: {}x{}, {steps} generations, {} cell updates",
        image.width,
        image.height,
        image.pixels.len() as u64 * steps as u64
    );
    println!("cpu_byte_ms: {:.3}", ms(cpu_bytes));
    println!("cpu_packed_ms: {:.3}", ms(cpu_packed));
    println!("input_preparation_ms: {:.3}", ms(preparation));
    println!("gpu_upload_ms: {:.3}", ms(median(uploads)));
    println!("gpu_resident_ms: {:.3}", ms(gpu_resident));
    println!("gpu_launches: {launches}");
    if taps.is_some() {
        println!("gpu_stepwise_resident_ms: {:.3}", ms(median(ordinary_gpu)));
    }
    println!("gpu_download_ms: {:.3}", ms(median(downloads)));
    println!("gpu_full_ms: {:.3}", ms(gpu_full));
    println!(
        "speedup_resident_vs_byte_cpu: {:.2}x",
        ratio(cpu_bytes, gpu_resident)
    );
    println!(
        "speedup_resident_vs_packed_cpu: {:.2}x",
        ratio(cpu_packed, gpu_resident)
    );
    println!(
        "speedup_full_vs_packed_cpu: {:.2}x",
        ratio(cpu_packed, gpu_full)
    );

    if let Some(path) = replay {
        let start = Instant::now();
        let captured = gpu::run(
            &program.expression,
            &initial,
            stride as u32,
            steps,
            Replay::Batched,
            None,
        )?;
        let capture_time = start.elapsed();
        let mut previous = &initial;
        let mut next = vec![0; initial.len()];
        for (index, frame) in captured.frames.iter().enumerate().skip(1) {
            packed_step(previous, &mut next, stride, |l, c, r| {
                lut(program.rule, l, c, r)
            });
            if &next != frame {
                return Err(format!("GPU replay frame {index} differs from CPU"));
            }
            previous = frame;
        }
        if captured.final_frame != reference || captured.frames.len() != steps + 1 {
            return Err("Incomplete GPU replay".into());
        }
        let start = Instant::now();
        write_replay(path, &image, program.rule, &captured.frames)?;
        println!("verified_replay_frames: {}", captured.frames.len());
        println!("replay_capture_ms: {:.3}", ms(capture_time));
        println!("replay_write_ms: {:.3}", ms(start.elapsed()));
        println!("replay: {}", path.display());
    }
    Ok(())
}

fn median(mut times: [Duration; REPEATS]) -> Duration {
    times.sort_unstable();
    times[REPEATS / 2]
}

pub fn replay_experiment() -> Result<(), String> {
    let program = Program::parse(include_str!("../rule110.yae"))?;
    for (width, height, steps) in [(96, 17, 33), (1024, 256, 240), (2048, 512, 200)] {
        let stride = width / 32;
        let initial: Vec<_> = (0..stride * height)
            .map(|i| (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(7))
            .collect();
        let mut cpu = initial.clone();
        let mut next = vec![0; initial.len()];
        let mut reference = vec![initial.clone()];
        let start = Instant::now();
        for _ in 0..steps {
            packed_step(&cpu, &mut next, stride, |l, c, r| {
                lut(program.rule, l, c, r)
            });
            std::mem::swap(&mut cpu, &mut next);
            reference.push(cpu.clone());
        }
        let cpu_ms = start.elapsed().as_secs_f64() * 1000.;
        let mut timings = [[Duration::ZERO; 2]; REPEATS];
        for (sample, row) in timings.iter_mut().enumerate() {
            for variant in [sample % 2, 1 - sample % 2] {
                let mode = [Replay::PerFrame, Replay::Batched][variant];
                let run = gpu::run(
                    &program.expression,
                    &initial,
                    stride as u32,
                    steps,
                    mode,
                    None,
                )?;
                if run.frames != reference || run.final_frame != cpu {
                    return Err("Rule 110 replay differs from the CPU frames".into());
                }
                row[variant] = run.upload + run.update + run.download;
            }
        }
        println!(
            "field-replay width={width} height={height} steps={steps} frames={} gpu_return_bytes={} cpu_ms={cpu_ms:.4} per_frame_ms={:.4} batched_ms={:.4} parity=OK",
            steps + 1,
            steps * size_of_val(initial.as_slice()),
            median(timings.map(|row| row[0])).as_secs_f64() * 1000.,
            median(timings.map(|row| row[1])).as_secs_f64() * 1000.,
        );
    }
    Ok(())
}

fn lut(rule: u8, left: u32, center: u32, right: u32) -> u32 {
    let mut result = 0;
    for pattern in 0..8 {
        if rule >> pattern & 1 != 0 {
            let mask = |bit: u32, word: u32| if pattern & bit != 0 { word } else { !word };
            result |= mask(4, left) & mask(2, center) & mask(1, right);
        }
    }
    result
}

fn packed_step(
    current: &[u32],
    target: &mut [u32],
    stride: usize,
    evaluate: impl Fn(u32, u32, u32) -> u32,
) {
    for (row, out) in current
        .chunks_exact(stride)
        .zip(target.chunks_exact_mut(stride))
    {
        let update = |before, center, after| {
            evaluate(
                (center << 1) | (before >> 31),
                center,
                (center >> 1) | (after << 31),
            )
        };
        let last = stride - 1;
        out[0] = update(row[last], row[0], row[usize::from(stride > 1)]);
        if stride > 1 {
            for (dst, window) in out[1..last].iter_mut().zip(row.windows(3)) {
                *dst = update(window[0], window[1], window[2]);
            }
            out[last] = update(row[last - 1], row[last], row[0]);
        }
    }
}

fn cpu_packed(
    current: &mut Vec<u32>,
    target: &mut Vec<u32>,
    stride: usize,
    steps: usize,
    rule: u8,
) {
    fn evolve(
        current: &mut Vec<u32>,
        target: &mut Vec<u32>,
        stride: usize,
        steps: usize,
        evaluate: impl Fn(u32, u32, u32) -> u32 + Copy,
    ) {
        for _ in 0..steps {
            packed_step(current, target, stride, evaluate);
            std::mem::swap(current, target);
        }
    }
    if rule == 110 {
        evolve(current, target, stride, steps, |left, center, right| {
            (center ^ right) | (!left & center & right)
        });
    } else {
        evolve(current, target, stride, steps, |left, center, right| {
            lut(rule, left, center, right)
        });
    }
}

fn cpu_bytes(current: &mut Vec<u8>, target: &mut Vec<u8>, width: usize, steps: usize, rule: u8) {
    if rule == 110 {
        byte_generations(current, target, width, steps, |l, c, r| {
            (c ^ r) | (!l & c & r)
        });
    } else {
        byte_generations(current, target, width, steps, |l, c, r| {
            (rule >> ((l << 2) | (c << 1) | r)) & 1
        });
    }
}

fn byte_generations(
    current: &mut Vec<u8>,
    target: &mut Vec<u8>,
    width: usize,
    steps: usize,
    evaluate: impl Fn(u8, u8, u8) -> u8,
) {
    let last = width - 1;
    for _ in 0..steps {
        for (row, out) in current
            .chunks_exact(width)
            .zip(target.chunks_exact_mut(width))
        {
            out[0] = evaluate(row[last], row[0], row[1]);
            for (out, window) in out[1..last].iter_mut().zip(row.windows(3)) {
                *out = evaluate(window[0], window[1], window[2]);
            }
            out[last] = evaluate(row[last - 1], row[last], row[0]);
        }
        std::mem::swap(current, target);
    }
}

fn write_replay(path: &Path, image: &Image, rule: u8, frames: &[Vec<u32>]) -> Result<(), String> {
    let template = include_str!("../field-replay.html")
        .replace("YAE_WIDTH", &image.width.to_string())
        .replace("YAE_HEIGHT", &image.height.to_string())
        .replace("YAE_RULE", &rule.to_string());
    let (before, after) = template.split_once("YAE_FRAMES").unwrap();
    let file = File::create_new(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut file = BufWriter::new(file);
    let mut write = || -> std::io::Result<()> {
        file.write_all(before.as_bytes())?;
        for frame in frames {
            file.write_all(b"\"")?;
            for &word in frame {
                write!(file, "{word:08x}")?;
            }
            file.write_all(b"\",\n")?;
        }
        file.write_all(after.as_bytes())?;
        file.flush()
    };
    write().map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod linear_tests {
    use super::*;

    #[test]
    fn recognizes_exactly_eight_homogeneous_linear_rules() {
        let matched = (0..=255)
            .filter(|&rule| gpu::linear_taps(rule).is_some())
            .count();
        assert_eq!(matched, 8);
        assert_eq!(gpu::linear_taps(90), Some(5));
        assert_eq!(gpu::linear_taps(110), None);
    }

    #[test]
    #[ignore = "requires NVIDIA GPU and NVRTC"]
    fn linear_field_matches_cpu_and_reports_launch_count() -> Result<(), String> {
        let stride = 3;
        let input = [1, 0x8000_0000, 3, 0xff, 0x100, 0x0101_0101];
        for rule in (0..=255).filter(|&rule| gpu::linear_taps(rule).is_some()) {
            for steps in [0, 65, 131] {
                let mut reference = input.to_vec();
                cpu_packed(
                    &mut reference,
                    &mut vec![0; input.len()],
                    stride,
                    steps,
                    rule,
                );
                let actual = gpu::run(
                    "0u",
                    &input,
                    stride as u32,
                    steps,
                    Replay::None,
                    gpu::linear_taps(rule),
                )?;
                assert_eq!(actual.final_frame, reference, "rule={rule} steps={steps}");
                assert_eq!(actual.launches, steps.count_ones() as usize);
            }
        }
        Ok(())
    }
}
