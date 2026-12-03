use super::os;
use crate::{
    benchmark::{CASES, COUNTS, cpu_batch, interpret, small_divisors},
    cuda::{self, GpuSample, native::Context},
};
use std::{fmt::Write, time::Instant};

const RUN: &str = "算图行 @根木";

fn accepted(device: &mut os::Device<'_, '_>, command: &str) -> Result<(), String> {
    let answer = device.execute(command, None)?;
    if answer.failed {
        return Err(format!("{command}: {}", answer.text));
    }
    Ok(())
}

fn install(
    device: &mut os::Device<'_, '_>,
    path: &str,
    file: &[u8],
) -> Result<Vec<[u32; 2]>, String> {
    let word = |offset: usize| u32::from_le_bytes(file[offset..offset + 4].try_into().unwrap());
    let (width, height) = (word(4), word(8));
    let cells: Vec<_> = (12..file.len())
        .step_by(8)
        .map(|offset| [word(offset), word(offset + 4)])
        .collect();
    let mut command = format!("作图置 {path} {width}x{height} 令:u32,参:u32 ");
    for plane in 0..2 {
        for cell in &cells {
            for byte in cell[plane].to_le_bytes() {
                write!(command, "{byte:02x}").unwrap();
            }
        }
    }
    accepted(device, &command)?;
    Ok(cells)
}

struct Sequence {
    count: usize,
    first: u32,
    period: u32,
    stride: u32,
}
impl Sequence {
    fn inputs(&self) -> Vec<u32> {
        (0..self.count as u32)
            .map(|n| {
                self.first
                    .wrapping_add((n % self.period).wrapping_mul(self.stride))
            })
            .collect()
    }

    fn prepare(&self, device: &mut os::Device<'_, '_>) -> Result<(), String> {
        accepted(
            device,
            &format!(
                "作数列 {} {} {} {}",
                self.count, self.first, self.period, self.stride
            ),
        )
    }
}

fn micros(duration: std::time::Duration) -> f64 {
    duration.as_secs_f64() * 1_000_000.0
}
fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn compare<const SAMPLES: usize>(
    device: &mut os::Device<'_, '_>,
    name: &str,
    file: &[u8],
    cells: &[[u32; 2]],
    sequence: Sequence,
    cpu: impl Fn(u32) -> u32,
    expected: impl Fn(u32) -> [u32; 3],
) -> Result<(), String> {
    let input = sequence.inputs();
    let count = input.len();
    sequence.prepare(device)?;
    accepted(device, RUN)?;

    let read_start = Instant::now();
    let actual = device.math_results()?;
    let read_us = micros(read_start.elapsed());
    let mut baseline = [GpuSample::default(); SAMPLES];
    let gpu = cuda::measure(file, &input, &mut baseline)?;
    for (index, (&input, legacy)) in input.iter().zip(&gpu).enumerate() {
        let got = [
            actual[index],
            actual[count + index],
            actual[2 * count + index],
        ];
        let expected = expected(input);
        if got != *legacy || got != expected || got[0] != 0 || got[1] != cpu(input) {
            return Err(format!(
                "{name}: input {input}, DAO {got:?}, old {legacy:?}, CPU {expected:?}"
            ));
        }
    }
    let mut dao = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        accepted(device, RUN)?;
        dao.push(micros(start.elapsed()));
    }

    let [native, planar, packed] = device.compare_math(cells, SAMPLES)?;
    if device.math_results()? != actual {
        return Err(format!("{name}: comparison changed result"));
    }
    println!(
        "{name}\t{count}\t{:.3}\t{:.3}\t{:.3}\t{native:.3}\t{planar:.3}\t{packed:.3}\t{:.3}\t{read_us:.3}",
        micros(cpu_batch::<_, SAMPLES>(&input, cpu)),
        median(baseline.iter().map(|it| micros(it.kernel)).collect()),
        median(baseline.iter().map(|it| micros(it.batch)).collect()),
        median(dao),
    );
    Ok(())
}

fn vm(device: &mut os::Device<'_, '_>) -> Result<(), String> {
    const SWARM: &[u8] = include_bytes!("../../../swarm.yae");
    accepted(device, "作址生 @根 程序")?;
    println!(
        "atlas\tcount\tcpu_native_us\told_kernel_us\told_batch_us\tyae_kernel_us\tab_planes_us\tab_paired_us\tdao_request_us\tfull_read_once_us"
    );
    for case in CASES {
        let cells = install(device, "@根木", case.atlas)?;
        for count in COUNTS {
            let first = if count == 1 { case.one } else { case.start };
            compare::<21>(
                device,
                case.name,
                case.atlas,
                &cells,
                Sequence {
                    count,
                    first,
                    period: case.period,
                    stride: 1,
                },
                case.native,
                |value| interpret(&cells, value),
            )?;
        }
    }
    let cells = install(device, "@根木", SWARM)?;
    compare::<5>(
        device,
        "swarm",
        SWARM,
        &cells,
        Sequence {
            count: 4_194_304,
            first: 0x85eb_ca77,
            period: 4_194_304,
            stride: 0x9e37_79b1,
        },
        |value| small_divisors(value)[1],
        small_divisors,
    )
}

fn batch(device: &mut os::Device<'_, '_>) -> Result<(), String> {
    const STAGES: usize = 32;
    const SAMPLES: usize = 21;
    const SWARM_COUNT: usize = 4_194_304;
    const SWARM_SAMPLES: usize = 5;
    let paths = ["@根木", "@根木木"];
    accepted(device, "作址生 @根 程序")?;
    accepted(device, "作址生 @根木 辅助")?;
    let programs = [
        install(device, paths[0], CASES[0].atlas)?,
        install(device, paths[1], CASES[1].atlas)?,
    ];
    let chain: Vec<_> = paths.into_iter().cycle().take(STAGES).collect();
    let packet = format!("算图批 {}", chain.join(" "));
    let commands: Vec<_> = chain
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let input = if index == 0 { "" } else { " 值" };
            format!("算图行 {path}{input}")
        })
        .collect();
    let submit = |device: &mut os::Device<'_, '_>, grouped| {
        if grouped {
            return accepted(device, &packet);
        }
        for command in &commands {
            accepted(device, command)?;
        }
        Ok(())
    };
    let cpu = |input| {
        (0..STAGES).fold([0, input, 0], |result, stage| {
            interpret(&programs[stage % programs.len()], result[1])
        })
    };
    println!("inputs\tstages\tcommand_bytes\tcpu_yae_us\tseparate_dao_us\tbatch_dao_us");
    for count in COUNTS.into_iter().chain([SWARM_COUNT]) {
        let sequence = Sequence {
            count,
            first: 0,
            period: 512,
            stride: 1,
        };
        let input = sequence.inputs();
        sequence.prepare(device)?;
        submit(device, false)?;
        let separate = device.math_results()?;
        submit(device, true)?;
        let grouped = device.math_results()?;
        if separate != grouped {
            return Err(format!(
                "{count} inputs: separate and batch DAO results differ"
            ));
        }
        for (index, &value) in input.iter().enumerate() {
            let got = [
                grouped[index],
                grouped[count + index],
                grouped[2 * count + index],
            ];
            if cpu(value) != got {
                return Err(format!(
                    "{count} inputs: batch DAO differs from CPU at {index}"
                ));
            }
        }
        let rounds = if count == SWARM_COUNT {
            SWARM_SAMPLES
        } else {
            SAMPLES
        };
        let mut samples: [Vec<f64>; 2] = std::array::from_fn(|_| Vec::with_capacity(rounds));
        for sample in 0..rounds {
            for index in [sample % 2, 1 - sample % 2] {
                let start = Instant::now();
                submit(device, index == 1)?;
                samples[index].push(micros(start.elapsed()));
            }
        }
        let [separate_us, grouped_us] = samples.map(median);
        let cpu_time = if count == SWARM_COUNT {
            cpu_batch::<_, SWARM_SAMPLES>(&input, cpu)
        } else {
            cpu_batch::<_, SAMPLES>(&input, cpu)
        };
        println!(
            "{count}\t{STAGES}\t{}\t{:.3}\t{separate_us:.3}\t{grouped_us:.3}",
            packet.len(),
            micros(cpu_time),
        );
    }
    Ok(())
}

fn brightness(context: &Context, device: &mut os::Device<'_, '_>) -> Result<(), String> {
    use cuda::matrix::brightness_input;
    use std::hint::black_box;

    const SAMPLES: usize = 21;
    let legacy = context.session(include_str!("../../../matrix.cu"))?;
    println!("case\twidth\tcpu_us\told_kernel_us\tyae_kernel_us\tdao_request_us");
    for width in [1024u32, 4096, 8192] {
        let count = width * width;
        let size = count as usize;
        accepted(device, &format!("作亮层 {width}"))?;
        let a = brightness_input(width, false);
        let b = brightness_input(width, true);
        let input_a = legacy.upload(&a)?;
        let input_b = legacy.upload(&b)?;
        for (command, entry, pixel_bytes) in [
            ("算亮和", c"add_layers", 2),
            ("算亮显", c"add_and_preview", 1),
        ] {
            accepted(device, command)?;
            let kernel = legacy.kernel(entry)?;
            let result = legacy.allocate::<u8>(size * pixel_bytes)?;
            let launch = || {
                let (mut a, mut b, mut out, mut count) = (
                    input_a.address(),
                    input_b.address(),
                    result.address(),
                    count,
                );
                let mut args = [
                    std::ptr::from_mut(&mut a).cast(),
                    std::ptr::from_mut(&mut b).cast(),
                    std::ptr::from_mut(&mut out).cast(),
                    std::ptr::from_mut(&mut count).cast(),
                ];
                unsafe {
                    legacy.launch(&kernel, [count.div_ceil(256), 1, 1], [256, 1, 1], &mut args)
                }
            };
            launch()?;
            legacy.sync()?;
            let old = legacy.download(&result)?;
            let actual = device.brightness_results(pixel_bytes)?;
            if old
                .iter()
                .copied()
                .ne(actual.iter().flat_map(|word| word.to_le_bytes()))
            {
                return Err(format!(
                    "{command}, {width}: old and native Yae planes differ"
                ));
            }
            let mut cpu = vec![0; old.len()];
            let mut cpu_us = Vec::with_capacity(SAMPLES);
            let (mut old_us, mut native_us, mut dao_us) = (
                Vec::with_capacity(SAMPLES),
                Vec::with_capacity(SAMPLES),
                Vec::with_capacity(SAMPLES),
            );
            for _ in 0..SAMPLES {
                let start = Instant::now();
                if pixel_bytes == 1 {
                    for ((out, &a), &b) in cpu.iter_mut().zip(black_box(&a)).zip(black_box(&b)) {
                        *out = ((u16::from(a) + u16::from(b)) >> 1) as u8;
                    }
                } else {
                    for ((out, &a), &b) in cpu
                        .chunks_exact_mut(2)
                        .zip(black_box(&a))
                        .zip(black_box(&b))
                    {
                        out.copy_from_slice(&(u16::from(a) + u16::from(b)).to_le_bytes());
                    }
                }
                black_box(&cpu);
                cpu_us.push(micros(start.elapsed()));
                old_us.push(legacy.timed(launch)?.1 * 1000.0);
                native_us.push(device.brightness_kernel_us()?);
                let start = Instant::now();
                accepted(device, command)?;
                dao_us.push(micros(start.elapsed()));
            }
            if old != cpu {
                return Err(format!("{command}, {width}: CPU and GPU results differ"));
            }
            println!(
                "{command}\t{width}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
                median(cpu_us),
                median(old_us),
                median(native_us),
                median(dao_us)
            );
        }
    }
    Ok(())
}

pub fn run(suite: Option<&str>) -> Result<(), String> {
    if !matches!(suite, None | Some("指令" | "亮度" | "批量")) {
        return Err("查算验 [指令|亮度|批量]".into());
    }
    let context = Context::open(0)?;
    let module = os::module(&context)?;
    let mut device = os::Device::boot(&module, None)?;
    if suite == Some("批量") {
        return batch(&mut device);
    }
    if suite != Some("亮度") {
        vm(&mut device)?;
    }
    if suite != Some("指令") {
        brightness(&context, &mut device)?;
    }
    Ok(())
}
