use super::{SOURCE, encode, percentile, ptr};
use crate::cuda::native::with_gpu;

const ROWS: u32 = 1 << 22;
const DIM_SIZE: u32 = 1 << 18;
const RESULT_WORDS: usize = 512;
const THRESHOLD: u32 = 500;
const WARMUP: usize = 10;
const SAMPLES: usize = 100;

struct Case {
    level: &'static str,
    distribution: &'static str,
    width: u32,
    command: &'static str,
}

const CASES: [Case; 3] = [
    Case {
        level: "★★★",
        distribution: "uniform",
        width: 2,
        command: "查表键|筛表值 500|计表数",
    },
    Case {
        level: "★★★★",
        distribution: "uniform",
        width: 4,
        command: "查表键|筛表值 500|组表汇",
    },
    Case {
        level: "★★★★",
        distribution: "skew",
        width: 4,
        command: "查表键|筛表值 500|组表汇",
    },
];

struct Fixture {
    facts: Vec<u32>,
    dimension: Vec<u32>,
    expected: [u64; RESULT_WORDS],
}

fn fixture(width: u32, skew: bool) -> Fixture {
    let mut seed = 0xa715_93e1u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let dimension: Vec<u32> = (0..DIM_SIZE)
        .map(|key| {
            let entry = random() & 0x1ff;
            if skew && key % 8 != 0 {
                entry & 256
            } else {
                entry
            }
        })
        .collect();
    let mut facts = Vec::with_capacity(ROWS as usize * width as usize);
    for _ in 0..ROWS {
        let key = random() % (DIM_SIZE + DIM_SIZE / 8);
        let amount = random() % 1000;
        facts.extend([key, amount]);
        if width == 4 {
            facts.extend([random() & 3, random() % 100_000]);
        }
    }
    let mut expected = [0; RESULT_WORDS];
    for row in facts.chunks_exact(width as usize) {
        let Some(&entry) = dimension.get(row[0] as usize) else {
            continue;
        };
        if entry & 256 == 0 || row[1] < THRESHOLD {
            continue;
        }
        if width == 2 {
            expected[0] += 1;
        } else if row[2] & 1 != 0 {
            let group = (entry & 255) as usize;
            expected[group * 2] += 1;
            expected[group * 2 + 1] += u64::from(row[3]);
        }
    }
    Fixture {
        facts,
        dimension,
        expected,
    }
}

pub(crate) fn bench() -> Result<(), String> {
    println!(
        "Galagern table: CUDA graph device events; setup and GPU verification excluded; host receives only status and timing."
    );
    with_gpu(SOURCE, |g| {
        let prepare = g.kernel(c"galagern_table_prepare")?;
        let run = g.kernel(c"galagern_table_run")?;
        let validate = g.kernel(c"galagern_table_validate")?;
        for case in CASES {
            let Fixture {
                facts,
                dimension,
                mut expected,
            } = fixture(case.width, case.distribution == "skew");
            let packet = g.upload(&encode(case.command)?)?;
            let invalid = g.upload(&encode("查表键|筛表值 nope|计表数")?)?;
            let facts = g.upload(&facts)?;
            let dimension = g.upload(&dimension)?;
            let golden = g.upload(&expected)?;
            expected[0] ^= 1;
            let wrong_golden = g.upload(&expected)?;
            let plan = g.allocate::<u32>(3)?;
            let out = g.allocate::<u64>(RESULT_WORDS)?;
            let status = g.allocate::<u32>(1)?;
            let enqueue = |packet_address: u64| {
                let (mut source, mut plan_address, mut out_address, mut width) =
                    (packet_address, plan.address(), out.address(), case.width);
                let mut args = [
                    ptr(&mut source),
                    ptr(&mut plan_address),
                    ptr(&mut out_address),
                    ptr(&mut width),
                ];
                // Both stages use buffers retained until the stream is synchronized.
                unsafe { g.launch(&prepare, [1, 1, 1], [256, 1, 1], &mut args)? };
                let (mut fact_address, mut rows, mut dim_address, mut dim_size) =
                    (facts.address(), ROWS, dimension.address(), DIM_SIZE);
                let mut args = [
                    ptr(&mut plan_address),
                    ptr(&mut fact_address),
                    ptr(&mut rows),
                    ptr(&mut width),
                    ptr(&mut dim_address),
                    ptr(&mut dim_size),
                    ptr(&mut out_address),
                ];
                unsafe { g.launch(&run, [512, 1, 1], [256, 1, 1], &mut args) }
            };
            let verify = |golden_address, expected_status| {
                let (mut plan_address, mut out_address, mut golden_address, mut status_address) = (
                    plan.address(),
                    out.address(),
                    golden_address,
                    status.address(),
                );
                let mut args = [
                    ptr(&mut plan_address),
                    ptr(&mut out_address),
                    ptr(&mut golden_address),
                    ptr(&mut status_address),
                ];
                unsafe { g.launch(&validate, [1, 1, 1], [1, 1, 1], &mut args)? };
                let actual = g.download(&status)?;
                if actual.as_slice() != [expected_status] {
                    return Err(format!(
                        "{}: expected GPU status {expected_status}, received {actual:?}",
                        case.level
                    ));
                }
                Ok(())
            };
            let graph = unsafe { g.capture(|| enqueue(packet.address()))? };
            graph.launch()?;
            verify(wrong_golden.address(), 7)?;
            enqueue(invalid.address())?;
            verify(golden.address(), 1)?;
            for _ in 0..WARMUP {
                graph.launch()?;
                verify(golden.address(), 0)?;
            }
            let mut samples = Vec::with_capacity(SAMPLES);
            for _ in 0..SAMPLES {
                samples.push(g.timed(|| graph.launch())?.1 * 1000.);
                verify(golden.address(), 0)?;
            }
            let median = percentile(&mut samples, 50);
            let p95 = percentile(&mut samples, 95);
            let result_words = if case.width == 2 { 1 } else { RESULT_WORDS };
            println!(
                "galagern-table level={} distribution={} rows={ROWS} fact_bytes={} index_bytes={} result_bytes={} n={SAMPLES} warmup={WARMUP} device_median_us={median:.3} device_p95_us={p95:.3} status=0",
                case.level,
                case.distribution,
                ROWS as usize * case.width as usize * size_of::<u32>(),
                DIM_SIZE as usize * size_of::<u32>(),
                result_words * size_of::<u64>(),
            );
        }
        Ok(())
    })
}
