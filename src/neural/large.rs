use super::{Fixture, Sample};

// Four bands of 512 nonnegative sensors. A final input is a constant bias.
// Each test declares the band carrying the signal independently of inference.
fn signal(class: usize, noisy: bool) -> Vec<f32> {
    let mut x = vec![0.0; 2049];
    for band in 0..4 {
        for i in 0..512 {
            x[band * 512 + i] = if band == class {
                if noisy && i % 17 == 0 { 0.0 } else { 4.0 }
            } else if noisy && (i + band * 3) % 19 == 0 {
                2.0
            } else if noisy && (i + band) % 3 == 0 {
                1.0
            } else {
                0.0
            };
        }
    }
    x[2048] = 1.0;
    x
}

pub(super) fn large() -> Fixture {
    const N: usize = 2048;
    const BAND: usize = 512;
    const FEATURES: usize = 64;
    let mut weights = Vec::new();

    // Stage 1: sensor-wise noise gate ReLU(sensor - 1).
    let mut gate = vec![0.0; (N + 1) * N];
    for i in 0..N {
        gate[i * N + i] = 1.0;
        gate[N * N + i] = -1.0;
    }
    weights.push(gate);

    // Stage 2: local spatial contrast: ReLU(2*center + next - previous).
    // Cyclic neighbours stay within each band.
    let mut local = vec![0.0; N * N];
    for dst in 0..N {
        let base = (dst / BAND) * BAND;
        let pos = dst % BAND;
        let previous = base + (pos + BAND - 1) % BAND;
        let next = base + (pos + 1) % BAND;
        local[dst * N + dst] = 2.0;
        local[next * N + dst] = 1.0;
        local[previous * N + dst] = -1.0;
    }
    weights.push(local);

    // Stage 3: each feature compares a 32-sensor block with the same
    // block in the next band, retaining only positive evidence.
    let mut compare = vec![0.0; N * FEATURES];
    for band in 0..4 {
        for block in 0..16 {
            let dst = band * 16 + block;
            for i in 0..32 {
                let offset = block * 32 + i;
                compare[(band * BAND + offset) * FEATURES + dst] = 1.0;
                compare[(((band + 1) % 4) * BAND + offset) * FEATURES + dst] = -1.0;
            }
        }
    }
    weights.push(compare);

    // Classification: sum each band's 16 positive block comparisons.
    let mut output = vec![0.0; FEATURES * 4];
    for src in 0..FEATURES {
        output[src * 4 + src / 16] = 1.0;
    }
    weights.push(output);

    Fixture {
        stars: 4,
        name: "Распознавание сигнала",
        description: "Сеть читает 2048 датчиков, подавляет слабый шум, вычисляет локальный контраст, сравнивает блоки и определяет полосу с сигналом.",
        sizes: vec![N + 1, N, N, FEATURES, 4],
        weights,
        classes: vec!["сигнал A", "сигнал B", "сигнал C", "сигнал D"],
        samples: vec![
            Sample {
                name: "A без помех",
                input: signal(0, false),
                expected: 0,
            },
            Sample {
                name: "B без помех",
                input: signal(1, false),
                expected: 1,
            },
            Sample {
                name: "C без помех",
                input: signal(2, false),
                expected: 2,
            },
            Sample {
                name: "D без помех",
                input: signal(3, false),
                expected: 3,
            },
            Sample {
                name: "A с помехами и пропусками",
                input: signal(0, true),
                expected: 0,
            },
            Sample {
                name: "B с помехами и пропусками",
                input: signal(1, true),
                expected: 1,
            },
            Sample {
                name: "C с помехами и пропусками",
                input: signal(2, true),
                expected: 2,
            },
            Sample {
                name: "D с помехами и пропусками",
                input: signal(3, true),
                expected: 3,
            },
        ],
    }
}
