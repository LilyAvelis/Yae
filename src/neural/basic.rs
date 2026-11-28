use super::{Fixture, Sample};

pub(super) fn basic() -> [Fixture; 2] {
    [and_gate(), square_patterns()]
}

fn and_gate() -> Fixture {
    Fixture {
        stars: 1,
        name: "Логическое И",
        description: "Два бита включают выход, когда оба равны единице.",
        sizes: vec![3, 2],
        // ReLU(3 − 2a − 2b), ReLU(2a + 2b − 3).
        weights: vec![vec![-2., 2., -2., 2., 3., -3.]],
        classes: vec!["Выключено", "Включено"],
        samples: binary_samples(&[("00", 0), ("01", 0), ("10", 0), ("11", 1)]),
    }
}

fn square_patterns() -> Fixture {
    let patterns = vec![
        // Hidden layer: empty, top, bottom, left, right, main, anti, bias.
        // A pair detector uses +1 on its pixels, −1 elsewhere, and bias −1.
        -1., 1., -1., 1., -1., 1., -1., 0., // Top left
        -1., 1., -1., -1., 1., -1., 1., 0., // Top right
        -1., -1., 1., 1., -1., -1., 1., 0., // Bottom left
        -1., -1., 1., -1., 1., 1., -1., 0., // Bottom right
        1., -1., -1., -1., -1., -1., -1., 1., // Constant input
    ];
    let classes = vec![
        // An exact match scores 2. The fallback score is always 1.
        2., 0., 0., 0., 0., // Empty
        0., 2., 0., 0., 0., // Top
        0., 2., 0., 0., 0., // Bottom
        0., 0., 2., 0., 0., // Left
        0., 0., 2., 0., 0., // Right
        0., 0., 0., 2., 0., // Main diagonal
        0., 0., 0., 2., 0., // Antidiagonal
        0., 0., 0., 0., 1., // Constant
    ];
    Fixture {
        stars: 2,
        name: "Фигуры 2×2",
        description: "Четыре бита задают пиксели квадрата сверху вниз, слева направо. Сеть распознаёт пустой квадрат и три направления пары.",
        sizes: vec![5, 8, 5],
        weights: vec![patterns, classes],
        classes: vec![
            "Пусто",
            "Горизонтальная пара",
            "Вертикальная пара",
            "Диагональная пара",
            "Другая фигура",
        ],
        samples: binary_samples(&[
            ("0000", 0),
            ("0001", 4),
            ("0010", 4),
            ("0011", 1),
            ("0100", 4),
            ("0101", 2),
            ("0110", 3),
            ("0111", 4),
            ("1000", 4),
            ("1001", 3),
            ("1010", 2),
            ("1011", 4),
            ("1100", 1),
            ("1101", 4),
            ("1110", 4),
            ("1111", 4),
        ]),
    }
}

fn binary_samples(cases: &[(&'static str, usize)]) -> Vec<Sample> {
    cases
        .iter()
        .map(|&(name, expected)| {
            let mut input: Vec<_> = name.bytes().map(|bit| f32::from(bit - b'0')).collect();
            input.push(1.);
            Sample {
                name,
                input,
                expected,
            }
        })
        .collect()
}
