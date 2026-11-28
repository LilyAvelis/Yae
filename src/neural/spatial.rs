use super::{Fixture, Sample};

const SIDE: usize = 8;
const PIXELS: usize = SIDE * SIDE;
const LINE_LENGTH: isize = 4;
const DIRECTIONS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];

pub(super) fn spatial() -> Fixture {
    // Each valid window uses the same four-tap filter for its direction.
    // Expand the sliding filters into a sparse, source-major dense matrix.
    let mut windows = Vec::new();
    for (class, &(dx, dy)) in DIRECTIONS.iter().enumerate() {
        for y in 0..SIDE as isize {
            for x in 0..SIDE as isize {
                let end_x = x + (LINE_LENGTH - 1) * dx;
                let end_y = y + (LINE_LENGTH - 1) * dy;
                if (0..SIDE as isize).contains(&end_x) && (0..SIDE as isize).contains(&end_y) {
                    windows.push((class, x, y, dx, dy));
                }
            }
        }
    }

    let detectors = windows.len() + 1;
    let classes = vec![
        "горизонталь",
        "вертикаль",
        "диагональ вправо",
        "диагональ влево",
        "нет линии",
    ];
    let outputs = classes.len();
    let mut filters = vec![0.0; (PIXELS + 1) * detectors];
    let mut counts = vec![0.0; detectors * outputs];
    for (detector, (class, x, y, dx, dy)) in windows.into_iter().enumerate() {
        for step in 0..LINE_LENGTH {
            let pixel = (y + step * dy) as usize * SIDE + (x + step * dx) as usize;
            filters[pixel * detectors + detector] = 1.0;
        }
        // A binary window scores one exactly when all four pixels are lit.
        filters[PIXELS * detectors + detector] = -(LINE_LENGTH - 1) as f32;
        counts[detector * outputs + class] = 1.0;
    }
    // Carry the constant input through both layers for the no-line baseline.
    filters[PIXELS * detectors + detectors - 1] = 1.0;
    counts[(detectors - 1) * outputs + outputs - 1] = 1.0;

    let mut scores = vec![0.0; outputs * outputs];
    for class in 0..DIRECTIONS.len() {
        scores[class * outputs + class] = 2.0;
    }
    scores[outputs * outputs - 1] = 1.0;

    Fixture {
        stars: 3,
        name: "Детектор линий",
        description: "Фильтры ищут отрезки из четырёх пикселей на поле 8×8. Сеть подсчитывает совпадения в каждом направлении и выбирает класс.",
        sizes: vec![PIXELS + 1, detectors, outputs, outputs],
        weights: vec![filters, counts, scores],
        classes,
        samples: vec![
            sample(
                "Горизонталь у верхнего края",
                &[(0, 0), (1, 0), (2, 0), (3, 0)],
                0,
            ),
            sample(
                "Сдвинутая горизонталь с шумом",
                &[(2, 6), (3, 6), (4, 6), (5, 6), (6, 6), (1, 1), (5, 2)],
                0,
            ),
            sample(
                "Вертикаль у правого края",
                &[(7, 4), (7, 5), (7, 6), (7, 7)],
                1,
            ),
            sample(
                "Сдвинутая вертикаль с шумом",
                &[(2, 1), (2, 2), (2, 3), (2, 4), (1, 3), (3, 3), (5, 6)],
                1,
            ),
            sample(
                "Диагональ вправо у нижнего края",
                &[(4, 4), (5, 5), (6, 6), (7, 7)],
                2,
            ),
            sample(
                "Сдвинутая диагональ вправо с шумом",
                &[(1, 2), (2, 3), (3, 4), (4, 5), (0, 7), (6, 2)],
                2,
            ),
            sample(
                "Диагональ влево у левого края",
                &[(3, 4), (2, 5), (1, 6), (0, 7)],
                3,
            ),
            sample(
                "Сдвинутая диагональ влево с шумом",
                &[(7, 1), (6, 2), (5, 3), (4, 4), (1, 4), (7, 6)],
                3,
            ),
            sample("Пустое поле", &[], 4),
            sample(
                "Короткие фрагменты",
                &[
                    (0, 0),
                    (1, 0),
                    (2, 0),
                    (4, 0),
                    (7, 2),
                    (7, 3),
                    (7, 4),
                    (3, 6),
                ],
                4,
            ),
        ],
    }
}

fn sample(name: &'static str, lit: &[(usize, usize)], expected: usize) -> Sample {
    let mut input = vec![0.0; PIXELS + 1];
    for &(x, y) in lit {
        input[y * SIDE + x] = 1.0;
    }
    input[PIXELS] = 1.0;
    Sample {
        name,
        input,
        expected,
    }
}
