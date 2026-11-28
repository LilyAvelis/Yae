use super::*;

#[derive(Default)]
struct Report {
    predictions: Vec<(usize, Vec<f32>)>,
    times: Vec<f64>,
}

impl Report {
    fn median(&mut self) -> f64 {
        self.times.sort_unstable_by(f64::total_cmp);
        let n = self.times.len();
        (self.times[n / 2] + self.times[(n - 1) / 2]) / 2.
    }
}

pub fn series(view: Option<&Path>) -> Result<(), String> {
    let fixtures = fixtures();
    for fixture in &fixtures {
        validate(fixture)?;
    }
    let networks: Vec<_> = fixtures
        .iter()
        .map(|fixture| {
            Network::build(
                &fixture.samples[0].input,
                &fixture.sizes,
                &fixture.weights,
                true,
            )
        })
        .collect();
    let inputs: Vec<Vec<&[f32]>> = fixtures
        .iter()
        .map(|fixture| {
            fixture
                .samples
                .iter()
                .map(|sample| sample.input.as_slice())
                .collect()
        })
        .collect();
    let jobs: Vec<_> = networks
        .iter()
        .zip(&inputs)
        .map(|(network, inputs)| gpu::Job { network, inputs })
        .collect();
    let mut reports: [Report; 4] = std::array::from_fn(|_| Report::default());
    gpu::run_jobs(&jobs, |fixture_index, sample_index, measured| {
        let fixture = &fixtures[fixture_index];
        let sample = &fixture.samples[sample_index];
        let expected = reference(&sample.input, &fixture.sizes, &fixture.weights);
        let result = &expected[expected.len() - 1];
        let best = result[sample.expected];
        if result
            .iter()
            .enumerate()
            .any(|(index, &score)| index != sample.expected && score >= best)
        {
            return Err(format!(
                "{} / {} did not select '{}' uniquely. Scores: {result:?}",
                fixture.name, sample.name, fixture.classes[sample.expected]
            ));
        }
        networks[fixture_index]
            .verify(&measured.cells, &expected)
            .map_err(|error| format!("{} / {}: {error}", fixture.name, sample.name))?;
        let report = &mut reports[fixture_index];
        report.predictions.push((sample.expected, result.clone()));
        report.times.push(measured.elapsed_ms);
        Ok(())
    })?;
    println!(
        "stars\tname\tlayers\tweight_slots\tnonzero_weights\tatlas_cells\tverified\tgpu_resident_ms"
    );
    let mut cards = String::new();
    for ((fixture, network), report) in fixtures.iter().zip(networks).zip(&mut reports) {
        let dimensions: Vec<_> = fixture.sizes.iter().map(usize::to_string).collect();
        let shape = dimensions.join(" → ");
        let weight_slots: usize = fixture.weights.iter().map(Vec::len).sum();
        let nonzero = fixture
            .weights
            .iter()
            .flatten()
            .filter(|&&weight| weight != 0.)
            .count();
        let median = report.median();
        println!(
            "{}\t{}\t{}\t{weight_slots}\t{nonzero}\t{}\t{}/{}\t{median:.4}",
            fixture.stars,
            fixture.name,
            shape,
            network.atlas.len(),
            report.predictions.len(),
            fixture.samples.len()
        );
        if view.is_some() {
            let stars = "★".repeat(fixture.stars as usize);
            write!(cards, "<section><h2><span>{stars}</span> {}</h2><p>{}</p><p class='shape'>{shape}</p>
                <dl><div><dt>Ячеек весов</dt><dd>{weight_slots}</dd></div>
                <div><dt>Ненулевых связей</dt><dd>{nonzero}</dd></div>
                <div><dt>Время на GPU</dt><dd>{median:.3} мс</dd></div>
                <div><dt>Проверено</dt><dd>{}/{}</dd></div></dl>
                <details><summary>Входы и ответы</summary><table>
                <thead><tr><th>Вход</th><th>Класс</th><th>Оценки по классам</th></tr></thead><tbody>",
                fixture.name, fixture.description, report.predictions.len(), fixture.samples.len()).unwrap();
            for (sample, (class, scores)) in fixture.samples.iter().zip(&report.predictions) {
                let score_list = scores
                    .iter()
                    .map(|score| format!("{score:.0}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(
                    cards,
                    "<tr><td>{}</td><td>{}</td><td>{score_list}</td></tr>",
                    sample.name, fixture.classes[*class]
                )
                .unwrap();
            }
            write!(
                cards,
                "</tbody></table><p>Порядок классов — {}.</p></details></section>",
                fixture.classes.join(", ")
            )
            .unwrap();
        }
    }
    if let Some(path) = view {
        let html = include_str!("../../atlas-series-view.html").replace("YAE_CARDS", &cards);
        File::create_new(path)
            .and_then(|mut file| file.write_all(html.as_bytes()))
            .map_err(|error| format!("{}: {error}", path.display()))?;
        println!("report: {}", path.display());
    }
    Ok(())
}

pub fn compare() -> Result<(), String> {
    println!("stars\tyae_ms\tdense_same_cuda_ms\tcublas_dense_ms\tinputs");
    for fixture in fixtures() {
        validate(&fixture)?;
        let inputs: Vec<_> = fixture
            .samples
            .iter()
            .map(|sample| sample.input.as_slice())
            .collect();
        let expected: Vec<_> = inputs
            .iter()
            .map(|input| reference(input, &fixture.sizes, &fixture.weights))
            .collect();
        let first = Network::build(inputs[0], &fixture.sizes, &fixture.weights, true);
        let second = Network::build(inputs[0], &fixture.sizes, &fixture.weights, false);
        let mut reports = [Report::default(), Report::default()];
        let jobs = [
            gpu::Job {
                network: &first,
                inputs: &inputs,
            },
            gpu::Job {
                network: &second,
                inputs: &inputs,
            },
        ];
        gpu::run_jobs(&jobs, |job, index, result| {
            jobs[job].network.verify(&result.cells, &expected[index])?;
            reports[job].times.push(result.elapsed_ms);
            Ok(())
        })?;
        let cublas = if fixture.stars == 4 {
            let mut runs = Report::default();
            gpu::compare_cublas(
                &fixture.sizes,
                &fixture.weights,
                &inputs,
                |index, output, time| {
                    if &output != expected[index].last().unwrap() {
                        return Err("cuBLAS output differs from the CPU reference".into());
                    }
                    runs.times.push(time);
                    Ok(())
                },
            )?;
            format!("{:.4}", runs.median())
        } else {
            "-".into()
        };
        println!(
            "{}\t{:.4}\t{:.4}\t{cublas}\t{}",
            fixture.stars,
            reports[0].median(),
            reports[1].median(),
            inputs.len()
        );
    }
    Ok(())
}

fn validate(fixture: &Fixture) -> Result<(), String> {
    if fixture.sizes.len() < 2
        || fixture.sizes.contains(&0)
        || fixture.weights.len() != fixture.sizes.len() - 1
        || fixture.sizes.last().copied() != Some(fixture.classes.len())
        || fixture.samples.is_empty()
        || !fixture
            .weights
            .iter()
            .zip(fixture.sizes.windows(2))
            .all(|(weights, pair)| {
                weights.len() == pair[0] * pair[1] && weights.iter().all(|value| value.is_finite())
            })
        || !fixture.samples.iter().all(|sample| {
            sample.input.len() == fixture.sizes[0]
                && sample.expected < fixture.classes.len()
                && sample.input.iter().all(|value| value.is_finite())
        })
    {
        return Err(format!("Invalid fixture: {}", fixture.name));
    }
    Ok(())
}
