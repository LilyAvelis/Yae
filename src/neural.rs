use crate::cuda::neural as gpu;
use std::fmt::Write;
use std::fs::File;
use std::io::Write as _;
use std::path::Path;

mod basic;
mod convert;
mod large;
mod series;
mod spatial;

pub use convert::{convert, export, run_model};
pub use series::compare;
pub use series::series;

struct Fixture {
    stars: u8,
    name: &'static str,
    description: &'static str,
    sizes: Vec<usize>,
    weights: Vec<Vec<f32>>,
    classes: Vec<&'static str>,
    samples: Vec<Sample>,
}

struct Sample {
    name: &'static str,
    input: Vec<f32>,
    expected: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Step {
    pub neurons: u32,
    pub destinations: u32,
    pub input_base: u32,
    pub input_stride: u32,
    pub weight_base: u32,
    pub weight_stride: u32,
    pub output_base: u32,
    pub output_stride: u32,
}

#[derive(Clone, Copy)]
struct Layer {
    base: usize,
    stride: usize,
    weights: usize,
    first_weight: usize,
    weight_stride: usize,
    side: usize,
    count: usize,
}

pub struct Network {
    pub atlas: Vec<f32>,
    pub steps: Vec<Step>,
    layers: Vec<Layer>,
}

impl Network {
    fn build(input: &[f32], sizes: &[usize], weights: &[Vec<f32>], tiled: bool) -> Self {
        let mut network = Self::empty(sizes, tiled);
        for (layer, weights) in network.layers.iter().zip(weights) {
            for (source, outgoing) in weights.chunks_exact(layer.weights).enumerate() {
                let start = layer.first_weight + source * layer.weight_stride;
                network.atlas[start..start + layer.weights].copy_from_slice(outgoing);
            }
        }
        for (index, &activation) in input.iter().enumerate() {
            network.atlas[index * network.layers[0].stride] = activation;
        }
        network
    }

    fn empty(sizes: &[usize], tiled: bool) -> Self {
        let mut atlas = Vec::new();
        let mut layers = Vec::new();
        for (i, &count) in sizes.iter().enumerate() {
            let destinations = sizes.get(i + 1).copied().unwrap_or(0);
            let side = (destinations + 1).isqrt();
            let side = side + usize::from(side * side < destinations + 1);
            let stride = if tiled { side * side } else { 1 };
            let base = atlas.len();
            let (first_weight, weight_stride, cells) = if tiled {
                (base + 1, stride, count * stride)
            } else {
                (base + count, destinations, count * (destinations + 1))
            };
            atlas.resize(base + cells, 0.);
            let layer = Layer {
                base,
                stride,
                weights: destinations,
                first_weight,
                weight_stride,
                side,
                count,
            };
            layers.push(layer);
        }
        let steps = layers
            .windows(2)
            .map(|pair| {
                let [src, dst] = [pair[0], pair[1]];
                Step {
                    neurons: src.count as u32,
                    destinations: dst.count as u32,
                    input_base: src.base as u32,
                    input_stride: src.stride as u32,
                    weight_base: src.first_weight as u32,
                    weight_stride: src.weight_stride as u32,
                    output_base: dst.base as u32,
                    output_stride: dst.stride as u32,
                }
            })
            .collect();
        Self {
            atlas,
            steps,
            layers,
        }
    }

    fn verify(&self, result: &[f32], expected: &[Vec<f32>]) -> Result<(), String> {
        let mut reference = self.atlas.clone();
        for (index, layer) in self.layers.iter().enumerate() {
            for (source, &value) in expected[index].iter().enumerate() {
                reference[layer.base + source * layer.stride] = value;
            }
        }
        if reference != result {
            return Err("GPU atlas differs from CPU activations or modified a weight".into());
        }
        Ok(())
    }
}

fn fixtures() -> [Fixture; 4] {
    let [first, second] = basic::basic();
    [first, second, spatial::spatial(), large::large()]
}

fn reference(input: &[f32], sizes: &[usize], weights: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut previous = input.to_vec();
    let mut layers = vec![previous.clone()];
    for (weights, &destinations) in weights.iter().zip(&sizes[1..]) {
        let mut next = vec![0f32; destinations];
        for (outgoing, activation) in weights.chunks_exact(destinations).zip(previous) {
            for (value, weight) in next.iter_mut().zip(outgoing) {
                *value += activation * weight;
            }
        }
        next.iter_mut().for_each(|value| *value = value.max(0.));
        layers.push(next.clone());
        previous = next;
    }
    layers
}

pub fn demo(view: Option<&Path>) -> Result<(), String> {
    let xor = [vec![1., -1., -1., 1.], vec![1., 1.]];
    let input_cases = [[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let sizes = [4096, 1023, 63];
    let input: Vec<_> = (0..sizes[0]).map(|i| (i % 7) as f32 - 3.).collect();
    let weight_sets: Vec<Vec<f32>> = sizes
        .windows(2)
        .map(|pair| {
            (0..pair[0] * pair[1])
                .map(|i| ((i * 5 + i / pair[1] * 3) % 11) as f32 - 5.)
                .collect()
        })
        .collect();
    let mut cases: Vec<_> = input_cases
        .iter()
        .map(|input| Network::build(input, &[2, 2, 1], &xor, true))
        .collect();
    let xor_view = 2;
    let edited_index = cases.len();
    let mut edited = Network::build(&input_cases[xor_view], &[2, 2, 1], &xor, true);
    edited.atlas[edited.layers[1].first_weight] = 0.;
    cases.push(edited);
    let wide = cases.len();
    for tiled in [true, false] {
        cases.push(Network::build(&input, &sizes, &weight_sets, tiled));
    }
    let measured = gpu::run(&cases)?;
    for (index, input) in input_cases.iter().enumerate() {
        let expected = reference(input, &[2, 2, 1], &xor);
        cases[index].verify(&measured[index].cells, &expected)?;
        let output = expected[2][0];
        if output != f32::from(input[0] != input[1]) {
            return Err("XOR network failed".into());
        }
        println!("XOR {:.0}, {:.0} -> {output:.0}", input[0], input[1]);
    }
    let edited_weights = [xor[0].clone(), vec![0., 1.]];
    let expected = reference(&input_cases[xor_view], &[2, 2, 1], &edited_weights);
    cases[edited_index].verify(&measured[edited_index].cells, &expected)?;
    if expected[2][0] != 0. {
        return Err("Edited weight did not change the XOR prediction as expected".into());
    }
    println!("XOR 1, 0 after editing one weight cell 1 -> 0: output 0");
    let expected = reference(&input, &sizes, &weight_sets);
    for i in wide..cases.len() {
        cases[i].verify(&measured[i].cells, &expected)?;
    }
    println!("wide network: 4096 -> 1023 -> 63");
    println!("tiled atlas cells: {}", cases[wide].atlas.len());
    println!("separate buffer cells: {}", cases[wide + 1].atlas.len());
    println!("tiled two layers ms: {:.4}", measured[wide].elapsed_ms);
    println!(
        "separate two layers ms: {:.4}",
        measured[wide + 1].elapsed_ms
    );
    if let Some(view) = view {
        write_view(view, &cases[xor_view], &measured[xor_view].cells)?;
        println!("view: {}", view.display());
    }
    Ok(())
}

fn write_view(path: &Path, net: &Network, computed: &[f32]) -> Result<(), String> {
    let mut diagrams = String::new();
    for (index, layer) in net.layers.iter().enumerate() {
        let labels = ["Вход", "Скрытый слой", "Выход"];
        write!(diagrams, "<section><h2>{}</h2>", labels[index]).unwrap();
        for neuron in 0..layer.count {
            write!(
                diagrams,
                "<div class='tile' style='--columns:{}' aria-label='Нейрон {}'>",
                layer.side,
                neuron + 1
            )
            .unwrap();
            let tile_start = layer.base + neuron * layer.stride;
            for (cell, &value) in computed[tile_start..tile_start + layer.stride]
                .iter()
                .enumerate()
            {
                if cell == 0 {
                    write!(
                        diagrams,
                        "<span class='value' title='Значение нейрона'>{value:.0}</span>"
                    )
                    .unwrap();
                } else if cell <= layer.weights {
                    write!(
                        diagrams,
                        "<span class='weight' title='Вес к нейрону {cell}'>{value:+.0}</span>"
                    )
                    .unwrap();
                } else {
                    diagrams.push_str("<span class='empty' title='Свободная ячейка'></span>");
                }
            }
            diagrams.push_str("</div>");
        }
        diagrams.push_str("</section>");
    }
    let html = include_str!("../neuron-atlas-view.html").replace("YAE_TILES", &diagrams);
    File::create_new(path)
        .and_then(|mut file| file.write_all(html.as_bytes()))
        .map_err(|error| format!("{}: {error}", path.display()))
}
