use super::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize};
use std::io::{BufWriter, Read};

const MAGIC: &[u8; 8] = b"YAENET1\0";
const MAX_BYTES: usize = 256 * 1024 * 1024;
const MAX_LAYERS: usize = 64;

enum Format {
    Atlas,
    SafeTensors,
}

impl Format {
    fn from_path(path: &Path) -> Result<Self, String> {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some("yaenet") => Ok(Self::Atlas),
            Some("safetensors") => Ok(Self::SafeTensors),
            _ => Err(format!(
                "Expected .yaenet or .safetensors: {}",
                path.display()
            )),
        }
    }
}

struct Model {
    sizes: Vec<usize>,
    network: Network,
}

pub fn export(stars: usize, output: &Path) -> Result<(), String> {
    let fixture = match stars {
        1 => basic::basic().into_iter().next().unwrap(),
        2 => basic::basic().into_iter().nth(1).unwrap(),
        3 => spatial::spatial(),
        4 => large::large(),
        _ => return Err("Expected one to four stars".into()),
    };
    let model = Model {
        network: Network::build(
            &fixture.samples[0].input,
            &fixture.sizes,
            &fixture.weights,
            true,
        ),
        sizes: fixture.sizes,
    };
    model.save(output)?;
    println!("{}: {}", fixture.name, output.display());
    Ok(())
}

pub fn convert(input: &Path, output: &Path) -> Result<(), String> {
    let model = Model::load(input)?;
    model.save(output)?;
    println!("{} -> {}", input.display(), output.display());
    Ok(())
}

pub fn run_model(path: &Path, input: &[f32]) -> Result<(), String> {
    if !matches!(Format::from_path(path)?, Format::Atlas) {
        return Err("Convert the model to .yaenet before running it".into());
    }
    let mut model = Model::load(path)?;
    if !input.is_empty() {
        let layer = &model.network.layers[0];
        if input.len() != layer.count {
            return Err(format!(
                "Expected {} input values, got {}",
                layer.count,
                input.len()
            ));
        }
        for (source, &value) in input.iter().enumerate() {
            model.network.atlas[layer.base + source * layer.stride] = value;
        }
    }
    if model.network.atlas.iter().any(|value| !value.is_finite()) {
        return Err("Model execution requires finite FP32 values".into());
    }
    let results = gpu::run(std::slice::from_ref(&model.network))?;
    let layer = model.network.layers.last().unwrap();
    let scores = &results[0].cells[layer.base..layer.base + layer.count];
    println!("output: {scores:?}");
    Ok(())
}

impl Model {
    fn load(path: &Path) -> Result<Self, String> {
        let format = Format::from_path(path)?;
        let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let mut bytes = Vec::new();
        file.take(MAX_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| error.to_string())?;
        if bytes.len() > MAX_BYTES {
            return Err("Model file exceeds the 256 MiB converter limit".into());
        }
        match format {
            Format::Atlas => Self::read_atlas(&bytes),
            Format::SafeTensors => Self::read_tensors(&bytes),
        }
    }

    fn read_atlas(bytes: &[u8]) -> Result<Self, String> {
        let mut bytes = bytes
            .strip_prefix(MAGIC)
            .ok_or_else(|| "Invalid YAENET1 header".to_owned())?;
        let layer_count = take_u32(&mut bytes)? as usize;
        if !(2..=MAX_LAYERS).contains(&layer_count) {
            return Err("Invalid YAENET1 layer count".into());
        }
        let sizes = (0..layer_count)
            .map(|_| take_u32(&mut bytes).map(|size| size as usize))
            .collect::<Result<Vec<_>, _>>()?;
        let cells = check_shape(&sizes)?;
        if bytes.len() != cells * size_of::<f32>() {
            return Err("YAENET1 payload does not match its dimensions".into());
        }
        let mut network = Network::empty(&sizes, true);
        for (cell, value) in network.atlas.iter_mut().zip(floats(bytes)) {
            *cell = value;
        }
        for layer in &network.layers {
            for source in 0..layer.count {
                let start = layer.base + source * layer.stride;
                if network.atlas[start + 1 + layer.weights..start + layer.stride]
                    .iter()
                    .any(|cell| cell.to_bits() != 0)
                {
                    return Err("YAENET1 padding must contain positive zero".into());
                }
            }
        }
        Ok(Self { sizes, network })
    }

    fn read_tensors(bytes: &[u8]) -> Result<Self, String> {
        let tensors = SafeTensors::deserialize(bytes).map_err(|error| error.to_string())?;
        let tensor_count = tensors.names().len();
        if tensor_count == 0 || tensor_count > 2 * MAX_LAYERS - 1 {
            return Err("Invalid number of network tensors".into());
        }
        let mut sizes = Vec::new();
        let mut matrices = Vec::new();
        for i in 0..MAX_LAYERS - 1 {
            let Ok(matrix) = tensors.tensor(&weight_name(i)) else {
                break;
            };
            let [destinations, sources] = matrix.shape() else {
                return Err(format!("{} must have shape [out, in]", weight_name(i)));
            };
            if matrix.dtype() != Dtype::F32 {
                return Err(format!("{} must use FP32", weight_name(i)));
            }
            if let Some(&previous) = sizes.last() {
                if previous != *sources {
                    return Err(format!("Mismatched dimensions at {}", weight_name(i)));
                }
            } else {
                sizes.push(*sources);
            }
            sizes.push(*destinations);
            matrices.push(matrix);
        }
        check_shape(&sizes)?;
        let mut activations = Vec::new();
        for (index, width) in sizes.iter().enumerate() {
            let activation = tensors.tensor(&activation_name(index)).ok();
            if let Some(ref tensor) = activation
                && (tensor.dtype() != Dtype::F32 || tensor.shape() != [*width])
            {
                return Err(format!(
                    "{} must be an FP32 vector of length {width}",
                    activation_name(index)
                ));
            }
            activations.push(activation);
        }
        if matrices.len() + activations.iter().flatten().count() != tensor_count {
            return Err("Unsupported tensor name. Expected consecutive layers.N.weight and optional layers.N.activation".into());
        }

        let mut network = Network::empty(&sizes, true);
        for (layer, weight) in network.layers.iter().zip(matrices) {
            for (index, value) in floats(weight.data()).enumerate() {
                let (destination, source) = (index / layer.count, index % layer.count);
                network.atlas[layer.first_weight + source * layer.stride + destination] = value;
            }
        }
        for (layer, activation) in network.layers.iter().zip(activations) {
            if let Some(tensor) = activation {
                for (source, value) in floats(tensor.data()).enumerate() {
                    network.atlas[layer.base + source * layer.stride] = value;
                }
            }
        }
        Ok(Self { sizes, network })
    }

    fn save(&self, path: &Path) -> Result<(), String> {
        let format = Format::from_path(path)?;
        let directory = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut output = tempfile::NamedTempFile::new_in(directory)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        match format {
            Format::Atlas => {
                let mut writer = BufWriter::new(output.as_file_mut());
                let mut write = || -> std::io::Result<()> {
                    writer.write_all(MAGIC)?;
                    writer.write_all(&(self.sizes.len() as u32).to_le_bytes())?;
                    for &size in &self.sizes {
                        writer.write_all(&(size as u32).to_le_bytes())?;
                    }
                    for &value in &self.network.atlas {
                        writer.write_all(&value.to_le_bytes())?;
                    }
                    writer.flush()
                };
                write().map_err(|error| format!("{}: {error}", path.display()))?;
            }
            Format::SafeTensors => {
                let data = self.tensor_bytes()?;
                if data.len() > MAX_BYTES {
                    return Err("SafeTensors output exceeds the 256 MiB converter limit".into());
                }
                output
                    .write_all(&data)
                    .map_err(|error| format!("{}: {error}", path.display()))?;
            }
        }
        output
            .persist_noclobber(path)
            .map(|_| ())
            .map_err(|error| format!("{}: {}", path.display(), error.error))
    }

    fn tensor_bytes(&self) -> Result<Vec<u8>, String> {
        let mut tensors = Vec::new();
        for (i, layer) in self.network.layers.iter().enumerate() {
            let activations = (0..layer.count)
                .flat_map(|source| {
                    self.network.atlas[layer.base + source * layer.stride].to_le_bytes()
                })
                .collect::<Vec<_>>();
            tensors.push((activation_name(i), vec![layer.count], activations));
            if layer.weights != 0 {
                let mut matrix = Vec::with_capacity(layer.count * layer.weights * size_of::<f32>());
                for destination in 0..layer.weights {
                    for source in 0..layer.count {
                        matrix.extend(
                            self.network.atlas
                                [layer.first_weight + source * layer.stride + destination]
                                .to_le_bytes(),
                        );
                    }
                }
                tensors.push((weight_name(i), vec![layer.weights, layer.count], matrix));
            }
        }
        let views = tensors
            .iter()
            .map(|(name, shape, data)| {
                TensorView::new(Dtype::F32, shape.clone(), data).map(|view| (name, view))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        serialize(views, None).map_err(|error| error.to_string())
    }
}

fn check_shape(sizes: &[usize]) -> Result<usize, String> {
    if !(2..=MAX_LAYERS).contains(&sizes.len())
        || sizes.iter().any(|size| !(1..=32_768).contains(size))
    {
        return Err("Expected 2 to 64 layers with 1 to 32768 neurons each".into());
    }
    let mut cells = 0;
    for (index, &count) in sizes.iter().enumerate() {
        let entries = sizes.get(index + 1).copied().unwrap_or(0) + 1;
        let root = entries.isqrt();
        let side = root + usize::from(root * root < entries);
        cells += count * side * side;
        if cells > (MAX_BYTES - 12 - MAX_LAYERS * size_of::<u32>()) / size_of::<f32>() {
            return Err("Model atlas would exceed the 256 MiB converter limit".into());
        }
    }
    Ok(cells)
}

fn weight_name(i: usize) -> String {
    format!("layers.{i}.weight")
}
fn activation_name(i: usize) -> String {
    format!("layers.{i}.activation")
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
}

fn take_u32(bytes: &mut &[u8]) -> Result<u32, String> {
    let (word, rest) = bytes
        .split_first_chunk::<4>()
        .ok_or_else(|| "Truncated YAENET1 header".to_owned())?;
    *bytes = rest;
    Ok(u32::from_le_bytes(*word))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_tensor_preserves_destination_order() {
        let weights: Vec<_> = [1.0f32, -2., 4., 0., 3., -5.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let input: Vec<_> = [2.0f32, 1., 3.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let bytes = serialize(
            [
                (
                    "layers.0.weight",
                    TensorView::new(Dtype::F32, vec![2, 3], &weights).unwrap(),
                ),
                (
                    "layers.0.activation",
                    TensorView::new(Dtype::F32, vec![3], &input).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();
        let model = Model::read_tensors(&bytes).unwrap();
        assert_eq!(
            model.network.atlas,
            vec![2., 1., 0., 0., 1., -2., 3., 0., 3., 4., -5., 0., 0., 0.]
        );
        let encoded = model.tensor_bytes().unwrap();
        let roundtrip = SafeTensors::deserialize(&encoded).unwrap();
        assert_eq!(roundtrip.tensor("layers.0.weight").unwrap().data(), weights);
        assert_eq!(
            roundtrip.tensor("layers.0.activation").unwrap().data(),
            input
        );
    }
}
