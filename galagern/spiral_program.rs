//! Build the spiral as topologically ordered objects with typed references.

#[allow(dead_code)]
#[path = "atlas_program.rs"]
pub mod format;

use format::{MAX_CELLS, Node, Op, ROLES};
use std::fmt::Write;

struct Builder(Vec<Node>);

impl Builder {
    fn push(&mut self, op: Op, left: u32, right: u32, parameter: u32) -> u32 {
        let id = self.0.len() as u32;
        self.0.push(Node {
            op,
            left,
            right,
            parameter,
            output: 0,
        });
        id
    }

    fn unary(&mut self, op: Op, input: u32) -> u32 {
        self.push(op, input, 0, 0)
    }

    fn binary(&mut self, op: Op, left: u32, right: u32) -> u32 {
        self.push(op, left, right, 0)
    }

    fn with_constant(&mut self, op: Op, input: u32, value: f32) -> u32 {
        let literal = self.constant(value);
        self.binary(op, input, literal)
    }

    fn constant(&mut self, value: f32) -> u32 {
        self.push(Op::Constant, 0, 0, value.to_bits())
    }

    fn phase(&mut self, radians_per_second: f64) -> u32 {
        let bits = radians_per_second.to_bits();
        self.push(Op::Phase, bits as u32, (bits >> 32) as u32, 0)
    }

    fn output(&mut self, plane: u32, node: u32) {
        self.0[node as usize].output = plane;
    }
}

pub fn spiral() -> Vec<Node> {
    use Op::*;
    let mut graph = Builder(Vec::new());
    let x = graph.push(X, 0, 0, 0);
    let z = graph.push(Z, 0, 0, 0);
    let x_sq = graph.binary(Multiply, x, x);
    let z_sq = graph.binary(Multiply, z, z);
    let radius_sq = graph.binary(Add, x_sq, z_sq);
    let radius = graph.unary(Sqrt, radius_sq);

    let x_minus_z = graph.binary(Subtract, x_sq, z_sq);
    let cos_angle = graph.binary(Divide, x_minus_z, radius_sq);
    let doubled_x = graph.with_constant(Multiply, x, 2.0);
    let cross = graph.binary(Multiply, doubled_x, z);
    let sin_angle = graph.binary(Divide, cross, radius_sq);

    let spiral_rate = graph.phase(-3.1);
    let radial = graph.with_constant(Multiply, radius, 1.02);
    let phase = graph.binary(Add, radial, spiral_rate);
    let crest_cos = graph.unary(Cos, phase);
    let crest_sin = graph.unary(Sin, phase);
    let crest_x = graph.binary(Multiply, crest_cos, cos_angle);
    let crest_z = graph.binary(Multiply, crest_sin, sin_angle);
    let crest = graph.binary(Add, crest_x, crest_z);

    let tint_phase = graph.with_constant(Add, phase, 0.7);
    let tint_sin = graph.unary(Sin, tint_phase);
    let tint_cos = graph.unary(Cos, tint_phase);
    let tint_x = graph.binary(Multiply, tint_sin, cos_angle);
    let tint_z = graph.binary(Multiply, tint_cos, sin_angle);
    let color_wave = graph.binary(Subtract, tint_x, tint_z);

    let diagonal = graph.binary(Add, x, z);
    let ripple_rate = graph.phase(2.2);
    let ripple_base = graph.with_constant(Multiply, diagonal, 0.39);
    let ripple_phase = graph.binary(Add, ripple_base, ripple_rate);
    let ripple = graph.unary(Sin, ripple_phase);

    let envelope_base = graph.with_constant(Divide, radius, 3.0);
    let envelope = graph.with_constant(Min, envelope_base, 1.0);
    let mix_half = graph.with_constant(Multiply, color_wave, 0.5);
    let mix_delta = graph.binary(Multiply, mix_half, envelope);
    let mix = graph.with_constant(Add, mix_delta, 0.5);
    let glow_quarter = graph.with_constant(Multiply, crest, 0.25);
    let glow_delta = graph.binary(Multiply, glow_quarter, envelope);
    let glow_base = graph.with_constant(Add, glow_delta, 0.7);
    let glow = graph.unary(Clamp01, glow_base);

    let height_crest = graph.with_constant(Multiply, crest, 49.0);
    let height_crest = graph.binary(Multiply, height_crest, envelope);
    let height_base = graph.with_constant(Add, height_crest, 86.0);
    let height_ripple = graph.with_constant(Multiply, ripple, 23.0);
    let height = graph.binary(Add, height_base, height_ripple);
    graph.output(1, height);

    let red_delta = graph.with_constant(Multiply, mix, 83.0);
    let red_initial = graph.constant(113.0);
    let red = graph.binary(Subtract, red_initial, red_delta);
    let red = graph.binary(Multiply, red, glow);
    graph.output(2, red);

    let green_delta = graph.with_constant(Multiply, mix, 160.0);
    let green = graph.with_constant(Add, green_delta, 76.0);
    let green = graph.binary(Multiply, green, glow);
    graph.output(3, green);

    let blue_delta = graph.with_constant(Multiply, mix, 24.0);
    let blue_initial = graph.constant(246.0);
    let blue = graph.binary(Subtract, blue_initial, blue_delta);
    let blue = graph.binary(Multiply, blue, glow);
    graph.output(4, blue);

    assert!(graph.0.len() <= MAX_CELLS);
    graph.0
}

pub fn install_command(address: &str, nodes: &[Node]) -> String {
    let mut command = format!("作图置 {address} {} ", nodes.len());
    for (index, role) in ROLES.iter().enumerate() {
        if index != 0 {
            command.push(',');
        }
        write!(command, "{role}:u32").unwrap();
    }
    command.push(' ');
    for plane in 0..ROLES.len() {
        for node in nodes {
            for byte in node.words()[plane].to_le_bytes() {
                write!(command, "{byte:02x}").unwrap();
            }
        }
    }
    command
}
