//! Pointwise program layout shared by the DAO kernel and program builders.

pub const COMMAND: &str = "算图程";
pub const ROLES: [char; 5] = ['令', '左', '右', '参', '出'];
pub const MAX_CELLS: usize = 96;
pub const OUTPUTS: usize = 4;

#[repr(u32)]
#[derive(Clone, Copy)]
pub enum Op {
    X,
    Z,
    Constant,
    Phase,
    Add,
    Subtract,
    Multiply,
    Divide,
    Sqrt,
    Sin,
    Cos,
    Min,
    Clamp01,
}

impl Op {
    pub fn decode(word: u32) -> Option<Self> {
        const OPS: [Op; 13] = [
            Op::X,
            Op::Z,
            Op::Constant,
            Op::Phase,
            Op::Add,
            Op::Subtract,
            Op::Multiply,
            Op::Divide,
            Op::Sqrt,
            Op::Sin,
            Op::Cos,
            Op::Min,
            Op::Clamp01,
        ];
        OPS.get(word as usize).copied()
    }

    pub fn operands(self) -> usize {
        match self {
            Self::X | Self::Z | Self::Constant | Self::Phase => 0,
            Self::Sqrt | Self::Sin | Self::Cos | Self::Clamp01 => 1,
            Self::Add | Self::Subtract | Self::Multiply | Self::Divide | Self::Min => 2,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Node {
    pub op: Op,
    pub left: u32,
    pub right: u32,
    pub parameter: u32,
    pub output: u32,
}

impl Node {
    pub const EMPTY: Self = Self {
        op: Op::X,
        left: 0,
        right: 0,
        parameter: 0,
        output: 0,
    };

    pub fn words(self) -> [u32; 5] {
        [
            self.op as u32,
            self.left,
            self.right,
            self.parameter,
            self.output,
        ]
    }

    pub fn phase_rate(self) -> f64 {
        f64::from_bits(u64::from(self.left) | (u64::from(self.right) << 32))
    }
}
