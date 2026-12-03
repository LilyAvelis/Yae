#[inline(always)]
pub fn evaluate(mut value: u32, mut fetch: impl FnMut(usize) -> Option<[u32; 2]>) -> [u32; 3] {
    let mut registers = [0u32; 4];
    let mut pc = 0;
    for steps in 0..4096 {
        let Some([opcode, operand]) = fetch(pc) else {
            return [3, value, steps];
        };
        pc += 1;
        match opcode {
            0 => return [0, value, steps + 1],
            1 => value = value.wrapping_add(operand),
            2 => value = value.wrapping_mul(operand),
            3 => {
                if value < 10 {
                    pc = operand as usize;
                }
            }
            4 => value = operand,
            5 => {
                if value == 0 {
                    pc = operand as usize;
                }
            }
            6 => pc = operand as usize,
            7 => value = value.wrapping_sub(operand),
            8 => value &= operand,
            9 if operand == 0 => return [6, value, steps + 1],
            9 => value /= operand,
            10..=13 => {
                let Some(register) = registers.get_mut(operand as usize) else {
                    return [5, value, steps + 1];
                };
                match opcode {
                    10 => value = *register,
                    11 => *register = value,
                    12 => value = value.wrapping_add(*register),
                    13 if *register == 0 => return [6, value, steps + 1],
                    13 => value %= *register,
                    _ => unreachable!(),
                }
            }
            _ => return [4, value, steps + 1],
        }
    }
    [1, value, 4096]
}
