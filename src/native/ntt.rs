pub(super) const P1: u32 = 2_013_265_921;
pub(super) const P2: u32 = 1_811_939_329;

pub(super) fn pow_mod(mut base: u32, mut exponent: u32, modulus: u32) -> u32 {
    let product = |a, b| (u64::from(a) * u64::from(b) % u64::from(modulus)) as u32;
    let mut out = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            out = product(out, base);
        }
        base = product(base, base);
        exponent >>= 1;
    }
    out
}
