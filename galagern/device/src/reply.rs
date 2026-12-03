use crate::abi::{OK, REPLY_JSON, Reply, TOO_LARGE};

pub struct Json<'a> {
    bytes: &'a mut [u8],
    used: usize,
    overflow: bool,
}

impl<'a> Json<'a> {
    pub fn new(reply: &'a mut Reply) -> Self {
        reply.status = OK;
        reply.kind = REPLY_JSON;
        reply.len = 0;
        reply.reserved = 0;
        Self {
            bytes: &mut reply.bytes,
            used: 0,
            overflow: false,
        }
    }

    pub fn raw(&mut self, value: &str) {
        self.write(value.as_bytes());
    }

    fn write(&mut self, value: &[u8]) {
        let end = self.used + value.len();
        if let Some(dest) = self.bytes.get_mut(self.used..end) {
            dest.copy_from_slice(value);
            self.used = end;
        } else {
            self.overflow = true;
        }
    }

    pub fn text(&mut self, value: &[u8]) {
        self.raw("\"");
        for &byte in value {
            match byte {
                b'"' => self.raw("\\\""),
                b'\\' => self.raw("\\\\"),
                0..=31 => self.write(&[b'\\', b'u', b'0', b'0', hex(byte >> 4), hex(byte & 15)]),
                _ => self.write(&[byte]),
            }
        }
        self.raw("\"");
    }

    pub fn hex(&mut self, value: &[u8]) {
        self.raw("\"");
        for &byte in value {
            self.write(&[hex(byte >> 4), hex(byte & 15)]);
        }
        self.raw("\"");
    }

    pub fn number(&mut self, mut value: u32) {
        let mut digits = [0u8; 10];
        let mut start = digits.len();
        loop {
            start -= 1;
            digits[start] = b'0' + (value % 10) as u8;
            value /= 10;
            if value == 0 {
                break;
            }
        }
        self.write(&digits[start..]);
    }

    pub fn integer(&mut self, value: i32) {
        if value.is_negative() {
            self.raw("-");
        }
        self.number(value.unsigned_abs());
    }

    pub fn length(self) -> Result<u32, u32> {
        if self.overflow {
            Err(TOO_LARGE)
        } else {
            Ok(self.used as u32)
        }
    }
}

fn hex(nibble: u8) -> u8 {
    b"0123456789abcdef"[usize::from(nibble)]
}

// Same ordered alphabet as Deva-80 in the DAO filesystem tools.
const DEVA_SIGNS: &str =
    "ऄअआइईउऊऋऌऍऎएऐऑऒओऔकखगघङचछजझञटठडढणतथदधनऩपफबभमयरऱलळऴवशषसहॠॡॲॳॴॵॶॷॸॹॺॻॼॽॾॿ०१२३४५६७८९";

pub fn deva80(mut id: [u8; 32]) -> [u8; 123] {
    let mut result = [0; 123];
    let alphabet = DEVA_SIGNS.as_bytes();
    for symbol in result.chunks_exact_mut(3).rev() {
        let mut remainder = 0u16;
        for byte in &mut id {
            let current = remainder * 256 + u16::from(*byte);
            *byte = (current / 80) as u8;
            remainder = current % 80;
        }
        let start = usize::from(remainder) * 3;
        symbol.copy_from_slice(&alphabet[start..start + 3]);
    }
    result
}

const _: () = assert!(DEVA_SIGNS.len() == 80 * 3);
