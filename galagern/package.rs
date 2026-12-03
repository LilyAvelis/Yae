use core::fmt;

use crate::abi::{
    BYTECODE_VERSION, MAX_LABEL_BYTES, MAX_NAME_BYTES, MAX_PROGRAM_BYTES, OP_EXIT,
    OP_EXPECT_DENIED, OP_HISTOGRAM, OP_PUBLISH, OP_WAIT,
};

pub enum Operation<'a> {
    Wait(&'a str),
    Publish {
        label: &'a str,
        reader: &'a str,
        data: &'a [u8],
    },
    Histogram,
    ExpectDenied,
    Exit,
}

#[derive(Debug)]
pub enum Error {
    InvalidName,
    InvalidLabel,
    TooLarge,
    MissingObject,
    MissingExit,
    InstructionsAfterExit,
}

pub struct Package<'a> {
    name: &'a str,
    code: [u8; MAX_PROGRAM_BYTES],
    len: usize,
}

impl<'a> Package<'a> {
    pub fn assemble(name: &'a str, operations: &[Operation<'_>]) -> Result<Self, Error> {
        if !valid_text(name, MAX_NAME_BYTES) || !name.bytes().all(can_print_name_byte) {
            return Err(Error::InvalidName);
        }
        let Some((Operation::Exit, body)) = operations.split_last() else {
            return Err(Error::MissingExit);
        };
        let mut package = Self {
            name,
            code: [0; MAX_PROGRAM_BYTES],
            len: 0,
        };
        package.append(&[BYTECODE_VERSION])?;
        let mut opened = false;
        for operation in body {
            match operation {
                Operation::Wait(label) => {
                    package.append(&[OP_WAIT])?;
                    package.label(label)?;
                    opened = true;
                }
                Operation::Publish {
                    label,
                    reader,
                    data,
                } => {
                    if !valid_text(reader, MAX_NAME_BYTES) {
                        return Err(Error::InvalidName);
                    }
                    package.append(&[OP_PUBLISH])?;
                    package.label(label)?;
                    package.operand(reader.as_bytes())?;
                    package.operand(data)?;
                    opened = true;
                }
                Operation::Histogram if opened => package.append(&[OP_HISTOGRAM])?,
                Operation::ExpectDenied if opened => package.append(&[OP_EXPECT_DENIED])?,
                Operation::Histogram | Operation::ExpectDenied => return Err(Error::MissingObject),
                Operation::Exit => return Err(Error::InstructionsAfterExit),
            }
        }
        package.append(&[OP_EXIT])?;
        Ok(package)
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.code[..self.len]
    }

    pub fn install_command(&self) -> impl fmt::Display + '_ {
        Install {
            name: self.name,
            code: self.as_bytes(),
        }
    }

    fn append(&mut self, value: &[u8]) -> Result<(), Error> {
        let end = self.len.checked_add(value.len()).ok_or(Error::TooLarge)?;
        self.code
            .get_mut(self.len..end)
            .ok_or(Error::TooLarge)?
            .copy_from_slice(value);
        self.len = end;
        Ok(())
    }

    fn label(&mut self, value: &str) -> Result<(), Error> {
        if !valid_text(value, MAX_LABEL_BYTES) {
            return Err(Error::InvalidLabel);
        }
        self.operand(value.as_bytes())
    }

    fn operand(&mut self, value: &[u8]) -> Result<(), Error> {
        let len = u8::try_from(value.len()).map_err(|_| Error::TooLarge)?;
        self.append(&[len])?;
        self.append(value)
    }
}

fn valid_text(value: &str, limit: usize) -> bool {
    !value.is_empty() && value.len() <= limit && !value.as_bytes().contains(&0)
}

fn can_print_name_byte(byte: u8) -> bool {
    !byte.is_ascii_control() || matches!(byte, 8 | 12 | b'\n' | b'\r' | b'\t')
}

struct Install<'a> {
    name: &'a str,
    code: &'a [u8],
}

impl fmt::Display for Install<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        use fmt::Write;

        out.write_str("作程装 ")?;
        if self
            .name
            .bytes()
            .any(|byte| byte.is_ascii_control() || matches!(byte, b' ' | b'"' | b'|'))
        {
            out.write_char('"')?;
            for ch in self.name.chars() {
                match ch {
                    '"' => out.write_str("\\\""),
                    '\\' => out.write_str("\\\\"),
                    '\x08' => out.write_str("\\b"),
                    '\x0c' => out.write_str("\\f"),
                    '\n' => out.write_str("\\n"),
                    '\r' => out.write_str("\\r"),
                    '\t' => out.write_str("\\t"),
                    _ => out.write_char(ch),
                }?;
            }
            out.write_char('"')?;
        } else {
            out.write_str(self.name)?;
        }
        out.write_char(' ')?;
        for byte in self.code {
            write!(out, "{byte:02x}")?;
        }
        Ok(())
    }
}
