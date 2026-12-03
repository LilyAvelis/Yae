//! The device command tree and the UTF-8 arguments at its leaves.

use crate::atlas::{MAX_PLANES, MAX_RANK};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidUtf8,
    UnknownCommand,
    MissingArgument,
    TrailingArguments,
    InvalidEscape,
    UnterminatedQuote,
    UnexpectedQuote,
    InvalidNumber,
    InvalidHex,
    InvalidAtlasSpec,
    OutputTooSmall,
}

const GLYPH_BYTES: usize = 3;
const ROUTE_BYTES: usize = 3 * GLYPH_BYTES;

macro_rules! command_tree {
    ($($name:ident => $route:expr, $description:literal;)*) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum Command {
            $($name,)*
        }

        // Keep the children of each prefix contiguous for descent and enumeration.
        pub const COMMANDS: &[Command] = &[$(Command::$name,)*];

        impl Command {
            pub const fn as_bytes(self) -> &'static [u8] {
                match self {
                    $(Self::$name => $route.as_bytes(),)*
                }
            }

            pub const fn description(self) -> &'static str {
                match self {
                    $(Self::$name => $description,)*
                }
            }
        }
    };
}

command_tree! {
    AddressCreate => "作址生", "建立子块并取得分配的地址";
    AddressBind => "作址系", "把值的快照绑定到地址";
    AddressLabel => "作址标", "更改块的显示名并保留地址";
    AddressRemove => "作址去", "移除叶块并返回父地址";
    AddressGrant => "作址授", "授予指定程序读取地址的权限";
    AtlasBind => "作图置", "把多维图集写入地址";
    AtlasAppend => "作图添", "向图集添加同形的类型化平面";
    AtlasWave => crate::abi::DESKTOP_WAVE_COMMAND, "在显存中生成螺旋波图集";
    MathInputs => "作数列", "在显存中生成数值图集";
    BrightInputs => "作亮层", "在显存中生成两层亮度测试图集";
    ProgramInstall => "作程装", "安装程序包";
    ProgramRun => "作程行", "启动一组已安装的程序";
    ProgramCancel => "作程停", "取消程序的后续执行";
    ProgramStep => "作程步", "执行调度器的一批任务";
    AddressRead => "查址读", "读取地址绑定的值";
    AddressList => "查址列", "列出地址下的直接子块";
    AddressDescribe => "查址述", "查看地址的元数据和对象标识";
    AddressFind => "查址找", "按显示名查找子地址";
    AddressExists => "查址存", "检查地址是否存在";
    AddressParent => "查址上", "取得父块地址";
    AtlasShape => "查图形", "查看图集的维度和类型化平面";
    AtlasCell => "查图点", "按坐标读取图集各平面的值";
    MathRead => "查数果", "读取数值图集的结果平面";
    BrightRead => "查亮点", "按坐标读取亮度结果";
    ProgramStatus => "查程态", "查看程序的执行状态";
    ProgramTrace => "查程迹", "查看调度器的执行记录";
    ProgramList => "查程列", "列出已安装的程序";
    HelpBranches => "查命支", "列出指令前缀的合法后继";
    HelpMeaning => "查命义", "查看完整指令的含义";
    SystemStatus => "查系态", "查看系统版本和状态";
    MathExecute => "算图行", "用指令图集计算驻留的数值图集";
    MathBatch => "算图批", "一次提交多个指令图集并传递结果平面";
    AtlasProgram => crate::atlas_program::COMMAND, "按地址运行逐格图集程序";
    BrightSum => "算亮和", "将两层亮度加成精确的十六位和";
    BrightPreview => "算亮显", "合并加法与八位亮度预览";
    VolumeSave => "通盘存", "提交当前卷的保存请求";
}

impl Command {
    pub fn from_bytes(route: &[u8]) -> Result<Self, Error> {
        validate_utf8(route)?;
        if route.len() != ROUTE_BYTES {
            return Err(Error::UnknownCommand);
        }
        match descend(route) {
            [command] => Ok(*command),
            _ => Err(Error::UnknownCommand),
        }
    }
}

/// Immediate child glyphs under a prefix of zero, one, or two characters.
pub fn branches(prefix: &[u8]) -> Result<Branches, Error> {
    validate_utf8(prefix)?;
    if !matches!(prefix.len(), 0 | GLYPH_BYTES | 6) {
        return Err(Error::UnknownCommand);
    }
    Ok(Branches {
        commands: descend(prefix),
        offset: prefix.len(),
    })
}

fn descend(prefix: &[u8]) -> &'static [Command] {
    let mut commands = COMMANDS;
    for (level, glyph) in prefix.chunks_exact(GLYPH_BYTES).enumerate() {
        let offset = level * GLYPH_BYTES;
        let Some(first) = commands.iter().position(|c| glyph_at(*c, offset) == glyph) else {
            return &[];
        };
        commands = &commands[first..];
        let width = commands
            .iter()
            .take_while(|c| glyph_at(**c, offset) == glyph)
            .count();
        commands = &commands[..width];
    }
    commands
}

fn glyph_at(command: Command, offset: usize) -> &'static [u8] {
    &command.as_bytes()[offset..offset + GLYPH_BYTES]
}

pub struct Branches {
    commands: &'static [Command],
    offset: usize,
}

impl Iterator for Branches {
    type Item = &'static [u8];

    fn next(&mut self) -> Option<Self::Item> {
        let glyph = glyph_at(*self.commands.first()?, self.offset);
        let width = self
            .commands
            .iter()
            .take_while(|c| glyph_at(**c, self.offset) == glyph)
            .count();
        self.commands = &self.commands[width..];
        Some(glyph)
    }
}

/// Read the three-glyph command head. Argument values are decoded on demand.
pub fn parse(input: &[u8]) -> Result<(Command, Args<'_>), Error> {
    let input = trim_start(input);
    let end = input
        .iter()
        .position(u8::is_ascii_whitespace)
        .unwrap_or(input.len());
    let (route, arguments) = input.split_at(end);
    Ok((Command::from_bytes(route)?, Args { rest: arguments }))
}

pub struct Args<'a> {
    rest: &'a [u8],
}

impl<'a> Args<'a> {
    pub fn next(&mut self) -> Result<Option<Token<'a>>, Error> {
        let input = trim_start(self.rest);
        let Some(first) = input.first() else {
            return Ok(None);
        };
        let (token, rest) = if *first == b'"' {
            quoted(&input[1..])?
        } else {
            bare(input)?
        };
        self.rest = rest;
        Ok(Some(token))
    }

    pub fn required(&mut self) -> Result<Token<'a>, Error> {
        self.next()?.ok_or(Error::MissingArgument)
    }

    pub fn finish(&mut self) -> Result<(), Error> {
        match self.next()? {
            None => Ok(()),
            Some(_) => Err(Error::TrailingArguments),
        }
    }
}

fn trim_start(input: &[u8]) -> &[u8] {
    let first = input
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .unwrap_or(input.len());
    &input[first..]
}

fn validate_utf8(input: &[u8]) -> Result<(), Error> {
    core::str::from_utf8(input)
        .map(drop)
        .map_err(|_| Error::InvalidUtf8)
}

fn bare(input: &[u8]) -> Result<(Token<'_>, &[u8]), Error> {
    let end = input
        .iter()
        .position(u8::is_ascii_whitespace)
        .unwrap_or(input.len());
    let (raw, rest) = input.split_at(end);
    validate_utf8(raw)?;
    for &byte in raw {
        match byte {
            b'"' => return Err(Error::UnexpectedQuote),
            b'|' => return Err(Error::TrailingArguments),
            0..=31 | 127 => return Err(Error::InvalidUtf8),
            _ => {}
        }
    }
    Ok((
        Token {
            raw,
            len: raw.len(),
        },
        rest,
    ))
}

fn quoted(input: &[u8]) -> Result<(Token<'_>, &[u8]), Error> {
    let mut len = 0;
    let mut bytes = input.iter().enumerate();
    while let Some((index, &byte)) = bytes.next() {
        match byte {
            b'"' => {
                let raw = &input[..index];
                let rest = &input[index + 1..];
                validate_utf8(raw)?;
                if rest.first().is_some_and(|byte| !byte.is_ascii_whitespace()) {
                    return Err(Error::UnexpectedQuote);
                }
                return Ok((Token { raw, len }, rest));
            }
            b'\\' => {
                let (_, &escaped) = bytes.next().ok_or(Error::UnterminatedQuote)?;
                unescape(escaped).ok_or(Error::InvalidEscape)?;
            }
            0..=31 | 127 => return Err(Error::InvalidUtf8),
            _ => {}
        }
        len += 1;
    }
    Err(Error::UnterminatedQuote)
}

fn unescape(byte: u8) -> Option<u8> {
    Some(match byte {
        b'"' | b'\\' | b'/' => byte,
        b'b' => 8,
        b'f' => 12,
        b'n' => b'\n',
        b'r' => b'\r',
        b't' => b'\t',
        _ => return None,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Token<'a> {
    raw: &'a [u8],
    len: usize,
}

impl<'a> Token<'a> {
    /// The token body without quotes. Escape sequences are still present here.
    pub fn raw(self) -> &'a [u8] {
        self.raw
    }

    pub fn copy_utf8(self, output: &mut [u8]) -> Result<usize, Error> {
        let output = output.get_mut(..self.len).ok_or(Error::OutputTooSmall)?;
        if self.raw.len() == self.len {
            output.copy_from_slice(self.raw);
        } else {
            let mut bytes = self.raw.iter().copied();
            for slot in output {
                let byte = bytes.next().ok_or(Error::InvalidEscape)?;
                *slot = if byte == b'\\' {
                    bytes
                        .next()
                        .and_then(unescape)
                        .ok_or(Error::InvalidEscape)?
                } else {
                    byte
                };
            }
        }
        Ok(self.len)
    }

    pub fn u32(self) -> Result<u32, Error> {
        parse_u32(self.raw)
    }

    pub fn hex(self, output: &mut [u8]) -> Result<usize, Error> {
        let digits = self
            .raw
            .strip_prefix(b"0x")
            .or_else(|| self.raw.strip_prefix(b"0X"))
            .unwrap_or(self.raw);
        if !digits.len().is_multiple_of(2) || !digits.iter().all(u8::is_ascii_hexdigit) {
            return Err(Error::InvalidHex);
        }
        let len = digits.len() / 2;
        let output = output.get_mut(..len).ok_or(Error::OutputTooSmall)?;
        for (pair, slot) in digits.chunks_exact(2).zip(output) {
            *slot = (nibble(pair[0]) << 4) | nibble(pair[1]);
        }
        Ok(len)
    }
}

fn parse_u32(bytes: &[u8]) -> Result<u32, Error> {
    if bytes.is_empty() {
        return Err(Error::InvalidNumber);
    }
    let mut number = 0u32;
    for &byte in bytes {
        if !byte.is_ascii_digit() {
            return Err(Error::InvalidNumber);
        }
        number = number
            .checked_mul(10)
            .and_then(|n| n.checked_add(u32::from(byte - b'0')))
            .ok_or(Error::InvalidNumber)?;
    }
    Ok(number)
}

fn nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        _ => (byte | 0x20) - b'a' + 10,
    }
}

/// Parse the nonzero extents in `AxBx...` order without changing output on error.
pub fn atlas_shape(token: Token<'_>, output: &mut [u32]) -> Result<usize, Error> {
    let mut shape = [0; MAX_RANK];
    let mut rank = 0;
    for part in token.raw.split(|&byte| byte == b'x') {
        let dimension = parse_u32(part)?;
        if dimension == 0 {
            return Err(Error::InvalidAtlasSpec);
        }
        *shape.get_mut(rank).ok_or(Error::OutputTooSmall)? = dimension;
        rank += 1;
    }
    output
        .get_mut(..rank)
        .ok_or(Error::OutputTooSmall)?
        .copy_from_slice(&shape[..rank]);
    Ok(rank)
}

#[derive(Debug, Eq, PartialEq)]
pub struct AtlasPlane<'a> {
    pub name: &'a [u8],
    pub kind: &'a [u8],
}

pub struct AtlasPlanes<'a> {
    remaining: Option<&'a [u8]>,
}

/// Borrow the `name:kind` entries of a comma-separated plane declaration.
pub fn atlas_planes(token: Token<'_>) -> Result<AtlasPlanes<'_>, Error> {
    if token.raw.is_empty() || token.raw.len() != token.len {
        return Err(Error::InvalidAtlasSpec);
    }
    if token.raw.iter().filter(|&&byte| byte == b',').count() >= MAX_PLANES {
        return Err(Error::OutputTooSmall);
    }
    Ok(AtlasPlanes {
        remaining: Some(token.raw),
    })
}

impl<'a> Iterator for AtlasPlanes<'a> {
    type Item = Result<AtlasPlane<'a>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let raw = self.remaining.take()?;
        let entry = if let Some(comma) = raw.iter().position(|&byte| byte == b',') {
            self.remaining = Some(&raw[comma + 1..]);
            &raw[..comma]
        } else {
            raw
        };
        Some(plane(entry))
    }
}

fn plane(entry: &[u8]) -> Result<AtlasPlane<'_>, Error> {
    let sep = entry
        .iter()
        .position(|&byte| byte == b':')
        .ok_or(Error::InvalidAtlasSpec)?;
    let name = &entry[..sep];
    let kind = &entry[sep + 1..];
    if name.is_empty() || kind.is_empty() || kind.contains(&b':') {
        return Err(Error::InvalidAtlasSpec);
    }
    Ok(AtlasPlane { name, kind })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_lists_only_real_children_and_parses_each_leaf() {
        for &command in COMMANDS {
            let route = command.as_bytes();
            assert_eq!(parse(route).map(|(c, _)| c), Ok(command));
            for offset in [0, GLYPH_BYTES, 2 * GLYPH_BYTES] {
                assert!(
                    branches(&route[..offset])
                        .unwrap()
                        .any(|glyph| { glyph == glyph_at(command, offset) })
                );
            }
        }
        let mut root = branches(b"").unwrap();
        assert_eq!(root.next(), Some("作".as_bytes()));
        assert_eq!(root.next(), Some("查".as_bytes()));
        assert_eq!(root.next(), Some("算".as_bytes()));
        assert_eq!(root.next(), Some("通".as_bytes()));
        assert_eq!(root.next(), None);
        assert_eq!(
            Command::from_bytes("查址存".as_bytes()),
            Ok(Command::AddressExists)
        );
        assert_eq!(
            Command::from_bytes("查址上".as_bytes()),
            Ok(Command::AddressParent)
        );
        assert_eq!(Command::from_bytes(b"status"), Err(Error::UnknownCommand));
    }

    #[test]
    fn parser_distinguishes_empty_unknown_and_malformed_requests() {
        assert!(matches!(parse(b""), Err(Error::UnknownCommand)));
        assert!(matches!(
            parse("查图无".as_bytes()),
            Err(Error::UnknownCommand)
        ));
        assert!(matches!(parse(&[0xff]), Err(Error::InvalidUtf8)));
        assert_eq!(branches("无".as_bytes()).unwrap().next(), None);
        assert!(matches!(
            branches("查图形".as_bytes()),
            Err(Error::UnknownCommand)
        ));

        let (_, mut no_route) = parse("查命义".as_bytes()).unwrap();
        assert_eq!(no_route.required(), Err(Error::MissingArgument));
        let (_, mut extra) = parse("查命支 查 图".as_bytes()).unwrap();
        extra.required().unwrap();
        assert_eq!(extra.finish(), Err(Error::TrailingArguments));
    }

    #[test]
    fn arguments_keep_unicode_and_decode_ascii_escapes() {
        let (command, mut args) =
            parse("\t作程行 \"читатель \\\"A\\\"\" 写者\r\n".as_bytes()).unwrap();
        assert_eq!(command, Command::ProgramRun);
        let reader = args.required().unwrap();
        let mut result = [0; 64];
        let len = reader.copy_utf8(&mut result).unwrap();
        assert_eq!(&result[..len], "читатель \"A\"".as_bytes());
        assert_eq!(args.required().unwrap().raw(), "写者".as_bytes());
        assert_eq!(args.finish(), Ok(()));

        let (_, mut invalid) = parse("作址标 @根 \"bad\\q\"".as_bytes()).unwrap();
        invalid.required().unwrap();
        assert_eq!(invalid.next(), Err(Error::InvalidEscape));
        assert_eq!(bare(&[0xff]), Err(Error::InvalidUtf8));
        assert_eq!(quoted(b"value\"suffix"), Err(Error::UnexpectedQuote));
    }

    #[test]
    fn unsigned_numbers_and_hex_enforce_bounds() {
        let (_, mut args) = parse("作程步 4294967295 4294967296 0x00aF odd".as_bytes()).unwrap();
        assert_eq!(args.required().unwrap().u32(), Ok(u32::MAX));
        assert_eq!(args.required().unwrap().u32(), Err(Error::InvalidNumber));
        let mut result = [0; 2];
        assert_eq!(args.required().unwrap().hex(&mut result), Ok(2));
        assert_eq!(result, [0, 175]);
        assert_eq!(
            args.required().unwrap().hex(&mut result),
            Err(Error::InvalidHex)
        );
        assert_eq!(args.finish(), Ok(()));
    }

    #[test]
    fn atlas_commands_parse_extents_and_typed_planes() {
        let (command, mut args) = parse("作图置 @根木 2x2 红:u8,亮:u16 0001".as_bytes()).unwrap();
        assert_eq!(command, Command::AtlasBind);
        assert_eq!(args.required().unwrap().raw(), "@根木".as_bytes());
        let mut dimensions = [0; MAX_RANK];
        assert_eq!(
            atlas_shape(args.required().unwrap(), &mut dimensions),
            Ok(2)
        );
        assert_eq!(dimensions[..2], [2, 2]);
        let mut planes = atlas_planes(args.required().unwrap()).unwrap();
        assert_eq!(
            planes.next(),
            Some(Ok(AtlasPlane {
                name: "红".as_bytes(),
                kind: b"u8"
            }))
        );
        assert_eq!(
            planes.next(),
            Some(Ok(AtlasPlane {
                name: "亮".as_bytes(),
                kind: b"u16"
            }))
        );
        assert_eq!(planes.next(), None);
        assert_eq!(args.required().unwrap().hex(&mut [0; 2]), Ok(2));
        assert_eq!(args.finish(), Ok(()));

        let (command, _) = parse("作图添 @根木 亮:u16 0000".as_bytes()).unwrap();
        assert_eq!(command, Command::AtlasAppend);
        let mut children = branches("查图".as_bytes()).unwrap();
        assert_eq!(children.next(), Some("形".as_bytes()));
        assert_eq!(children.next(), Some("点".as_bytes()));
        assert_eq!(children.next(), None);
    }

    #[test]
    fn atlas_parser_rejects_invalid_shapes_and_plane_lists() {
        let token = |value| bare(value).unwrap().0;
        let mut dimensions = [9; MAX_RANK];
        assert_eq!(
            atlas_shape(token(b"1x0"), &mut dimensions),
            Err(Error::InvalidAtlasSpec)
        );
        assert_eq!(
            atlas_shape(token(b"1xx2"), &mut dimensions),
            Err(Error::InvalidNumber)
        );
        assert_eq!(
            atlas_shape(token(b"-1x2"), &mut dimensions),
            Err(Error::InvalidNumber)
        );
        assert_eq!(
            atlas_shape(token(b"4294967296"), &mut dimensions),
            Err(Error::InvalidNumber)
        );
        assert_eq!(
            atlas_shape(token(b"1x1x1x1x1x1x1x1x1"), &mut dimensions),
            Err(Error::OutputTooSmall)
        );
        assert_eq!(dimensions, [9; MAX_RANK]);
        let mut planes = atlas_planes(token(b"a:u8,b:u8,")).unwrap();
        assert!(planes.next().unwrap().is_ok());
        assert!(planes.next().unwrap().is_ok());
        assert_eq!(planes.next(), Some(Err(Error::InvalidAtlasSpec)));
        let mut planes = atlas_planes(token(b"a:u8:u8")).unwrap();
        assert_eq!(planes.next(), Some(Err(Error::InvalidAtlasSpec)));
        assert!(matches!(
            atlas_planes(token(b"a:u8,b:u8,c:u8,d:u8,e:u8,f:u8,g:u8,h:u8,i:u8")),
            Err(Error::OutputTooSmall)
        ));
    }
}
