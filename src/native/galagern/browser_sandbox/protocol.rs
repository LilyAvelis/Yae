use crate::native::galagern::html::{
    BROWSER_JS_TARGET_BYTES, css_font::MAX_PACKET_BYTES, desktop::BUNDLE_LIMIT,
};
use std::io::{self, Read, Write};

const MAGIC: [u8; 4] = *b"GALA";
const VERSION: u8 = 1;
const HEADER_BYTES: usize = 16;
pub const MAX_HTML: usize = 64 * 1024 * 1024;
pub const MAX_CSS_HTML: usize = 4 * 1024 * 1024;
pub const MAX_QUERY: usize = 4096;
pub const WIDTH: usize = 1200;
pub const HEIGHT: usize = 820;
pub const FRAME_BYTES: usize = WIDTH * HEIGHT * 4;
const CSS_INFO_BYTES: usize = 16;
const JS_INFO_BYTES: usize = 32;
pub const GLYPH_BYTES: usize = 180;
pub const MAX_GLYPHS: usize = 2048;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Op {
    Ping = 1,
    LoadGpu = 2,
    LoadHtml5 = 3,
    View = 4,
    Frame = 5,
    Clear = 6,
    Quit = 7,
    Navigate = 8,
    LoadCss = 9,
    CssInfo = 10,
    LoadJs = 11,
    JsClick = 12,
    JsTick = 13,
    JsInfo = 14,
    JsPointer = 15,
    Init = 16,
    InitCssFonts = 17,
    DisplayAdapter = 18,
    AttachDisplay = 19,
    Present = 20,
    LoadArticle = 21,
    ScrollTo = 22,
    LoadDesktop = 23,
    LinkAt = 24,
    FindAnchor = 25,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DocumentMode {
    PassiveMarkup,
    LocalScript,
    Article,
    DesktopArticle,
}

impl DocumentMode {
    pub fn permits(mode: Option<Self>, operation: Op) -> bool {
        match operation {
            Op::JsClick | Op::JsPointer | Op::JsTick | Op::JsInfo => {
                mode == Some(Self::LocalScript)
            }
            Op::LinkAt | Op::FindAnchor => mode == Some(Self::DesktopArticle),
            Op::ScrollTo => matches!(mode, Some(Self::Article | Self::DesktopArticle)),
            _ => true,
        }
    }
}

impl Op {
    pub(super) fn document_mode(self) -> Option<DocumentMode> {
        match self {
            Self::LoadGpu | Self::LoadHtml5 | Self::LoadCss => Some(DocumentMode::PassiveMarkup),
            Self::LoadJs => Some(DocumentMode::LocalScript),
            Self::LoadArticle => Some(DocumentMode::Article),
            Self::LoadDesktop => Some(DocumentMode::DesktopArticle),
            _ => None,
        }
    }

    fn decode(value: u8) -> io::Result<Self> {
        Ok(match value {
            1 => Self::Ping,
            2 => Self::LoadGpu,
            3 => Self::LoadHtml5,
            4 => Self::View,
            5 => Self::Frame,
            6 => Self::Clear,
            7 => Self::Quit,
            8 => Self::Navigate,
            9 => Self::LoadCss,
            10 => Self::CssInfo,
            11 => Self::LoadJs,
            12 => Self::JsClick,
            13 => Self::JsTick,
            14 => Self::JsInfo,
            15 => Self::JsPointer,
            16 => Self::Init,
            17 => Self::InitCssFonts,
            18 => Self::DisplayAdapter,
            19 => Self::AttachDisplay,
            20 => Self::Present,
            21 => Self::LoadArticle,
            22 => Self::ScrollTo,
            23 => Self::LoadDesktop,
            24 => Self::LinkAt,
            25 => Self::FindAnchor,
            _ => return Err(invalid("unknown browser operation")),
        })
    }

    fn request_size(self, len: usize, internal: bool) -> bool {
        match self {
            Self::Ping | Self::Frame | Self::Clear | Self::Quit | Self::CssInfo | Self::JsInfo => {
                len == 0
            }
            Self::View | Self::JsTick => len == 4,
            Self::LoadGpu | Self::LoadHtml5 => (5..=4 + MAX_QUERY + MAX_HTML).contains(&len),
            Self::Navigate => !internal && (1..=256).contains(&len),
            Self::LoadCss | Self::LoadJs => (1..=MAX_CSS_HTML).contains(&len),
            Self::LoadArticle => internal && (1..=MAX_CSS_HTML).contains(&len),
            Self::LoadDesktop => internal && (24..=BUNDLE_LIMIT).contains(&len),
            Self::LinkAt => internal && len == 8,
            Self::FindAnchor => internal && (1..=256).contains(&len),
            Self::JsClick => (1..=BROWSER_JS_TARGET_BYTES).contains(&len),
            Self::JsPointer => len == 8,
            Self::Init => internal && (4..=4 + MAX_GLYPHS * (4 + GLYPH_BYTES)).contains(&len),
            Self::InitCssFonts => internal && (1..=MAX_PACKET_BYTES).contains(&len),
            Self::DisplayAdapter => internal && len == 0,
            Self::Present => internal && len == 4,
            Self::ScrollTo => internal && len == 8,
            Self::AttachDisplay => internal && len == 24,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Status {
    Ok = 0,
    Invalid = 1,
    Rejected = 2,
    Unavailable = 3,
    Denied = 4,
}

impl Status {
    fn decode(value: u8) -> io::Result<Self> {
        Ok(match value {
            0 => Self::Ok,
            1 => Self::Invalid,
            2 => Self::Rejected,
            3 => Self::Unavailable,
            4 => Self::Denied,
            _ => return Err(invalid("unknown browser status")),
        })
    }
}

pub struct Packet {
    pub op: Op,
    pub id: u32,
    pub status: Status,
    pub body: Vec<u8>,
}

impl Packet {
    pub fn request(op: Op, id: u32, body: Vec<u8>) -> Self {
        Self {
            op,
            id,
            status: Status::Ok,
            body,
        }
    }

    pub fn reply(&self, status: Status, body: Vec<u8>) -> Self {
        Self {
            op: self.op,
            id: self.id,
            status,
            body,
        }
    }
}

struct Header {
    op: Op,
    id: u32,
    status: Status,
    len: usize,
}

fn header(reader: &mut impl Read) -> io::Result<Option<Header>> {
    let mut bytes = [0; HEADER_BYTES];
    loop {
        match reader.read(&mut bytes[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    reader.read_exact(&mut bytes[1..])?;
    if bytes[..4] != MAGIC || bytes[4] != VERSION || bytes[7] != 0 {
        return Err(invalid("invalid browser protocol header"));
    }
    let op = Op::decode(bytes[5])?;
    let status = Status::decode(bytes[6])?;
    let id = word(&bytes[8..12]);
    if id == 0 {
        return Err(invalid("zero browser request identifier"));
    }
    Ok(Some(Header {
        op,
        id,
        status,
        len: word(&bytes[12..]) as usize,
    }))
}

fn receive(reader: &mut impl Read, header: Header) -> io::Result<Packet> {
    let mut body = Vec::new();
    body.try_reserve_exact(header.len)
        .map_err(|_| invalid("browser message allocation failed"))?;
    body.resize(header.len, 0);
    reader.read_exact(&mut body)?;
    Ok(Packet {
        op: header.op,
        id: header.id,
        status: header.status,
        body,
    })
}

pub fn read_request(reader: &mut impl Read, internal: bool) -> io::Result<Option<Packet>> {
    let Some(header) = header(reader)? else {
        return Ok(None);
    };
    if header.status != Status::Ok || !header.op.request_size(header.len, internal) {
        return Err(invalid("invalid browser request size or status"));
    }
    receive(reader, header).map(Some)
}

pub fn read_reply(reader: &mut impl Read, op: Op, id: u32) -> io::Result<Packet> {
    let header = header(reader)?.ok_or_else(|| invalid("worker closed its reply stream"))?;
    let len = header.len;
    let valid_length = match (op, header.status) {
        (Op::Frame, Status::Ok) => len == FRAME_BYTES,
        (Op::CssInfo, Status::Ok) => len == CSS_INFO_BYTES,
        (Op::JsInfo, Status::Ok) => len == JS_INFO_BYTES,
        (Op::DisplayAdapter, Status::Ok) => len == 12,
        (Op::Present | Op::FindAnchor, Status::Ok) => len == 4,
        (Op::LoadDesktop, Status::Ok) => (21..=660).contains(&len),
        (Op::LoadDesktop, Status::Rejected) => len <= 768,
        (Op::LinkAt, Status::Ok) => (1..=2048).contains(&len),
        _ => len == 0,
    };
    if header.op != op || header.id != id || !valid_length {
        return Err(invalid("invalid browser reply opcode, ID or length"));
    }
    receive(reader, header)
}

pub fn write(reader: &mut impl Write, packet: &Packet) -> io::Result<()> {
    let mut header = [0; HEADER_BYTES];
    header[..4].copy_from_slice(&MAGIC);
    header[4] = VERSION;
    header[5] = packet.op as u8;
    header[6] = packet.status as u8;
    header[8..12].copy_from_slice(&packet.id.to_le_bytes());
    header[12..].copy_from_slice(&(packet.body.len() as u32).to_le_bytes());
    reader.write_all(&header)?;
    reader.write_all(&packet.body)?;
    reader.flush()
}

pub fn split_document(data: &[u8]) -> io::Result<(&[u8], &[u8])> {
    let query_len = word(
        data.get(..4)
            .ok_or_else(|| invalid("missing browser query length"))?,
    ) as usize;
    if !(1..=MAX_QUERY).contains(&query_len) || data.len() <= 4 + query_len {
        return Err(invalid("invalid browser document query length"));
    }
    let (query, html) = data[4..].split_at(query_len);
    if html.len() > MAX_HTML || std::str::from_utf8(query).is_err() {
        return Err(invalid("invalid browser document or search query"));
    }
    Ok((query, html))
}

pub fn document_body(query: &[u8], html: Vec<u8>) -> Vec<u8> {
    let mut data = Vec::with_capacity(4 + query.len() + html.len());
    data.extend_from_slice(&(query.len() as u32).to_le_bytes());
    data.extend_from_slice(query);
    data.extend_from_slice(&html);
    data
}

pub fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("checked four-byte field"))
}

pub fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(packet: Packet) -> Vec<u8> {
        let mut bytes = vec![];
        write(&mut bytes, &packet).unwrap();
        bytes
    }

    #[test]
    fn browser_protocol_rejects_bad_headers_before_allocating() {
        let valid = encoded(Packet::request(
            Op::LoadGpu,
            9,
            document_body(b"x", b"y".to_vec()),
        ));
        assert!(
            read_request(&mut valid.as_slice(), false)
                .unwrap()
                .is_some()
        );
        let mut large = valid.clone();
        large[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            read_request(&mut &large[..16], false).err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(read_request(&mut &valid[..15], false).is_err());
        let init = encoded(Packet::request(Op::Init, 1, vec![0; 4]));
        assert!(read_request(&mut init.as_slice(), false).is_err());
    }

    #[test]
    fn browser_protocol_pins_worker_reply_shape_and_identity() {
        let response = encoded(Packet::request(Op::Ping, 123, Vec::new()));
        assert!(read_reply(&mut response.as_slice(), Op::Ping, 123).is_ok());
        assert!(read_reply(&mut response.as_slice(), Op::Ping, 124).is_err());
        assert!(read_reply(&mut response.as_slice(), Op::Frame, 123).is_err());
        let short_frame = encoded(Packet::request(Op::Frame, 1, vec![0; 7]));
        assert!(read_reply(&mut short_frame.as_slice(), Op::Frame, 1).is_err());
        assert!(split_document(&[0; 3]).is_err());
    }

    #[test]
    fn browser_protocol_bounds_css_input_and_info() {
        let css = encoded(Packet::request(Op::LoadCss, 1, b"<p>CSS</p>".to_vec()));
        for internal in [false, true] {
            assert!(read_request(&mut css.as_slice(), internal).is_ok());
        }
        let mut oversized = css;
        oversized[12..16].copy_from_slice(&(MAX_CSS_HTML as u32 + 1).to_le_bytes());
        assert!(read_request(&mut &oversized[..16], false).is_err());
        let info = encoded(Packet::request(Op::CssInfo, 1, vec![0; 16]));
        assert!(read_reply(&mut info.as_slice(), Op::CssInfo, 1).is_ok());
        let short = encoded(Packet::request(Op::CssInfo, 1, vec![0; 15]));
        assert!(read_reply(&mut short.as_slice(), Op::CssInfo, 1).is_err());
        let fonts = encoded(Packet::request(Op::InitCssFonts, 1, vec![0]));
        assert!(read_request(&mut fonts.as_slice(), false).is_err());
        assert!(read_request(&mut fonts.as_slice(), true).is_ok());
    }

    #[test]
    fn browser_protocol_bounds_script_packets() {
        for (op, bytes) in [
            (Op::LoadJs, 1),
            (Op::JsClick, BROWSER_JS_TARGET_BYTES),
            (Op::JsTick, 4),
            (Op::JsInfo, 0),
            (Op::JsPointer, 8),
        ] {
            let valid = encoded(Packet::request(op, 1, vec![0; bytes]));
            assert!(read_request(&mut valid.as_slice(), false).is_ok());
        }
        let bad = encoded(Packet::request(
            Op::JsClick,
            1,
            vec![0; BROWSER_JS_TARGET_BYTES + 1],
        ));
        assert!(read_request(&mut &bad[..HEADER_BYTES], false).is_err());
        let bad = encoded(Packet::request(Op::JsInfo, 1, vec![0; JS_INFO_BYTES - 1]));
        assert!(read_reply(&mut bad.as_slice(), Op::JsInfo, 1).is_err());
    }

    #[test]
    fn browser_protocol_keeps_display_operations_internal() {
        for (op, size) in [
            (Op::DisplayAdapter, 0),
            (Op::AttachDisplay, 24),
            (Op::Present, 4),
            (Op::LoadArticle, 1),
            (Op::ScrollTo, 8),
            (Op::LoadDesktop, 24),
            (Op::LinkAt, 8),
            (Op::FindAnchor, 1),
        ] {
            let packet = encoded(Packet::request(op, 1, vec![0; size]));
            assert!(read_request(&mut packet.as_slice(), false).is_err());
            assert!(read_request(&mut packet.as_slice(), true).is_ok());
        }
    }

    #[test]
    fn browser_modes_keep_network_documents_passive() {
        for load in [
            Op::LoadGpu,
            Op::LoadHtml5,
            Op::LoadCss,
            Op::LoadArticle,
            Op::LoadDesktop,
        ] {
            let mode = load.document_mode();
            for operation in [Op::JsClick, Op::JsPointer, Op::JsTick, Op::JsInfo] {
                assert!(!DocumentMode::permits(mode, operation));
            }
        }
        assert!(DocumentMode::permits(
            Op::LoadJs.document_mode(),
            Op::JsPointer
        ));
        assert!(!DocumentMode::permits(
            Op::LoadJs.document_mode(),
            Op::LinkAt
        ));
        assert!(DocumentMode::permits(
            Op::LoadDesktop.document_mode(),
            Op::LinkAt
        ));
        assert!(!DocumentMode::permits(None, Op::FindAnchor));
    }
}
