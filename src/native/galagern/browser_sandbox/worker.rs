use super::{protocol::*, windows};
use crate::{
    cuda::native::{Context, display::Surface},
    native::galagern::{
        html::{self, BrowserPage, css_font, font::Font},
        os,
    },
};
use std::{
    cell::OnceCell,
    io::{self, Read, Write},
    os::windows::io::{FromRawHandle, OwnedHandle},
    time::Duration,
};

const _: () = {
    assert!(html::BROWSER_FRAME_BYTES == FRAME_BYTES);
    assert!(html::BROWSER_GLYPH_BYTES == GLYPH_BYTES);
    assert!(html::BROWSER_CSS_BYTES == MAX_CSS_HTML);
};

pub fn font_packet(font: &Font) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + font.codepoints.len() * (4 + GLYPH_BYTES));
    body.extend_from_slice(&(font.codepoints.len() as u32).to_le_bytes());
    for cp in &font.codepoints {
        body.extend_from_slice(&cp.to_le_bytes());
    }
    body.extend_from_slice(&font.coverage);
    body
}

fn font_from_packet(body: &[u8]) -> io::Result<Font> {
    let count = word(&body[..4]) as usize;
    if !(1..=MAX_GLYPHS).contains(&count) || body.len() != 4 + count * (4 + GLYPH_BYTES) {
        return Err(invalid("invalid browser font length"));
    }
    let (keys, coverage) = body[4..].split_at(count * 4);
    let codepoints: Vec<u32> = keys.chunks_exact(4).map(word).collect();
    if codepoints[0] != 0 || !codepoints.is_sorted_by(|a, b| a < b) {
        return Err(invalid("invalid browser glyph indices"));
    }
    Ok(Font {
        codepoints,
        coverage: coverage.to_vec(),
    })
}

pub fn serve(mut input: impl Read, mut output: impl Write) -> Result<(), String> {
    windows::verify_current().map_err(|e| format!("Worker sandbox token: {e}"))?;
    let initial = read_request(&mut input, true)
        .map_err(|e| e.to_string())?
        .ok_or("Worker closed before initialization")?;
    if initial.op != Op::Init {
        return Err("Invalid initial browser request".into());
    }
    let font = font_from_packet(&initial.body).map_err(|e| e.to_string())?;
    let context = Context::open(0)?;
    let (session, _) = os::html_module(&context)?;
    write(&mut output, &initial.reply(Status::Ok, Vec::new())).map_err(|e| e.to_string())?;
    let css_fonts = OnceCell::new();
    let mut display: Option<Surface<'_>> = None;
    let mut page: Option<BrowserPage<'_, '_>> = None;
    let mut mode = None;
    while let Some(request) = read_request(&mut input, true).map_err(|e| e.to_string())? {
        if !DocumentMode::permits(mode, request.op) {
            write(&mut output, &request.reply(Status::Rejected, Vec::new()))
                .map_err(|e| e.to_string())?;
            continue;
        }
        let mut body = Vec::new();
        let status = match request.op {
            Op::Ping | Op::Quit => Status::Ok,
            Op::Clear => {
                page = None;
                Status::Ok
            }
            Op::LoadGpu | Op::LoadHtml5 => {
                // Invalidate prior contents before a new document is attempted.
                page = None;
                if let Ok((query, html)) = split_document(&request.body) {
                    page =
                        BrowserPage::load(&session, &font, html, query, request.op == Op::LoadGpu)?;
                    if page.is_some() {
                        Status::Ok
                    } else {
                        Status::Rejected
                    }
                } else {
                    Status::Invalid
                }
            }
            Op::InitCssFonts => {
                if css_fonts.get().is_none() {
                    let fonts = css_font::Resident::load(&session, &request.body)?;
                    css_fonts
                        .set(fonts)
                        .map_err(|_| "CSS font atlas was already loaded")?;
                    Status::Ok
                } else {
                    Status::Invalid
                }
            }
            Op::LoadCss | Op::LoadJs => {
                drop(page.take());
                match css_fonts.get() {
                    Some(fonts) => {
                        page = if request.op == Op::LoadJs {
                            let frame = display
                                .as_ref()
                                .map_or([WIDTH as u32, HEIGHT as u32], Surface::frame_size);
                            BrowserPage::load_script(&session, fonts, &request.body, frame)?
                        } else {
                            BrowserPage::load_css(&session, fonts, &request.body)?
                        };
                        if page.is_some() {
                            Status::Ok
                        } else {
                            Status::Rejected
                        }
                    }
                    None => Status::Invalid,
                }
            }
            Op::LoadArticle => match (css_fonts.get(), &display) {
                (Some(fonts), Some(surface)) => {
                    drop(page.take());
                    page = Some(BrowserPage::load_article(
                        &session,
                        fonts,
                        &request.body,
                        surface.frame_size(),
                    )?);
                    Status::Ok
                }
                _ => Status::Invalid,
            },
            Op::LoadDesktop => match (css_fonts.get(), &display) {
                (Some(fonts), Some(surface)) => match BrowserPage::load_desktop(
                    &session,
                    fonts,
                    &request.body,
                    surface.frame_size(),
                ) {
                    Ok((next, info)) => {
                        page = Some(next);
                        body = info;
                        Status::Ok
                    }
                    Err(error) => {
                        body.extend(error.into_bytes().into_iter().take(768));
                        Status::Rejected
                    }
                },
                _ => Status::Invalid,
            },
            Op::LinkAt => {
                let (x, y) = (word(&request.body[..4]), word(&request.body[4..]));
                if let Some(href) = page.as_ref().and_then(|page| page.link_at(x, y)) {
                    body.extend_from_slice(href.as_bytes());
                    Status::Ok
                } else {
                    Status::Rejected
                }
            }
            Op::FindAnchor => match (&page, std::str::from_utf8(&request.body)) {
                (Some(page), Ok(name)) => match page.anchor(name) {
                    Some(offset) => {
                        body.extend(offset.to_le_bytes());
                        Status::Ok
                    }
                    None => Status::Rejected,
                },
                _ => Status::Invalid,
            },
            Op::CssInfo => {
                if let Some(fields) = page.as_ref().and_then(BrowserPage::css_info) {
                    body = fields.into_iter().flat_map(u32::to_le_bytes).collect();
                    Status::Ok
                } else {
                    Status::Rejected
                }
            }
            Op::View => {
                if let Some(page) = &mut page {
                    page.scroll(&session, word(&request.body))?;
                    Status::Ok
                } else {
                    Status::Rejected
                }
            }
            Op::JsClick => match (page.as_mut(), std::str::from_utf8(&request.body)) {
                (_, Err(_)) => Status::Invalid,
                (Some(page), Ok(id)) => result_status(page.click(id)?),
                _ => Status::Rejected,
            },
            Op::JsPointer => {
                let (x, y) = (word(&request.body[..4]), word(&request.body[4..]));
                if x >= WIDTH as u32 || y >= HEIGHT as u32 {
                    Status::Invalid
                } else if let Some(page) = &mut page {
                    result_status(page.pointer(x, y)?)
                } else {
                    Status::Rejected
                }
            }
            Op::JsTick => {
                let timestamp = word(&request.body);
                if timestamp > html::BROWSER_JS_MAX_TIME {
                    Status::Invalid
                } else if let Some(page) = &mut page {
                    result_status(page.tick(timestamp)?)
                } else {
                    Status::Rejected
                }
            }
            Op::JsInfo => {
                if let Some(info) = page.as_ref().and_then(BrowserPage::js_info) {
                    body = info.into_iter().flat_map(u32::to_le_bytes).collect();
                    Status::Ok
                } else {
                    Status::Rejected
                }
            }
            Op::Frame => {
                if let (Some(page), None) = (&page, &display) {
                    let pixels = page.pixels()?;
                    // This is the one explicitly requested frame export.
                    body = pixels.into_iter().flat_map(u32::to_le_bytes).collect();
                    Status::Ok
                } else {
                    Status::Rejected
                }
            }
            Op::DisplayAdapter => {
                body = context.display_adapter()?.to_vec();
                Status::Ok
            }
            Op::AttachDisplay => {
                let raw = u64::from_le_bytes(request.body[..8].try_into().unwrap());
                let size = u64::from_le_bytes(request.body[8..16].try_into().unwrap());
                let frame = [word(&request.body[16..20]), word(&request.body[20..24])];
                let raw = usize::try_from(raw).map_err(|_| "Invalid display handle value")?;
                if display.is_some() || page.is_some() || raw == 0 || raw == usize::MAX {
                    Status::Invalid
                } else {
                    // This opcode is accepted only from the broker on the
                    // private pipe. The handle was duplicated into this job.
                    let handle = unsafe { OwnedHandle::from_raw_handle(raw as _) };
                    display = Some(Surface::import(&session, handle, size, frame)?);
                    Status::Ok
                }
            }
            Op::ScrollTo => {
                let target = word(&request.body[..4]);
                let now = word(&request.body[4..]);
                if now > html::BROWSER_JS_MAX_TIME {
                    Status::Invalid
                } else if let Some(page) = &mut page {
                    result_status(page.scroll_to(target, now)?)
                } else {
                    Status::Rejected
                }
            }
            Op::Present => {
                let now = word(&request.body);
                if now > html::BROWSER_JS_MAX_TIME {
                    Status::Invalid
                } else if let (Some(page), Some(display)) = (&mut page, &display) {
                    if let Some(active) = page.present(&session, display, now)? {
                        body.extend(u32::from(active).to_le_bytes());
                        Status::Ok
                    } else {
                        Status::Rejected
                    }
                } else {
                    Status::Rejected
                }
            }
            Op::Init | Op::Navigate => Status::Invalid,
        };
        if page.is_none() {
            mode = None;
        } else if status == Status::Ok
            && let Some(next) = request.op.document_mode()
        {
            mode = Some(next);
        }
        write(&mut output, &request.reply(status, body)).map_err(|e| e.to_string())?;
        if request.op == Op::Quit {
            return Ok(());
        }
    }
    Ok(())
}

fn result_status(accepted: bool) -> Status {
    if accepted {
        Status::Ok
    } else {
        Status::Rejected
    }
}

pub fn probe(args: &[std::ffi::OsString]) -> Result<(), String> {
    use std::{
        fs,
        net::{SocketAddr, TcpStream},
        path::PathBuf,
        process::{Command, Stdio},
    };
    windows::verify_current().map_err(|e| e.to_string())?;
    let [canary, ipv4, ipv6] = args else {
        return Err("Invalid sandbox probe arguments".into());
    };
    let address = |arg: &std::ffi::OsStr| -> Result<SocketAddr, String> {
        let address: SocketAddr = arg
            .to_str()
            .ok_or("Invalid probe address")?
            .parse()
            .map_err(|_| "Invalid probe address")?;
        if !address.ip().is_loopback() {
            return Err("Probe accepts loopback fixtures only".into());
        }
        Ok(address)
    };
    let canary = PathBuf::from(canary);
    let blocked = |result: io::Result<fs::File>| {
        result.is_err_and(|error| error.kind() == io::ErrorKind::PermissionDenied)
    };
    let read = blocked(fs::File::open(&canary));
    let write = blocked(fs::OpenOptions::new().write(true).open(&canary));
    let directory = std::env::current_dir().map_err(|e| e.to_string())?;
    let staged_write = blocked(
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join("browser-probe-write")),
    );
    let no_connection = |address: SocketAddr| {
        TcpStream::connect_timeout(&address, Duration::from_millis(800)).is_err()
    };
    let net4 = no_connection(address(ipv4)?);
    let net6 = no_connection(address(ipv6)?);
    let shell = Command::new(super::system_directory()?.join("cmd.exe"))
        .args(["/d", "/c", "exit", "0"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_err();
    let ambient_env = std::env::var_os("USERPROFILE").is_none()
        && std::env::var_os("APPDATA").is_none()
        && std::env::var_os("PATH").is_none();
    let flags = [read, write, staged_write, net4, net6, shell, ambient_env];
    let result: Vec<u8> = flags.into_iter().map(u8::from).collect();
    io::stdout()
        .lock()
        .write_all(&result)
        .map_err(|e| e.to_string())
}
