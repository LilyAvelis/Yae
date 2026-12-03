//! Trusted local broker. The renderer gets only the operations from protocol.rs.

mod navigation;
mod protocol;
mod transport;
mod wiki;
mod window;
mod windows;
mod worker;

use navigation::{Deadline, POLL_INTERVAL, WindowLifetime};
use protocol::*;
use std::{
    ffi::OsString,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

const WORKER_TIMEOUT: Duration = Duration::from_secs(30);
const ORIGIN: &str = "https://example.com/";
const WIKIPEDIA: &str = concat!(
    "https://ru.wikipedia.org/w/rest.php/v1/page/",
    "%D0%9E%D1%81%D1%8C%D0%BC%D0%B8%D0%BD%D0%BE%D0%B3%D0%B8/html"
);
const QUERY: &[u8] = b"galagern-needle";

type ReplyChannel = mpsc::SyncSender<io::Result<Packet>>;

struct Broker {
    worker: windows::Worker,
    watchdog: windows::Watchdog,
    send: mpsc::SyncSender<(Packet, ReplyChannel)>,
    stderr: mpsc::Receiver<Vec<u8>>,
    css_fonts_ready: bool,
    network_generation: u64,
}

impl Broker {
    fn open() -> Result<Self, String> {
        Self::open_with(&Deadline::new(WORKER_TIMEOUT, WindowLifetime::default()))
    }

    fn open_with(deadline: &Deadline) -> Result<Self, String> {
        deadline.check().map_err(message)?;
        let current = std::env::current_exe().map_err(message)?;
        let (worker, mut input, mut output, error) =
            windows::launch(&current, &["galagern", "--browser-worker"]).map_err(message)?;
        let watchdog = worker.watchdog().map_err(message)?;
        let stderr = drain_error(error);
        let (send, receive) = mpsc::sync_channel::<(Packet, ReplyChannel)>(1);
        thread::Builder::new()
            .name("browser-ipc".into())
            .spawn(move || {
                while let Ok((packet, response)) = receive.recv() {
                    let result = write(&mut input, &packet)
                        .and_then(|()| read_reply(&mut output, packet.op, packet.id));
                    let failed = result.is_err();
                    let _ = response.send(result);
                    if failed {
                        break;
                    }
                }
            })
            .map_err(message)?;
        let mut broker = Self {
            worker,
            watchdog,
            send,
            stderr,
            css_fonts_ready: false,
            network_generation: 0,
        };
        let font = super::html::font::Font::browser_set()?;
        let init = Packet::request(Op::Init, 1, worker::font_packet(&font));
        if broker.exchange_with(init, deadline)?.status != Status::Ok {
            return Err("The isolated renderer rejected initialization".into());
        }
        Ok(broker)
    }

    fn exchange_with(&mut self, packet: Packet, deadline: &Deadline) -> Result<Packet, String> {
        deadline.check().map_err(message)?;
        let (send, receive) = mpsc::sync_channel(1);
        self.send
            .try_send((packet, send))
            .map_err(|_| "The renderer connection closed")?;
        match wait_reply(&receive, deadline) {
            Ok(reply) => Ok(reply),
            Err(error) => {
                let exit = self.worker.wait(Duration::ZERO).ok();
                let diagnostic = self.stderr.try_recv().unwrap_or_default();
                let _ = self.watchdog.terminate();
                let diagnostic = String::from_utf8_lossy(&diagnostic);
                let diagnostic: String = diagnostic
                    .chars()
                    .filter(|ch| !ch.is_control() || *ch == '\n')
                    .collect();
                match exit {
                    Some(code) => Err(format!(
                        "Isolated renderer IPC error ({error}, exit {code:#010x}) {diagnostic}"
                    )),
                    None => Err(format!(
                        "Isolated renderer IPC error ({error}) {diagnostic}"
                    )),
                }
            }
        }
    }

    fn dispatch(&mut self, packet: Packet) -> Result<Packet, String> {
        let deadline = if packet.op == Op::Navigate {
            Deadline::navigate(WindowLifetime::default())
        } else {
            Deadline::new(WORKER_TIMEOUT, WindowLifetime::default())
        };
        self.dispatch_with(packet, &deadline)
    }

    fn dispatch_with(&mut self, packet: Packet, deadline: &Deadline) -> Result<Packet, String> {
        match packet.op {
            Op::Navigate => {
                if packet.body != ORIGIN.as_bytes() {
                    return Ok(packet.reply(Status::Denied, Vec::new()));
                }
                self.network_generation = self
                    .network_generation
                    .checked_add(1)
                    .ok_or("Browser navigation generation exhausted")?;
                let request = transport::Request {
                    id: packet.id,
                    generation: self.network_generation,
                    target: transport::Target::Example,
                };
                let html = match transport::fetch(&request, deadline) {
                    Ok(html) => html,
                    Err(error) => {
                        eprintln!("Galagern transport: {error}");
                        let status = if error == transport::Failure::Denied {
                            Status::Denied
                        } else {
                            Status::Unavailable
                        };
                        return Ok(packet.reply(status, Vec::new()));
                    }
                };
                let request = Packet::request(Op::LoadHtml5, packet.id, document_body(QUERY, html));
                let response = self.exchange_with(request, deadline)?;
                Ok(packet.reply(response.status, Vec::new()))
            }
            Op::LoadCss | Op::LoadJs => {
                self.prepare_css_fonts(packet.id, deadline)?;
                self.exchange_with(packet, deadline)
            }
            Op::Init
            | Op::InitCssFonts
            | Op::DisplayAdapter
            | Op::AttachDisplay
            | Op::Present
            | Op::LoadArticle
            | Op::ScrollTo
            | Op::LoadDesktop
            | Op::LinkAt
            | Op::FindAnchor => Ok(packet.reply(Status::Invalid, Vec::new())),
            Op::LoadGpu | Op::LoadHtml5 if split_document(&packet.body).is_err() => {
                Ok(packet.reply(Status::Invalid, Vec::new()))
            }
            _ => self.exchange_with(packet, deadline),
        }
    }

    fn prepare_css_fonts(&mut self, id: u32, deadline: &Deadline) -> Result<(), String> {
        deadline.check().map_err(message)?;
        if !self.css_fonts_ready {
            use super::html::css_font::Atlas;
            let fonts = Atlas::windows()?.encode();
            require_ok(
                self.exchange_with(Packet::request(Op::InitCssFonts, id, fonts), deadline)?,
            )?;
            self.css_fonts_ready = true;
        }
        Ok(())
    }
}

fn wait_reply(
    receive: &mpsc::Receiver<io::Result<Packet>>,
    deadline: &Deadline,
) -> Result<Packet, String> {
    loop {
        let remaining = deadline.remaining().map_err(message)?;
        match receive.recv_timeout(remaining.min(POLL_INTERVAL)) {
            Ok(result) => {
                deadline.check().map_err(message)?;
                return result.map_err(message);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("The renderer connection closed".into());
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

fn drain_error(mut pipe: File) -> mpsc::Receiver<Vec<u8>> {
    let (send, receive) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let mut saved = Vec::new();
        let mut buffer = [0; 1024];
        while let Ok(len) = pipe.read(&mut buffer) {
            if len == 0 {
                break;
            }
            let keep = (4096usize - saved.len()).min(len);
            saved.extend_from_slice(&buffer[..keep]);
        }
        let _ = send.send(saved);
    });
    receive
}

fn serve_api(mut input: impl Read, mut output: impl Write) -> Result<(), String> {
    let mut broker = Broker::open()?;
    while let Some(packet) = read_request(&mut input, false).map_err(message)? {
        let quit = packet.op == Op::Quit;
        let response = broker.dispatch(packet)?;
        write(&mut output, &response).map_err(message)?;
        if quit {
            finish(&broker)?;
            break;
        }
    }
    Ok(())
}

pub fn run(mode: &str, args: impl Iterator<Item = OsString>) -> Result<(), String> {
    let args: Vec<OsString> = args.collect();
    match (mode, args.as_slice()) {
        ("--browser-worker", []) => worker::serve(io::stdin().lock(), io::stdout().lock()),
        ("--browser-probe", args) => worker::probe(args),
        ("--browser-api", []) => serve_api(io::stdin().lock(), io::stdout().lock()),
        ("--browser-window", args) => window::run(args),
        ("--browser-sandbox", [command]) if command == "check" => check(),
        ("--browser-sandbox", [command, rest @ ..]) if command == "navigate" => render(
            Op::Navigate,
            ORIGIN.as_bytes().to_vec(),
            frame_option(rest)?,
        ),
        ("--browser-sandbox", [command, path, rest @ ..])
            if command == "render" || command == "css" || command == "js" =>
        {
            let frame = frame_option(rest)?;
            let op = if command == "js" {
                Op::LoadJs
            } else if command == "css" {
                Op::LoadCss
            } else {
                Op::LoadGpu
            };
            let limit = if op == Op::LoadGpu {
                MAX_HTML
            } else {
                MAX_CSS_HTML
            };
            let mut html = Vec::new();
            File::open(path)
                .map_err(message)?
                .take((limit + 1) as u64)
                .read_to_end(&mut html)
                .map_err(message)?;
            if html.is_empty() || html.len() > limit {
                return Err(format!(
                    "Expected between 1 byte and {} MiB of local HTML",
                    limit >> 20
                ));
            }
            let body = if op == Op::LoadGpu {
                document_body(QUERY, html)
            } else {
                html
            };
            render(op, body, frame)
        }
        _ => Err("Expected --browser-api or --browser-sandbox check|render|css|js|navigate".into()),
    }
}

fn frame_option(args: &[OsString]) -> Result<Option<&Path>, String> {
    match args {
        [] => Ok(None),
        [flag, path] if flag == "--frame" => {
            let path = Path::new(path);
            if path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("bmp"))
            {
                Ok(Some(path))
            } else {
                Err("Choose a destination ending in .bmp".into())
            }
        }
        _ => Err("Expected an optional --frame output.bmp".into()),
    }
}

fn render(op: Op, body: Vec<u8>, destination: Option<&Path>) -> Result<(), String> {
    let start = Instant::now();
    let mut broker = Broker::open()?;
    let setup_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    require_ok(broker.dispatch(Packet::request(op, 2, body))?)?;
    let ready_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "browser_frame_ready width={WIDTH} height={HEIGHT} setup_ms={setup_ms:.3} request_ms={ready_ms:.3}"
    );
    if matches!(op, Op::LoadCss | Op::LoadJs) {
        let info = require_ok(broker.dispatch(Packet::request(Op::CssInfo, 3, Vec::new()))?)?;
        let [width, height, commands, vram_bytes] =
            std::array::from_fn(|i| word(&info.body[i * 4..][..4]));
        println!(
            "css_scene width={width} document_height={height} commands={commands} vram_bytes={vram_bytes}"
        );
    }
    if let Some(path) = destination {
        let frame = require_ok(broker.dispatch(Packet::request(Op::Frame, 4, Vec::new()))?)?;
        write_bmp(path, frame.body).map_err(message)?;
        println!("frame {}", path.display());
    }
    require_ok(broker.dispatch(Packet::request(Op::Quit, 5, Vec::new()))?)?;
    finish(&broker)
}

fn finish(broker: &Broker) -> Result<(), String> {
    if broker
        .worker
        .wait(Duration::from_secs(3))
        .map_err(message)?
        == 0
    {
        Ok(())
    } else {
        Err("The isolated renderer did not shut down cleanly".into())
    }
}

fn require_ok(packet: Packet) -> Result<Packet, String> {
    if packet.status == Status::Ok {
        Ok(packet)
    } else {
        Err(format!(
            "Browser operation {:?} failed: {:?}",
            packet.op, packet.status
        ))
    }
}

fn write_bmp(path: &Path, mut pixels: Vec<u8>) -> io::Result<()> {
    const HEADER: u32 = 54;
    let mut out = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    out.write_all(b"BM")?;
    for word in [
        HEADER + FRAME_BYTES as u32,
        0,
        HEADER,
        40,
        WIDTH as u32,
        (-(HEIGHT as i32)) as u32,
        1 | (32 << 16),
        0,
        FRAME_BYTES as u32,
        0,
        0,
        0,
        0,
    ] {
        out.write_all(&word.to_le_bytes())?;
    }
    for pixel in pixels.chunks_exact_mut(4) {
        pixel.swap(0, 2);
        pixel[3] = 0;
    }
    out.write_all(&pixels)?;
    out.flush()
}

fn system_directory() -> Result<PathBuf, String> {
    use std::os::windows::ffi::OsStringExt;
    let mut buffer = [0u16; 260];
    let len = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), buffer.len() as u32) } as usize;
    if len == 0 || len >= buffer.len() {
        return Err("Could not identify the Windows system directory".into());
    }
    Ok(PathBuf::from(OsString::from_wide(&buffer[..len])))
}

fn check() -> Result<(), String> {
    let temporary = tempfile::tempdir().map_err(message)?;
    let canary = temporary.path().join("host-file.txt");
    fs::write(&canary, b"Galagern sandbox canary\n").map_err(message)?;
    OpenOptions::new()
        .read(true)
        .write(true)
        .open(&canary)
        .map_err(message)?;
    let ipv4 = TcpListener::bind("127.0.0.1:0").map_err(message)?;
    let ipv6 = TcpListener::bind("[::1]:0").map_err(message)?;
    let addr4 = ipv4.local_addr().map_err(message)?;
    let addr6 = ipv6.local_addr().map_err(message)?;
    TcpStream::connect_timeout(&addr4, Duration::from_secs(1)).map_err(message)?;
    TcpStream::connect_timeout(&addr6, Duration::from_secs(1)).map_err(message)?;
    let current = std::env::current_exe().map_err(message)?;
    let (probe, stdin, response, error) = windows::launch(
        &current,
        &[
            "galagern",
            "--browser-probe",
            canary.to_str().ok_or("Invalid canary path")?,
            &addr4.to_string(),
            &addr6.to_string(),
        ],
    )
    .map_err(message)?;
    drop(stdin);
    let stderr = drain_error(error);
    let exit = match probe.wait(Duration::from_secs(8)) {
        Ok(code) => code,
        Err(error) => {
            let _ = probe.terminate();
            return Err(message(error));
        }
    };
    let mut flags = Vec::new();
    response.take(8).read_to_end(&mut flags).map_err(message)?;
    if exit != 0 || flags != [1u8; 7] {
        let diagnostics = stderr
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default();
        return Err(format!(
            "Containment checks failed (exit {exit:#010x}, flags {flags:?}): {}",
            String::from_utf8_lossy(&diagnostics)
        ));
    }
    println!(
        "sandbox pid={} package={} lpac={} integrity={:#x} capabilities={} job_process_limit={} job_kill_on_close={} memory_limit_bytes={}",
        probe.diagnostics.pid,
        probe.diagnostics.package_sid,
        probe.diagnostics.lpac,
        probe.diagnostics.integrity_rid,
        probe.diagnostics.capability_count,
        probe.diagnostics.job_active_limit,
        probe.diagnostics.kill_on_job_close,
        probe.diagnostics.process_memory_limit,
    );
    println!(
        "denied host_read host_write staged_write loopback_ipv4 loopback_ipv6 shell ambient_user_environment"
    );
    let mut broker = Broker::open()?;
    require_ok(broker.dispatch(Packet::request(Op::Ping, 2, Vec::new()))?)?;
    let html =
        b"<body><main><h1>Galagern sandbox</h1><p>GPU containment check</p></main></body>".to_vec();
    require_ok(broker.dispatch(Packet::request(Op::LoadGpu, 3, document_body(b"GPU", html)))?)?;
    require_ok(broker.dispatch(Packet::request(Op::View, 4, 1u32.to_le_bytes().to_vec()))?)?;
    let frame = require_ok(broker.dispatch(Packet::request(Op::Frame, 5, Vec::new()))?)?;
    if frame.body.chunks_exact(4).all(|p| p == &frame.body[..4]) {
        return Err("The isolated renderer returned a blank frame".into());
    }
    let denied = broker.dispatch(Packet::request(
        Op::Navigate,
        6,
        b"https://iana.org/".to_vec(),
    ))?;
    if denied.status != Status::Denied {
        return Err("The broker accepted a prohibited origin".into());
    }
    require_ok(broker.dispatch(Packet::request(Op::Clear, 7, Vec::new()))?)?;
    let cleared = broker.dispatch(Packet::request(Op::Frame, 8, Vec::new()))?;
    if cleared.status != Status::Rejected {
        return Err("The renderer retained a cleared page".into());
    }
    require_ok(broker.dispatch(Packet::request(Op::Quit, 9, Vec::new()))?)?;
    finish(&broker)?;
    println!(
        "verified cuda_parse cuda_scroll explicit_frame denied_origin clear orderly_shutdown pixels={}",
        WIDTH * HEIGHT
    );
    Ok(())
}

fn message(error: impl std::fmt::Display) -> String {
    error.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use navigation::Generation;

    #[test]
    fn retired_renderer_reply_cannot_finish_a_browser_action() {
        let lifetime = WindowLifetime::default();
        let fence = Generation::default();
        let generation = fence.begin(0).unwrap();
        let expired = Deadline::new(Duration::ZERO, lifetime.clone());
        let old = Deadline::navigate(lifetime.clone()).bind(fence.clone(), generation);
        let (send, receive) = mpsc::sync_channel(1);
        fence.revoke();
        send.send(Ok(Packet::request(Op::Present, 5, vec![0; 4])))
            .unwrap();
        assert!(wait_reply(&receive, &old).is_err());
        assert!(wait_reply(&receive, &expired).is_err());

        let (send, receive) = mpsc::sync_channel(1);
        let current = fence.begin(fence.current()).unwrap();
        let new = Deadline::navigate(lifetime.clone()).bind(fence, current);
        send.send(Ok(Packet::request(Op::Present, 6, vec![0; 4])))
            .unwrap();
        assert_eq!(wait_reply(&receive, &new).unwrap().id, 6);
        lifetime.close();
        assert!(wait_reply(&receive, &new).is_err());
    }
}
