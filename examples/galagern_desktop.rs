use std::{
    env,
    fmt::Write as _,
    fs::File,
    io::{self, BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{Arc, Condvar, Mutex, mpsc},
    thread,
    time::Duration,
};

#[allow(dead_code)]
#[path = "../galagern/abi.rs"]
mod abi;
#[allow(dead_code)]
#[path = "../galagern/atlas_program.rs"]
mod atlas_program;
#[path = "galagern_desktop/gpu.rs"]
mod gpu;
#[path = "galagern_desktop/pipe.rs"]
mod pipe;

pub(crate) const SIDE: usize = abi::DESKTOP_WAVE_SIDE;
const OBJECT: &str = "@根木";
pub(crate) const UPDATE: &str = "作图置 @根木 24x24 高:u8,红:u8,绿:u8,蓝:u8 ";
const READ: &str = "查址读 @根木";
const DESCRIBE: &str = "查址述 @根木";
const SAVE: &str = "通盘存";
const DEFAULT_PIPE: &str = "galagern-live-desktop";

struct Request {
    command: String,
    reply: mpsc::SyncSender<String>,
}

struct Publication {
    generation: u64,
    frame: Arc<str>,
}

#[derive(Default)]
struct Updates {
    latest: Mutex<Option<Publication>>,
    changed: Condvar,
}

impl Updates {
    fn publish(&self, view: &str) -> i64 {
        let published_at = pipe::timestamp();
        let frame = format!("{published_at}\t{view}").into();
        let mut latest = self.latest.lock().unwrap();
        let generation = latest.as_ref().map_or(1, |item| item.generation + 1);
        *latest = Some(Publication { generation, frame });
        self.changed.notify_all();
        published_at
    }

    fn subscribe(&self, mut client: File) -> io::Result<()> {
        let mut seen = 0;
        loop {
            let (generation, frame) = {
                let mut latest = self.latest.lock().unwrap();
                while latest.as_ref().is_none_or(|item| item.generation == seen) {
                    let (guard, idle) = self
                        .changed
                        .wait_timeout(latest, Duration::from_secs(1))
                        .unwrap();
                    latest = if idle.timed_out() {
                        drop(guard);
                        if !pipe::connected(&client) {
                            return Ok(());
                        }
                        self.latest.lock().unwrap()
                    } else {
                        guard
                    };
                }
                let item = latest.as_ref().unwrap();
                (item.generation, Arc::clone(&item.frame))
            };
            // A slow viewer owns only its own pipe. It cannot block DAO or other viewers.
            client.write_all(frame.as_bytes())?;
            seen = generation;
        }
    }
}

struct Galagern {
    process: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Galagern {
    fn open(yae: &Path, volume: &Path) -> io::Result<Self> {
        let mut process = Command::new(yae)
            .args(["galagern", "通盘开"])
            .arg(volume)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = process.stdin.take().unwrap();
        let output = BufReader::new(process.stdout.take().unwrap());
        Ok(Self {
            process,
            input,
            output,
        })
    }

    fn call(&mut self, command: &str) -> io::Result<String> {
        writeln!(self.input, "{command}")?;
        self.input.flush()?;
        let mut answer = String::new();
        if self.output.read_line(&mut answer)? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Galagern closed",
            ));
        }
        Ok(answer)
    }
}

impl Drop for Galagern {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

fn success(answer: String) -> io::Result<String> {
    if answer.starts_with("{\"错误\":") {
        return Err(io::Error::other(answer.trim().to_owned()));
    }
    Ok(answer)
}

fn terrain(phase: u32) -> String {
    let mut command = UPDATE.to_owned();
    let palettes = [[43u8, 210, 194], [193, 88, 242], [242, 162, 66]];
    let palette = palettes[(phase % 3) as usize];
    for plane in 0..4 {
        for z in 0..SIDE {
            for x in 0..SIDE {
                let dx = x as f32 - (7 + (phase % 3) * 5) as f32;
                let dz = z as f32 - 13.0;
                let hill = (1.0 - (dx * dx + dz * dz).sqrt() / 11.0).max(0.0);
                let wave = ((x + z + (phase % 5) as usize * 2) as f32 * 0.54).sin();
                let value = if plane == 0 {
                    (25.0 + 170.0 * hill * hill + 15.0 * wave) as u8
                } else {
                    (f32::from(palette[plane - 1]) * (0.48 + 0.37 * hill + 0.14 * wave)) as u8
                };
                write!(command, "{value:02x}").unwrap();
            }
        }
    }
    command
}

fn publish(dao: &mut Galagern, command: &str, view_command: &str) -> io::Result<String> {
    success(dao.call(command)?)?;
    let view = success(dao.call(view_command)?)?;
    if !view.contains("\"名称\":\"幻景\"") || !view.contains("\"字节\":2304") {
        return Err(io::Error::other("unexpected atlas returned by Galagern"));
    }
    Ok(view)
}

pub(crate) fn serve(yae: &Path, volume: &Path) -> io::Result<()> {
    serve_on(yae, volume, &configured_pipe())
}

pub(crate) fn serve_on(yae: &Path, volume: &Path, pipe: &str) -> io::Result<()> {
    let name = pipe_name(pipe)?;
    let listener = pipe::listen(&name, true)?;
    let mut dao = Galagern::open(yae, volume)?;
    let mut gpu_view = env::var_os("GALAGERN_GPU_DLL").map(|_| gpu::View::default());
    let view_command = if gpu_view.is_some() { DESCRIBE } else { READ };
    let initial = dao.call(view_command)?;
    let mut view = if initial.trim() == "{\"错误\":2}" {
        let object = success(dao.call("作址生 @根 幻景")?)?;
        if !object.contains(&format!("\"地址\":\"{OBJECT}\"")) {
            return Err(io::Error::other("use a dedicated Galagern desktop volume"));
        }
        let initial_view = publish(&mut dao, &terrain(0), view_command)?;
        success(dao.call(SAVE)?)?;
        initial_view
    } else {
        let saved = success(initial)?;
        if !saved.contains("\"名称\":\"幻景\"") || !saved.contains("\"字节\":2304") {
            return Err(io::Error::other(
                "use the dedicated Galagern desktop volume",
            ));
        }
        saved
    };
    let updates = Arc::new(Updates::default());
    let mut published_at = updates.publish(&view);
    let (send, receive) = mpsc::sync_channel::<Request>(32);
    let subscribers = Arc::clone(&updates);
    let listener_thread = thread::Builder::new()
        .name("galagern-pipe".into())
        .spawn(move || {
            if let Err(error) = accept_clients(&name, listener, &send, &subscribers) {
                eprintln!("Galagern pipe: {error}");
            }
        })?;
    println!("{} {OBJECT}", pipe_name(pipe)?);
    for request in receive {
        let wave = valid_wave(&request.command) || valid_pointwise(&request.command);
        let result = match request.command.as_str() {
            DESCRIBE if gpu_view.is_some() => Ok(view.clone()),
            READ if gpu_view.is_some() => dao.call(READ).and_then(success),
            READ => Ok(view.clone()),
            SAVE => dao.call(SAVE).and_then(success),
            "GPUOPEN" if gpu_view.is_some() => gpu_view.as_mut().unwrap().open(&mut dao),
            command if command.starts_with("GPUCOPY ") && gpu_view.is_some() => gpu_view
                .as_ref()
                .unwrap()
                .copy(&mut dao, command, &view, published_at),
            command if wave || valid_update(command) => publish(&mut dao, command, view_command)
                .map(|new_view| {
                    published_at = updates.publish(&new_view);
                    view = new_view;
                    if wave {
                        "{\"发布\":true}\n".to_owned()
                    } else {
                        view.clone()
                    }
                }),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid atlas command",
            )),
        };
        let answer = result.unwrap_or_else(|error| {
            eprintln!("{error}");
            let detail = error.to_string().replace(char::is_control, " ");
            let detail = detail.replace('\\', "\\\\").replace('"', "\\\"");
            format!("{{\"error\":\"{detail}\"}}\n")
        });
        let _ = request.reply.send(answer);
    }
    let _ = listener_thread.join();
    Err(io::Error::other("Galagern pipe closed"))
}

#[allow(dead_code)]
pub(crate) fn wave_command(millis: u32) -> String {
    format!("{} {OBJECT} {millis}", abi::DESKTOP_WAVE_COMMAND)
}

#[allow(dead_code)]
pub(crate) fn pointwise_wave_command(program: &str, millis: u32) -> String {
    format!("{} {program} {OBJECT} {millis}", atlas_program::COMMAND)
}

fn valid_wave(command: &str) -> bool {
    let mut parts = command.split_ascii_whitespace();
    parts.next() == Some(abi::DESKTOP_WAVE_COMMAND)
        && parts.next() == Some(OBJECT)
        && parts.next().is_some_and(|millis| {
            millis.bytes().all(|byte| byte.is_ascii_digit()) && millis.parse::<u32>().is_ok()
        })
        && parts.next().is_none()
}

fn valid_pointwise(command: &str) -> bool {
    let mut parts = command.split_ascii_whitespace();
    parts.next() == Some(atlas_program::COMMAND)
        && parts
            .next()
            .is_some_and(|address| address.starts_with("@根") && address != OBJECT)
        && parts.next() == Some(OBJECT)
        && parts.next().is_some_and(|millis| {
            millis.bytes().all(|byte| byte.is_ascii_digit()) && millis.parse::<u32>().is_ok()
        })
        && parts.next().is_none()
}

fn valid_update(command: &str) -> bool {
    command.strip_prefix(UPDATE).is_some_and(|data| {
        data.len() == SIDE * SIDE * 4 * 2 && data.bytes().all(|byte| byte.is_ascii_hexdigit())
    })
}

fn accept_clients(
    name: &str,
    mut listener: File,
    send: &mpsc::SyncSender<Request>,
    updates: &Arc<Updates>,
) -> io::Result<()> {
    loop {
        pipe::accept(&listener)?;
        let client = listener;
        let send = send.clone();
        let updates = Arc::clone(updates);
        thread::Builder::new()
            .name("galagern-client".into())
            .spawn(move || {
                let _ = handle_client(client, &send, &updates);
            })?;
        loop {
            match pipe::listen(name, false) {
                Ok(next) => {
                    listener = next;
                    break;
                }
                Err(error) if error.raw_os_error() == Some(231) => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(error) => return Err(error),
            }
        }
    }
}

fn handle_client(
    mut client: File,
    send: &mpsc::SyncSender<Request>,
    updates: &Updates,
) -> io::Result<()> {
    let mut line = String::new();
    BufReader::new((&mut client).take(8193)).read_line(&mut line)?;
    if line.len() > 8192 || !line.ends_with('\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid pipe request",
        ));
    }
    let command = line.trim_end_matches(['\r', '\n']);
    if command == "SUBSCRIBE" {
        return updates.subscribe(client);
    }
    let (reply, receive) = mpsc::sync_channel(1);
    send.send(Request {
        command: command.to_owned(),
        reply,
    })
    .map_err(io::Error::other)?;
    let answer = receive.recv().map_err(io::Error::other)?;
    client.write_all(answer.as_bytes())?;
    // On Windows, wait for the client to consume the reply before closing its pipe.
    client.sync_all()
}

pub(crate) fn configured_pipe() -> String {
    env::var("GALAGERN_PIPE").unwrap_or_else(|_| DEFAULT_PIPE.into())
}

fn pipe_name(name: &str) -> io::Result<String> {
    if name.is_empty()
        || name.len() > 100
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid GALAGERN_PIPE",
        ));
    }
    Ok(format!(r"\\.\pipe\{name}"))
}

fn request(command: &str) -> io::Result<()> {
    print!("{}", exchange(command)?);
    Ok(())
}

pub(crate) fn exchange(command: &str) -> io::Result<String> {
    exchange_on(command, &configured_pipe())
}

pub(crate) fn exchange_on(command: &str, pipe: &str) -> io::Result<String> {
    if command.len() > 8191 || command.contains(['\r', '\n']) || command == "SUBSCRIBE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid atlas command",
        ));
    }
    let mut connection = pipe::open(&pipe_name(pipe)?)?;
    let mut line = String::with_capacity(command.len() + 1);
    line.push_str(command);
    line.push('\n');
    connection.write_all(line.as_bytes())?;
    let mut answer = String::new();
    BufReader::new(connection).read_line(&mut answer)?;
    if !answer.ends_with('\n') {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Galagern closed the pipe before returning a complete reply",
        ));
    }
    if answer.starts_with("{\"error\":") {
        return Err(io::Error::other(answer.trim_end().to_owned()));
    }
    Ok(answer)
}

pub(crate) fn recolor_on(color: &str, pipe: &str) -> io::Result<String> {
    if color.len() != 6 || !color.bytes().all(|digit| digit.is_ascii_hexdigit()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected RRGGBB",
        ));
    }
    let atlas = exchange_on(READ, pipe)?;
    let data = atlas
        .split_once("\"数据\":\"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .map(|(data, _)| data)
        .filter(|data| {
            data.len() == SIDE * SIDE * 8 && data.bytes().all(|digit| digit.is_ascii_hexdigit())
        })
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid atlas planes"))?;

    let cells = SIDE * SIDE;
    let mut command = String::from(UPDATE);
    command.push_str(&data[..cells * 2]);
    for channel in [0, 2, 4] {
        let tint = u16::from_str_radix(&color[channel..channel + 2], 16).unwrap();
        for index in 0..cells {
            let intensity = (1..=3)
                .map(|plane| {
                    let offset = (plane * cells + index) * 2;
                    u16::from_str_radix(&data[offset..offset + 2], 16).unwrap()
                })
                .max()
                .unwrap();
            let value = (tint * (128 + intensity / 2) + 127) / 255;
            write!(command, "{value:02x}").unwrap();
        }
    }
    exchange_on(&command, pipe)
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [verb, yae, volume] if verb == "开桥" => serve(Path::new(yae), Path::new(volume)),
        [verb, color] if verb == "染图" => {
            print!("{}", recolor_on(color, &configured_pipe())?);
            Ok(())
        }
        [verb, phase] if verb == "演景" => {
            let phase = phase
                .parse()
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
            request(&terrain(phase))
        }
        [command] => request(command),
        _ => Err(io::Error::other(
            "开桥 <yae.exe> <场景.gal> / 演景 <编号> / 染图 <RRGGBB> / '查址读 @根木' / 通盘存",
        )),
    }
}
