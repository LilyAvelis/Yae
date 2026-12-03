use crate::cuda::native::{Buffer, Context, Kernel, Session, graph::Graph, staging::Staging};
#[cfg(galagern_rust_ptx)]
use std::ffi::CStr;
use std::{
    ffi::c_void,
    fs::{File, OpenOptions},
    io::{ErrorKind, Read, Write},
    path::{Path, PathBuf},
};

#[allow(dead_code)]
#[path = "../../../galagern/abi.rs"]
pub(super) mod abi;
use abi::*;
#[allow(dead_code)]
#[path = "../../../galagern/atlas_program.rs"]
mod atlas_program;

#[path = "display.rs"]
mod display;
#[path = "math.rs"]
mod math;

fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

pub(super) fn module(context: &Context) -> Result<Session<'_>, String> {
    #[cfg(galagern_rust_ptx)]
    {
        const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/galagern_device.ptx"));
        let ptx = CStr::from_bytes_with_nul(BYTES).map_err(|error| error.to_string())?;
        context.session_ptx(ptx)
    }

    #[cfg(not(galagern_rust_ptx))]
    {
        let _ = context;
        Err("没有 Rust/PTX 内核。需要带 rust-src 的 Rust nightly，重新构建 Yae。".into())
    }
}

pub(super) fn html_module(context: &Context) -> Result<(Session<'_>, &'static str), String> {
    #[cfg(galagern_rust_cubin)]
    {
        const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/galagern_device.cubin"));
        if let Ok(session) = context.session_cubin(CUBIN) {
            return Ok((session, "cubin"));
        }
    }
    Ok((module(context)?, "ptx"))
}

pub(super) struct Answer {
    pub text: String,
    pub failed: bool,
}

impl Answer {
    pub fn failure(status: u32) -> Self {
        Self {
            text: format!("{{\"错误\":{status}}}"),
            failed: true,
        }
    }
}

struct Header {
    status: u32,
    kind: u32,
    length: usize,
    extra: usize,
}

fn header(gpu: &Session<'_>, reply: &Buffer<'_, u8>) -> Result<Header, String> {
    let mut bytes = [0; HEADER_BYTES];
    gpu.download_prefix_into(reply, &mut bytes)?;
    Ok(parse_header(&bytes))
}

fn parse_header(bytes: &[u8]) -> Header {
    let mut words = bytes
        .chunks_exact(WORD_BYTES)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()));
    Header {
        status: words.next().unwrap(),
        kind: words.next().unwrap(),
        length: words.next().unwrap() as usize,
        extra: words.next().unwrap() as usize,
    }
}

pub(super) struct Device<'session, 'context> {
    math: Option<math::Runtime<'session, 'context>>,
    wave: [Option<Graph<'session, 'context>>; 2],
    display: Option<display::Export<'session, 'context>>,
    gpu: &'session Session<'context>,
    request: Kernel<'session>,
    input: Buffer<'context, u8>,
    reply: Buffer<'context, u8>,
    state: Buffer<'context, u8>,
    image: Buffer<'context, u8>,
    image_length: usize,
    staging: Staging<'session, 'context>,
}

impl<'session, 'context: 'session> Device<'session, 'context> {
    pub fn boot(
        gpu: &'session Session<'context>,
        volume: Option<&VolumeFile>,
    ) -> Result<Self, String> {
        let reply = gpu.allocate::<u8>(size_of::<Reply>())?;
        let layout = gpu.kernel(c"galagern_layout")?;
        let mut result = reply.address();
        // Each entry point has one thread. The allocations are kept until the
        // session has synchronized and each host read uses the negotiated size.
        unsafe { gpu.launch(&layout, [1, 1, 1], [1, 1, 1], &mut [arg(&mut result)])? };
        gpu.sync()?;
        let layout = header(gpu, &reply)?;
        if layout.status != OK
            || layout.kind != REPLY_READY
            || !(1..=MAX_STATE_BYTES).contains(&layout.length)
            || !(VOLUME_HEADER_BYTES..=MAX_VOLUME_BYTES).contains(&layout.extra)
        {
            return Err("内核内存布局无效".into());
        }
        let state = gpu.allocate::<u8>(layout.length)?;
        let image = gpu.allocate::<u8>(layout.extra)?;
        let input = gpu.allocate::<u8>(REQUEST_BYTES)?;
        let boot = gpu.kernel(c"galagern_boot")?;
        let source = match volume {
            Some(file) => file.read(layout.extra)?,
            None => None,
        };
        let mut length = 0u32;
        if let Some(bytes) = source {
            gpu.write(&image, &bytes)?;
            length = bytes.len() as u32;
        }

        let [mut low, mut high] = random_seed()?;
        let (mut device, mut disk) = (state.address(), image.address());
        let mut args = [
            arg(&mut device),
            arg(&mut disk),
            arg(&mut length),
            arg(&mut low),
            arg(&mut high),
            arg(&mut result),
        ];
        unsafe { gpu.launch(&boot, [1, 1, 1], [1, 1, 1], &mut args)? };
        gpu.sync()?;
        let response = header(gpu, &reply)?;
        if response.status != OK || response.kind != REPLY_READY {
            return Err(format!("卷无法加载，错误 {}", response.status));
        }
        Ok(Self {
            math: None,
            wave: [None, None],
            display: None,
            gpu,
            request: gpu.kernel(c"galagern_request")?,
            input,
            reply,
            state,
            image,
            image_length: layout.extra,
            staging: Staging::new(gpu, REQUEST_BYTES)?,
        })
    }

    pub fn execute(
        &mut self,
        command: &str,
        volume: Option<&VolumeFile>,
    ) -> Result<Answer, String> {
        if let Some(answer) = self.display_command(command) {
            return Ok(answer);
        }
        if command.len() > REQUEST_BYTES {
            return Ok(Answer::failure(TOO_LARGE));
        }
        let mut length = command.len() as u32;
        let (mut state, mut input, mut image, mut reply) = (
            self.state.address(),
            self.input.address(),
            self.image.address(),
            self.reply.address(),
        );
        let is_math = math::is_math(command);
        let head = command.split_ascii_whitespace().next();
        let pointwise = head == Some(atlas_program::COMMAND);
        let is_wave = pointwise || head == Some(DESKTOP_WAVE_COMMAND);
        if is_math {
            if command.len() > REQUEST_BYTES - WORD_BYTES {
                return Ok(Answer::failure(TOO_LARGE));
            }
            let runtime = match self.math.as_mut() {
                Some(runtime) => runtime,
                None => {
                    let Some(runtime) = math::Runtime::new(self.gpu)? else {
                        return Ok(Answer::failure(VRAM_EXHAUSTED));
                    };
                    self.math.insert(runtime)
                }
            };
            let mut packet = Vec::with_capacity(WORD_BYTES + command.len());
            packet.extend_from_slice(&length.to_le_bytes());
            packet.extend_from_slice(command.as_bytes());
            self.staging.write_prefix(&self.input, &packet)?;
            runtime.launch(command, state, input, reply)?;
        } else if is_wave {
            if command.len() > REQUEST_BYTES - WORD_BYTES {
                return Ok(Answer::failure(TOO_LARGE));
            }
            let mut packet = Vec::with_capacity(WORD_BYTES + command.len());
            packet.extend_from_slice(&length.to_le_bytes());
            packet.extend_from_slice(command.as_bytes());
            self.staging.write_prefix(&self.input, &packet)?;
            self.launch_wave(state, input, image, reply, pointwise)?;
        } else {
            self.staging.write_prefix(&self.input, command.as_bytes())?;
            let mut args = [
                arg(&mut state),
                arg(&mut input),
                arg(&mut length),
                arg(&mut image),
                arg(&mut reply),
            ];
            unsafe {
                self.gpu
                    .launch(&self.request, [1, 1, 1], [1, 1, 1], &mut args)?
            };
        }
        let mut short = [0; 128];
        let inline = is_wave || is_math && math::short_reply(command);
        let response = if inline {
            self.gpu.wait_stream()?;
            self.gpu.download_prefix_into(&self.reply, &mut short)?;
            parse_header(&short)
        } else {
            self.gpu.sync()?;
            header(self.gpu, &self.reply)?
        };
        if response.status != OK {
            return Ok(Answer::failure(response.status));
        }
        if is_math && response.extra != 0 {
            self.math.as_mut().unwrap().count = response.extra as u32;
        }
        let text = match response.kind {
            REPLY_JSON if inline && response.length <= short.len() - HEADER_BYTES => {
                std::str::from_utf8(&short[HEADER_BYTES..HEADER_BYTES + response.length])
                    .map_err(|error| error.to_string())?
                    .to_owned()
            }
            REPLY_JSON if response.length <= RESPONSE_BYTES => {
                let mut bytes = vec![0; response.length];
                self.gpu
                    .download_range_into(&self.reply, HEADER_BYTES, &mut bytes)?;
                String::from_utf8(bytes).map_err(|error| error.to_string())?
            }
            REPLY_SAVE if response.length == self.image_length => {
                let Some(volume) = volume else {
                    return Ok(Answer::failure(NO_VOLUME));
                };
                let bytes = self.gpu.download(&self.image)?;
                if let Err(error) = volume.write(&bytes) {
                    eprintln!("{error}");
                    return Ok(Answer::failure(VOLUME_IO));
                }
                format!("{{\"保存\":true,\"字节\":{}}}", bytes.len())
            }
            _ => return Err("内核响应无效".into()),
        };
        Ok(Answer {
            text,
            failed: false,
        })
    }

    fn display_command(&mut self, command: &str) -> Option<Answer> {
        let mut args = command.split_ascii_whitespace();
        let verb = args.next()?;
        if !matches!(verb, "GPUINIT" | "GPUPACK") {
            return None;
        }
        let Some(library) = std::env::var_os("GALAGERN_GPU_DLL") else {
            return Some(Answer::failure(UNKNOWN_COMMAND));
        };
        let result = (|| {
            if verb == "GPUINIT" && args.next().is_none() {
                let [a, b] = random_seed()?;
                let prefix = format!("Galagern_{a:016x}{b:016x}");
                let export = display::Export::open(self.gpu, Path::new(&library), &prefix)?;
                self.display = Some(export);
                return Ok(format!(
                    "{{\"prefix\":\"{prefix}\",\"slots\":{DESKTOP_GPU_SLOTS}}}"
                ));
            }
            let slot = args.next().and_then(|value| value.parse::<u32>().ok());
            if verb == "GPUPACK"
                && args.next().is_none()
                && let Some(slot) = slot.filter(|&slot| slot < DESKTOP_GPU_SLOTS)
                && let Some(display) = &self.display
            {
                let status = display.publish(self.state.address(), slot)?;
                if status != OK {
                    return Err(format!("Atlas export returned status {status}"));
                }
                return Ok("{\"ready\":true}".to_owned());
            }
            Err("Invalid display command".into())
        })();
        Some(match result {
            Ok(text) => Answer {
                text,
                failed: false,
            },
            Err(error) => {
                eprintln!("Galagern shared texture: {error}");
                Answer::failure(INVALID)
            }
        })
    }

    fn launch_wave(
        &mut self,
        mut state: u64,
        mut input: u64,
        mut image: u64,
        mut reply: u64,
        pointwise: bool,
    ) -> Result<(), String> {
        let cache = &mut self.wave[usize::from(pointwise)];
        if let Some(graph) = cache.as_ref() {
            return graph.launch();
        }
        const THREADS: u32 = 128;
        const CELLS: u32 = (DESKTOP_WAVE_SIDE * DESKTOP_WAVE_SIDE) as u32;
        let prepare = self.gpu.kernel(c"galagern_wave_prepare")?;
        let name = if pointwise {
            c"galagern_pointwise_compute"
        } else {
            c"galagern_wave_compute"
        };
        let compute = self.gpu.kernel(name)?;
        let graph = unsafe {
            self.gpu.capture(|| {
                self.gpu.launch(
                    &prepare,
                    [1, 1, 1],
                    [1, 1, 1],
                    &mut [
                        arg(&mut state),
                        arg(&mut input),
                        arg(&mut image),
                        arg(&mut reply),
                    ],
                )?;
                self.gpu.launch(
                    &compute,
                    [CELLS.div_ceil(THREADS), 1, 1],
                    [THREADS, 1, 1],
                    &mut [arg(&mut state)],
                )
            })?
        };
        cache.insert(graph).launch()
    }

    pub fn math_results(&self) -> Result<Vec<u32>, String> {
        self.math
            .as_ref()
            .ok_or("No resident math workspace")?
            .results()
    }

    pub fn compare_math(&self, packed: &[[u32; 2]], samples: usize) -> Result<[f64; 3], String> {
        self.math
            .as_ref()
            .ok_or("No resident math workspace")?
            .compare(packed, samples)
    }

    pub fn brightness_results(&self, pixel_bytes: usize) -> Result<Vec<u32>, String> {
        self.math
            .as_ref()
            .ok_or("No resident brightness atlas")?
            .brightness_results(pixel_bytes)
    }

    pub fn brightness_kernel_us(&self) -> Result<f64, String> {
        self.math
            .as_ref()
            .ok_or("No resident brightness atlas")?
            .brightness_kernel_us()
    }
}

pub(super) struct VolumeFile {
    path: PathBuf,
    _lock: File,
}

impl VolumeFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let name = path.file_name().ok_or("卷需要有效的文件名")?;
        let parent = path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()
            .map_err(|error| format!("卷目录无法打开：{error}"))?;
        let path = parent.join(name);
        let mut name = name.to_os_string();
        name.push(".lock");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(parent.join(name))
            .map_err(|error| format!("卷锁无法打开：{error}"))?;
        lock.try_lock()
            .map_err(|error| format!("卷正在使用或无法加锁：{error}"))?;
        Ok(Self { path, _lock: lock })
    }

    fn read(&self, length: usize) -> Result<Option<Vec<u8>>, String> {
        let mut file = match File::open(&self.path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(format!("卷无法读取：{error}")),
        };
        let mut header = [0; VOLUME_HEADER_BYTES];
        file.read_exact(&mut header)
            .map_err(|error| format!("Invalid volume header: {error}"))?;
        if header[..8] != VOLUME_MAGIC {
            return Err("Invalid GALVRAM magic".into());
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        if version != VOLUME_VERSION {
            return Err(format!("Unsupported GALVRAM version {version}"));
        }
        let mut bytes = Vec::with_capacity(length);
        bytes.extend_from_slice(&header);
        file.take((length - header.len()) as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| format!("卷无法读取：{error}"))?;
        if bytes.len() != length {
            return Err("卷长度无效".into());
        }
        Ok(Some(bytes))
    }

    fn write(&self, bytes: &[u8]) -> Result<(), String> {
        let directory = self.path.parent().ok_or("卷目录无法打开")?;
        let mut checkpoint = tempfile::NamedTempFile::new_in(directory)
            .map_err(|error| format!("无法创建卷保存文件：{error}"))?;
        checkpoint
            .write_all(bytes)
            .and_then(|()| checkpoint.as_file().sync_all())
            .map_err(|error| format!("卷保存失败：{error}"))?;
        checkpoint
            .persist(&self.path)
            .map_err(|error| format!("卷提交失败：{error}"))?;
        Ok(())
    }
}

#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptGenRandom(algorithm: *mut c_void, output: *mut u8, length: u32, flags: u32) -> i32;
}

fn random_seed() -> Result<[u64; 2], String> {
    let mut seed = [0u64; 2];
    let status = unsafe { BCryptGenRandom(std::ptr::null_mut(), seed.as_mut_ptr().cast(), 16, 2) };
    if status != 0 {
        return Err(format!("卷随机标识生成失败：{status}"));
    }
    Ok(seed)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_volume_version_and_preserves_checkpoint_on_failed_replace() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("v2.gal");
        let fixture = include_bytes!("../../../tests/fixtures/galvram-v2.gal");
        let volume = VolumeFile::open(&path).unwrap();
        volume.write(fixture).unwrap();
        assert_eq!(
            volume.read(fixture.len()).unwrap().unwrap(),
            fixture.as_slice()
        );
        use std::os::windows::fs::OpenOptionsExt;
        // Allow other readers and writers, forbid delete/replace while held.
        let guard = OpenOptions::new()
            .read(true)
            .share_mode(3)
            .open(&path)
            .unwrap();
        assert!(volume.write(b"replacement").is_err());
        drop(guard);
        assert_eq!(std::fs::read(&path).unwrap(), fixture.as_slice());
        let mut future = fixture[..VOLUME_HEADER_BYTES].to_vec();
        future[8..12].copy_from_slice(&99u32.to_le_bytes());
        std::fs::write(&path, future).unwrap();
        assert!(
            volume
                .read(fixture.len())
                .unwrap_err()
                .contains("version 99")
        );
    }

    #[test]
    #[ignore = "requires Galagern Rust PTX and NVIDIA CUDA"]
    fn records_two_resident_math_sessions() -> Result<(), String> {
        type MemInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> i32;
        let context = Context::open(0)?;
        let a = module(&context)?;
        let b = module(&context)?;
        let mem_info = unsafe {
            *a.driver()
                .get::<MemInfo>(b"cuMemGetInfo_v2\0")
                .map_err(|e| e.to_string())?
        };
        let free = || {
            a.with_current(|| {
                let (mut free, mut total) = (0, 0);
                let status = unsafe { mem_info(&mut free, &mut total) };
                if status != 0 {
                    return Err(format!("cuMemGetInfo_v2 {status}"));
                }
                Ok(free as i64)
            })
        };
        let mut small = Device::boot(&a, None)?;
        let mut large = Device::boot(&b, None)?;
        let before = free()?;
        let small_reply = small.execute("作数列 1 7 1 0", None)?;
        assert!(!small_reply.failed, "{}", small_reply.text);
        let after_small = free()?;
        let large_reply = large.execute("作数列 4194304 7 1 0", None)?;
        assert!(!large_reply.failed, "{}", large_reply.text);
        let after_large = free()?;
        println!(
            "cuMemGetInfo free bytes before={before} small={after_small} both={after_large}; per-session deltas small={} large={}",
            before - after_small,
            after_small - after_large
        );
        Ok(())
    }
}
