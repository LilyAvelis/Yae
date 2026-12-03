//! Launch the HTML worker under a capability-free Windows AppContainer.
//! The broker retains the job handle. Only the three explicitly listed pipe
//! endpoints cross the process boundary.
use std::{
    ffi::{OsStr, c_void},
    fs::{self, File, OpenOptions},
    io,
    mem::{size_of, size_of_val},
    os::windows::{
        ffi::OsStrExt,
        io::{AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle},
    },
    path::{Path, PathBuf},
    ptr::{null, null_mut},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use windows_sys::Win32::{
    Foundation::*,
    Security::{Authorization::*, Isolation::*, *},
    Storage::FileSystem::CreateDirectoryW,
    System::{
        Diagnostics::Debug::{
            GetErrorMode, SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX,
            SetErrorMode,
        },
        ErrorReporting::{WER_FAULT_REPORTING_NO_UI, WerSetFlags},
        JobObjects::*,
        Pipes::CreatePipe,
        SystemInformation::GetWindowsDirectoryW,
        Threading::*,
    },
};

const PROFILE: &str = "Garden.Yae.BrowserWorker.v1";
// This driver initializes CUDA in a capability-free standard AppContainer.
// The stronger LPAC variant faulted during the same driver probe on this host.
const LPAC: bool = false;
const MEMORY: usize = 768 * 1024 * 1024;
const JOB_FLAGS: u32 = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
    | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
static NEXT: AtomicU64 = AtomicU64::new(0);
const QUIET: u32 = SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX;
static CREATE_LOCK: Mutex<()> = Mutex::new(());

fn check(v: i32) -> io::Result<()> {
    if v == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
fn deny(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, why)
}
fn context(op: &str, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("{op}: {e}"))
}
fn wide(s: &OsStr) -> io::Result<Vec<u16>> {
    let mut u: Vec<_> = s.encode_wide().collect();
    if u.contains(&0) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "embedded NUL"));
    }
    u.push(0);
    Ok(u)
}
fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}
fn own(h: HANDLE) -> io::Result<OwnedHandle> {
    if h.is_null() || h == INVALID_HANDLE_VALUE {
        Err(io::Error::last_os_error())
    } else {
        Ok(unsafe { OwnedHandle::from_raw_handle(h) })
    }
}
struct Local(*mut c_void);
impl Drop for Local {
    fn drop(&mut self) {
        unsafe { LocalFree(self.0) };
    }
}
struct Sid(PSID);
impl Drop for Sid {
    fn drop(&mut self) {
        unsafe { FreeSid(self.0) };
    }
}
fn package(create: bool) -> io::Result<Sid> {
    let name = w(PROFILE);
    let mut p = null_mut();
    if create {
        let hr = unsafe {
            CreateAppContainerProfile(
                name.as_ptr(),
                name.as_ptr(),
                name.as_ptr(),
                null(),
                0,
                &mut p,
            )
        };
        if hr >= 0 {
            return Ok(Sid(p));
        }
        if hr as u32 != 0x800700b7 {
            return Err(context(
                "create AppContainer profile",
                io::Error::from_raw_os_error(hr),
            ));
        }
    }
    let hr = unsafe { DeriveAppContainerSidFromAppContainerName(name.as_ptr(), &mut p) };
    if hr < 0 {
        return Err(context(
            "derive AppContainer SID",
            io::Error::from_raw_os_error(hr),
        ));
    }
    Ok(Sid(p))
}
fn sid_string(s: PSID) -> io::Result<String> {
    let mut value = null_mut();
    check(unsafe { ConvertSidToStringSidW(s, &mut value) })?;
    let _free = Local(value.cast());
    let mut len = 0;
    unsafe {
        while *value.add(len) != 0 {
            len += 1
        }
        Ok(String::from_utf16_lossy(std::slice::from_raw_parts(
            value, len,
        )))
    }
}
fn descriptor(s: &str) -> io::Result<Local> {
    let mut sd = null_mut();
    check(unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            w(s).as_ptr(),
            SDDL_REVISION_1,
            &mut sd,
            null_mut(),
        )
    })?;
    Ok(Local(sd))
}
fn token(process: HANDLE, rights: u32) -> io::Result<OwnedHandle> {
    let mut h = null_mut();
    check(unsafe { OpenProcessToken(process, rights, &mut h) })?;
    own(h)
}
// usize storage provides alignment for native structures containing pointers.
// Pointers in variable-size token results stay valid while the vector is held.
fn token_info(h: HANDLE, class: TOKEN_INFORMATION_CLASS) -> io::Result<Vec<usize>> {
    let mut len = 0;
    unsafe { GetTokenInformation(h, class, null_mut(), 0, &mut len) };
    if len == 0 || len > 1024 * 1024 {
        return Err(io::Error::last_os_error());
    }
    let mut v = vec![0usize; (len as usize).div_ceil(size_of::<usize>())];
    check(unsafe { GetTokenInformation(h, class, v.as_mut_ptr().cast(), len, &mut len) })?;
    Ok(v)
}
fn user_sid() -> io::Result<String> {
    let t = token(unsafe { GetCurrentProcess() }, TOKEN_QUERY)?;
    let v = token_info(t.as_raw_handle(), TokenUser)?;
    sid_string(unsafe { (*v.as_ptr().cast::<TOKEN_USER>()).User.Sid })
}
struct Stage {
    dir: PathBuf,
    exe: PathBuf,
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.exe);
        let _ = fs::remove_dir(&self.dir);
    }
}
impl Stage {
    fn create(source: &Path, package: &str) -> io::Result<Self> {
        let user = user_sid()?;
        // Never grant RX to all app packages or to any workspace directory.
        let sd = descriptor(&format!(
            "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{user})(A;OICI;0x1200a9;;;{package})"
        ))?;
        let sa = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0,
            bInheritHandle: 0,
        };
        let base = std::env::var_os("LOCALAPPDATA")
            .ok_or_else(|| io::Error::other("LOCALAPPDATA missing"))?;
        let base = PathBuf::from(base).canonicalize()?;
        for _ in 0..128 {
            let name = format!(
                "YaeBrowserStage-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            let dir = base.join(name);
            let path = wide(dir.as_os_str())?;
            if unsafe { CreateDirectoryW(path.as_ptr(), &sa) } == 0 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::AlreadyExists {
                    continue;
                }
                return Err(e);
            }
            let stage = Self {
                exe: dir.join("yae-browser-worker.exe"),
                dir,
            };
            // A fresh file inherits the private directory's DACL. Copying an
            // existing file's security descriptor could reintroduce broad ACEs.
            let mut input = File::open(source)?;
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&stage.exe)?;
            io::copy(&mut input, &mut output)?;
            drop(output);
            return Ok(stage);
        }
        Err(io::Error::other("could not reserve private worker stage"))
    }
}
fn pipe(child_reads: bool) -> io::Result<(OwnedHandle, File)> {
    let sa = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: null_mut(),
        bInheritHandle: 1,
    };
    let (mut r, mut w) = (null_mut(), null_mut());
    check(unsafe { CreatePipe(&mut r, &mut w, &sa, 256 * 1024) })?;
    let (r, w) = (own(r)?, own(w)?);
    let (child, parent) = if child_reads { (r, w) } else { (w, r) };
    check(unsafe { SetHandleInformation(parent.as_raw_handle(), HANDLE_FLAG_INHERIT, 0) })?;
    Ok((child, File::from(parent)))
}
struct Attrs {
    _mem: Vec<usize>,
    p: LPPROC_THREAD_ATTRIBUTE_LIST,
}
impl Attrs {
    fn new(n: u32) -> io::Result<Self> {
        let mut size = 0;
        unsafe { InitializeProcThreadAttributeList(null_mut(), n, 0, &mut size) };
        if size == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut mem = vec![0usize; size.div_ceil(size_of::<usize>())];
        let p = mem.as_mut_ptr().cast();
        check(unsafe { InitializeProcThreadAttributeList(p, n, 0, &mut size) })?;
        Ok(Self { _mem: mem, p })
    }
    fn set<T: ?Sized>(&mut self, key: u32, value: &T) -> io::Result<()> {
        check(unsafe {
            UpdateProcThreadAttribute(
                self.p,
                0,
                key as usize,
                (value as *const T).cast(),
                size_of_val(value),
                null_mut(),
                null(),
            )
        })
    }
}
impl Drop for Attrs {
    fn drop(&mut self) {
        unsafe { DeleteProcThreadAttributeList(self.p) }
    }
}
fn job() -> io::Result<OwnedHandle> {
    let j = own(unsafe { CreateJobObjectW(null(), null()) })?;
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_FLAGS;
    limits.BasicLimitInformation.ActiveProcessLimit = 1;
    limits.ProcessMemoryLimit = MEMORY;
    check(unsafe {
        SetInformationJobObject(
            j.as_raw_handle(),
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&limits).cast(),
            size_of_val(&limits) as u32,
        )
    })?;
    Ok(j)
}
fn env_block(stage: &Stage) -> io::Result<Vec<u16>> {
    let mut buf = vec![0u16; 32768];
    let size = unsafe { GetWindowsDirectoryW(buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if size == 0 || size >= buf.len() {
        return Err(io::Error::last_os_error());
    }
    let mut env = w("CUDA_CACHE_DISABLE=1");
    // CreateProcessW requires LOCALAPPDATA to create a lowbox process.
    // Give the worker its own read-only stage, never the broker's environment.
    env.extend("LOCALAPPDATA=".encode_utf16());
    env.extend(wide(stage.dir.as_os_str())?);
    env.extend("SystemRoot=".encode_utf16());
    env.extend_from_slice(&buf[..size]);
    env.extend([0, 0]);
    Ok(env)
}
fn cmdline(args: &[&str]) -> io::Result<Vec<u16>> {
    let mut line = String::from("yae-browser-worker.exe");
    for &arg in args {
        line.push_str(" \"");
        let mut backslashes = 0;
        for c in arg.chars() {
            if c == '\\' {
                backslashes += 1;
                continue;
            }
            if c == '"' {
                line.extend(std::iter::repeat_n('\\', backslashes * 2 + 1));
            } else {
                line.extend(std::iter::repeat_n('\\', backslashes));
            }
            backslashes = 0;
            line.push(c);
        }
        line.extend(std::iter::repeat_n('\\', backslashes * 2));
        line.push('"');
    }
    wide(OsStr::new(&line))
}
fn effective_access(token: HANDLE, sid: &str) -> io::Result<bool> {
    // File read bit on a synthetic DACL: the user and package grants must
    // both succeed under the AppContainer dual access check.
    let sd = descriptor(&format!("O:SYG:SYD:(A;;0x1;;;WD)(A;;0x1;;;{sid})"))?;
    let mut privs = [0usize; 32];
    let mut len = size_of_val(&privs) as u32;
    let (mut granted, mut allowed) = (0, 0);
    check(unsafe {
        AccessCheck(
            sd.0,
            token,
            1,
            &GENERIC_MAPPING::default(),
            privs.as_mut_ptr().cast(),
            &mut len,
            &mut granted,
            &mut allowed,
        )
    })?;
    Ok(allowed != 0 && granted == 1)
}
#[derive(Clone, Debug)]
pub struct Diagnostics {
    pub pid: u32,
    pub package_sid: String,
    pub integrity_rid: u32,
    pub capability_count: u32,
    pub lpac: bool,
    pub job_active_limit: u32,
    pub kill_on_job_close: bool,
    pub process_memory_limit: usize,
}
fn verify(process: HANDLE, job: HANDLE, expected: &Sid) -> io::Result<Diagnostics> {
    let t = token(process, TOKEN_QUERY | TOKEN_DUPLICATE)?;
    let h = t.as_raw_handle();
    let is_ac = token_info(h, TokenIsAppContainer)?;
    if is_ac[0] as u32 != 1 {
        return Err(deny("expected AppContainer token"));
    }
    let info = token_info(h, TokenAppContainerSid)?;
    let sid =
        unsafe { (*info.as_ptr().cast::<TOKEN_APPCONTAINER_INFORMATION>()).TokenAppContainer };
    if sid.is_null() || unsafe { EqualSid(sid, expected.0) } == 0 {
        return Err(deny("unexpected worker package SID"));
    }
    let caps = token_info(h, TokenCapabilities)?;
    let capability_count = unsafe { *(caps.as_ptr().cast::<u32>()) };
    if capability_count != 0 {
        return Err(deny("worker has capabilities"));
    }
    let label = token_info(h, TokenIntegrityLevel)?;
    let s = unsafe { (*label.as_ptr().cast::<TOKEN_MANDATORY_LABEL>()).Label.Sid };
    let n = unsafe { *GetSidSubAuthorityCount(s) };
    if n == 0 {
        return Err(deny("invalid integrity SID"));
    }
    let integrity_rid = unsafe { *GetSidSubAuthority(s, u32::from(n) - 1) };
    if integrity_rid != 0x1000 {
        return Err(deny("expected low integrity"));
    }
    let package_sid = sid_string(sid)?;
    let mut imp = null_mut();
    check(unsafe { DuplicateToken(h, SecurityIdentification, &mut imp) })?;
    let imp = own(imp)?;
    if !effective_access(imp.as_raw_handle(), &package_sid)? {
        return Err(deny("package SID access check failed"));
    }
    let lpac = !effective_access(imp.as_raw_handle(), "AC")?;
    if lpac != LPAC {
        return Err(deny("unexpected ALL APPLICATION PACKAGES access"));
    }
    let mut in_job = 0;
    check(unsafe { IsProcessInJob(process, job, &mut in_job) })?;
    if in_job == 0 {
        return Err(deny("worker outside job"));
    }
    let mut lim = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    check(unsafe {
        QueryInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&mut lim as *mut JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of_val(&lim) as u32,
            null_mut(),
        )
    })?;
    let b = lim.BasicLimitInformation;
    if b.ActiveProcessLimit != 1
        || b.LimitFlags & JOB_FLAGS != JOB_FLAGS
        || lim.ProcessMemoryLimit != MEMORY
    {
        return Err(deny("worker job limits differ"));
    }
    Ok(Diagnostics {
        pid: unsafe { GetProcessId(process) },
        package_sid,
        integrity_rid,
        capability_count,
        lpac,
        job_active_limit: b.ActiveProcessLimit,
        kill_on_job_close: true,
        process_memory_limit: lim.ProcessMemoryLimit,
    })
}
pub fn verify_current() -> io::Result<Diagnostics> {
    if unsafe { GetErrorMode() } & QUIET != QUIET {
        return Err(deny("worker did not inherit quiet error mode"));
    }
    let hr = unsafe { WerSetFlags(WER_FAULT_REPORTING_NO_UI) };
    if hr < 0 {
        return Err(context(
            "suppress worker error UI",
            io::Error::from_raw_os_error(hr),
        ));
    }
    verify(unsafe { GetCurrentProcess() }, null_mut(), &package(false)?)
}
pub struct Watchdog(OwnedHandle);
impl Watchdog {
    pub fn terminate(&self) -> io::Result<()> {
        check(unsafe { TerminateProcess(self.0.as_raw_handle(), 125) })
    }
}
pub(super) struct Event(OwnedHandle);

impl Event {
    pub fn new() -> io::Result<Self> {
        use windows_sys::Win32::System::Threading::CreateEventW;
        own(unsafe { CreateEventW(null(), 0, 0, null()) }).map(Self)
    }

    pub fn handle(&self) -> HANDLE {
        self.0.as_raw_handle()
    }

    pub fn signal(&self) -> io::Result<()> {
        use windows_sys::Win32::System::Threading::SetEvent;
        check(unsafe { SetEvent(self.handle()) })
    }
}

pub struct Worker {
    process: OwnedHandle,
    job: Option<OwnedHandle>,
    _stage: Stage,
    pub diagnostics: Diagnostics,
}
impl Worker {
    pub fn duplicate_display_handle(&self, source: BorrowedHandle<'_>) -> io::Result<u64> {
        let mut duplicate = null_mut();
        check(unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                source.as_raw_handle(),
                self.process.as_raw_handle(),
                &mut duplicate,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        })?;
        // The worker owns this handle number. The broker must not close it.
        Ok(duplicate as usize as u64)
    }

    pub fn watchdog(&self) -> io::Result<Watchdog> {
        let mut h = null_mut();
        let p = unsafe { GetCurrentProcess() };
        check(unsafe {
            DuplicateHandle(
                p,
                self.process.as_raw_handle(),
                p,
                &mut h,
                PROCESS_TERMINATE,
                0,
                0,
            )
        })?;
        Ok(Watchdog(own(h)?))
    }
    pub fn terminate(&self) -> io::Result<()> {
        check(unsafe { TerminateProcess(self.process.as_raw_handle(), 125) })
    }
    pub fn wait(&self, timeout: Duration) -> io::Result<u32> {
        match unsafe {
            WaitForSingleObject(
                self.process.as_raw_handle(),
                timeout.as_millis().min(u128::from(u32::MAX - 1)) as u32,
            )
        } {
            WAIT_OBJECT_0 => {
                let mut code = 0;
                check(unsafe { GetExitCodeProcess(self.process.as_raw_handle(), &mut code) })?;
                Ok(code)
            }
            WAIT_TIMEOUT => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "worker wait timed out",
            )),
            _ => Err(io::Error::last_os_error()),
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.job.take());
        let _ = self.wait(Duration::from_secs(3));
    }
}
struct Suspended(OwnedHandle);
impl Drop for Suspended {
    fn drop(&mut self) {
        unsafe {
            TerminateProcess(self.0.as_raw_handle(), 125);
            WaitForSingleObject(self.0.as_raw_handle(), 3000);
        }
    }
}
pub fn launch(executable: &Path, args: &[&str]) -> io::Result<(Worker, File, File, File)> {
    let executable = executable.canonicalize()?;
    if executable != std::env::current_exe()?.canonicalize()? {
        return Err(deny("worker image must be the running broker executable"));
    }
    let sid = package(true)?;
    let stage = Stage::create(&executable, &sid_string(sid.0)?)?;
    let j = job()?;
    let ((r, stdin), (wout, stdout), (werr, stderr)) = (pipe(true)?, pipe(false)?, pipe(false)?);
    let list = [
        r.as_raw_handle(),
        wout.as_raw_handle(),
        werr.as_raw_handle(),
    ];
    let security = SECURITY_CAPABILITIES {
        AppContainerSid: sid.0,
        Capabilities: null_mut(),
        CapabilityCount: 0,
        Reserved: 0,
    };
    let opt_out = 1u32;
    let mut attrs = Attrs::new(if LPAC { 3 } else { 2 })?;
    attrs.set(PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &security)?;
    attrs.set(PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &list)?;
    if LPAC {
        attrs.set(
            PROC_THREAD_ATTRIBUTE_ALL_APPLICATION_PACKAGES_POLICY,
            &opt_out,
        )?;
    }
    let mut si = STARTUPINFOEXW::default();
    si.StartupInfo.cb = size_of_val(&si) as u32;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = list[0];
    si.StartupInfo.hStdOutput = list[1];
    si.StartupInfo.hStdError = list[2];
    si.lpAttributeList = attrs.p;
    let (exe, dir) = (wide(stage.exe.as_os_str())?, wide(stage.dir.as_os_str())?);
    let mut cmd = cmdline(args)?;
    let env = env_block(&stage)?;
    let mut pi = PROCESS_INFORMATION::default();
    let launch_lock = CREATE_LOCK
        .lock()
        .map_err(|_| io::Error::other("process creation lock poisoned"))?;
    let old_mode = unsafe { GetErrorMode() };
    unsafe { SetErrorMode(old_mode | QUIET) };
    let created = check(unsafe {
        CreateProcessW(
            exe.as_ptr(),
            cmd.as_mut_ptr(),
            null(),
            null(),
            1,
            CREATE_SUSPENDED
                | CREATE_NO_WINDOW
                | CREATE_UNICODE_ENVIRONMENT
                | EXTENDED_STARTUPINFO_PRESENT,
            env.as_ptr().cast(),
            dir.as_ptr(),
            &si.StartupInfo,
            &mut pi,
        )
    });
    unsafe { SetErrorMode(old_mode) };
    drop(launch_lock);
    created.map_err(|e| context("create isolated worker", e))?;
    let p = Suspended(own(pi.hProcess)?);
    let t = own(pi.hThread)?;
    check(unsafe { AssignProcessToJobObject(j.as_raw_handle(), p.0.as_raw_handle()) })
        .map_err(|e| context("assign isolated worker to job", e))?;
    let diagnostics = verify(p.0.as_raw_handle(), j.as_raw_handle(), &sid)
        .map_err(|e| context("verify suspended worker", e))?;
    if unsafe { ResumeThread(t.as_raw_handle()) } != 1 {
        return Err(io::Error::other("cannot resume isolated worker"));
    }
    // Job ownership now guarantees cleanup. Transfer the process without
    // running the suspended-process failure guard.
    let p = std::mem::ManuallyDrop::new(p);
    let process = unsafe { std::ptr::read(&p.0) };
    Ok((
        Worker {
            process,
            job: Some(j),
            _stage: stage,
            diagnostics,
        },
        stdin,
        stdout,
        stderr,
    ))
}
