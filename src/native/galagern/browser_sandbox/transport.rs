use super::{
    MAX_CSS_HTML, ORIGIN, WIKIPEDIA, message,
    navigation::{Deadline, POLL_INTERVAL, Stop},
    system_directory, wiki,
};
use crate::native::galagern::html::desktop::BUNDLE_LIMIT;
use std::{
    io::{self, Read},
    os::windows::{io::AsRawHandle, process::CommandExt},
    process::{Command, Stdio},
    ptr, thread,
    time::{SystemTime, UNIX_EPOCH},
};
use windows_sys::Win32::{
    Foundation::{ERROR_BROKEN_PIPE, ERROR_NO_DATA},
    System::{Pipes::PeekNamedPipe, Threading::CREATE_NO_WINDOW},
};

const HEADER_BYTES: usize = 19;
const MAX_URL_BYTES: usize = 8192;
const DIAGNOSTIC_LIMIT: usize = 4096;

#[derive(Clone, Debug)]
pub(super) enum Target {
    Example,
    WikiArticle,
    WikiDesktop(String),
}

impl Target {
    fn kind(&self) -> u8 {
        match self {
            Self::Example | Self::WikiArticle => 1,
            Self::WikiDesktop(_) => 2,
        }
    }

    fn limit(&self) -> usize {
        match self {
            Self::Example => 5 * 1024 * 1024,
            Self::WikiArticle => MAX_CSS_HTML,
            Self::WikiDesktop(_) => BUNDLE_LIMIT,
        }
    }

    pub fn url(&self) -> &str {
        match self {
            Self::Example => ORIGIN,
            Self::WikiArticle => WIKIPEDIA,
            Self::WikiDesktop(url) => url,
        }
    }

    fn validate(&self) -> Result<(), Failure> {
        if let Self::WikiDesktop(url) = self {
            let valid = wiki::resolve(url)
                .is_some_and(|link| link.anchor.is_none() && link.url.as_ref() == Some(url));
            if !valid {
                return Err(Failure::Denied);
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct Request {
    pub id: u32,
    pub generation: u64,
    pub target: Target,
}

impl Request {
    fn accept(&self, mut response: Vec<u8>) -> Result<Vec<u8>, Failure> {
        let header = response.get(..HEADER_BYTES).ok_or(Failure::Incompatible)?;
        if &header[..4] != b"GTF1" {
            return Err(Failure::Incompatible);
        }
        let url = self.target.url().as_bytes();
        let url_length = u16::from_le_bytes(header[17..19].try_into().unwrap()) as usize;
        if header[4..8] != self.id.to_le_bytes()
            || header[8..16] != self.generation.to_le_bytes()
            || header[16] != self.target.kind()
            || url_length != url.len()
            || response.get(HEADER_BYTES..HEADER_BYTES + url_length) != Some(url)
        {
            return Err(Failure::BadResponse);
        }
        let prefix = HEADER_BYTES + url_length;
        if !(prefix + 1..=prefix + self.target.limit()).contains(&response.len()) {
            return Err(Failure::BadResponse);
        }
        response.copy_within(prefix.., 0);
        response.truncate(response.len() - prefix);
        Ok(response)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Failure {
    Cancelled,
    Deadline,
    Denied,
    Unavailable,
    BadResponse,
    Configuration,
    Incompatible,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cancelled => "The network action was cancelled",
            Self::Deadline => "The network deadline expired",
            Self::Denied => "The transport denied this origin or resource",
            Self::Unavailable => "The Galagern WSL transport or its relay is unavailable",
            Self::BadResponse => "The transport returned an invalid response",
            Self::Configuration => "The Galagern transport profile failed to initialize",
            Self::Incompatible => "The WSL fetcher must use the GTF1 Galagern transport profile",
        })
    }
}

impl From<Stop> for Failure {
    fn from(stop: Stop) -> Self {
        match stop {
            Stop::Cancelled => Self::Cancelled,
            Stop::Deadline => Self::Deadline,
        }
    }
}

fn exit_failure(code: Option<i32>, diagnostics: &[u8]) -> Failure {
    match code {
        Some(20) => Failure::Denied,
        Some(21) => Failure::Deadline,
        Some(22) => Failure::Unavailable,
        Some(23) => Failure::BadResponse,
        Some(24) => Failure::Configuration,
        Some(25) => Failure::Cancelled,
        Some(2)
            if diagnostics
                .windows(21)
                .any(|p| p == b"Usage: galagern-fetch") =>
        {
            Failure::Incompatible
        }
        _ => Failure::Unavailable,
    }
}

pub(super) fn fetch(request: &Request, deadline: &Deadline) -> Result<Vec<u8>, Failure> {
    request.target.validate()?;
    let remaining = deadline.remaining()?;
    let end = SystemTime::now()
        .checked_add(remaining)
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .ok_or(Failure::Configuration)?;
    let launcher = system_directory()
        .map_err(|_| Failure::Configuration)?
        .join("wsl.exe");
    let distro = std::env::var_os("YAE_GALAGERN_WSL_DISTRO").unwrap_or("NixOS-Galagern".into());
    if distro.is_empty() {
        return Err(Failure::Configuration);
    }
    let mut child = Command::new(launcher)
        .arg("--distribution")
        .arg(distro)
        .args([
            "--user",
            "root",
            "--exec",
            "/run/current-system/sw/bin/galagern-fetch",
            "--request",
            &request.id.to_string(),
            "--generation",
            &request.generation.to_string(),
            "--deadline-ms",
            &end.as_millis().to_string(),
            "--",
            request.target.url(),
            if request.target.kind() == 1 {
                "html"
            } else {
                "desktop"
            },
        ])
        .env_remove("WSLENV")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|_| Failure::Unavailable)?;
    let mut output = child.stdout.take().expect("piped WSL stdout");
    let mut diagnostic = child.stderr.take().expect("piped WSL stderr");
    let limit = request.target.limit() + HEADER_BYTES + MAX_URL_BYTES;
    let mut bytes = Vec::new();
    let mut errors = Vec::new();
    let result = (|| {
        loop {
            deadline.check()?;
            let exit = child.try_wait().map_err(|_| Failure::Unavailable)?;
            let output_read = pump(&mut output, &mut bytes, limit, true)?;
            let error_read = pump(&mut diagnostic, &mut errors, DIAGNOSTIC_LIMIT, false)?;
            if !output_read && !error_read {
                if let Some(status) = exit {
                    if !status.success() {
                        return Err(exit_failure(status.code(), &errors));
                    }
                    return request.accept(bytes);
                }
                thread::sleep(deadline.remaining()?.min(POLL_INTERVAL));
            }
        }
    })();
    // EOF revokes the Linux lease. Its transient service also has an independent
    // runtime ceiling in case the WSL forwarding process goes away first.
    drop(child.stdin.take());
    if child.try_wait().ok().flatten().is_none() {
        let _ = child.kill();
    }
    result
}

fn pump(
    pipe: &mut (impl Read + AsRawHandle),
    bytes: &mut Vec<u8>,
    limit: usize,
    reject_overflow: bool,
) -> Result<bool, Failure> {
    let mut available = 0;
    let ok = unsafe {
        PeekNamedPipe(
            pipe.as_raw_handle(),
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            &mut available,
            ptr::null_mut(),
        )
    };
    if ok == 0 {
        let error = io::Error::last_os_error()
            .raw_os_error()
            .map(|value| value as u32);
        return if matches!(error, Some(ERROR_BROKEN_PIPE | ERROR_NO_DATA)) {
            Ok(false)
        } else {
            Err(Failure::Unavailable)
        };
    }
    if available == 0 {
        return Ok(false);
    }
    let mut buffer = [0; 16 * 1024];
    let read = (available as usize).min(buffer.len());
    let got = pipe
        .read(&mut buffer[..read])
        .map_err(|_| Failure::Unavailable)?;
    let keep = (limit - bytes.len()).min(got);
    if reject_overflow && keep != got {
        return Err(Failure::BadResponse);
    }
    bytes.extend_from_slice(&buffer[..keep]);
    Ok(got != 0)
}

pub(super) fn fetch_display(request: &Request, deadline: &Deadline) -> Result<Vec<u8>, String> {
    fetch(request, deadline).map_err(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_identity_includes_request_generation_origin_and_kind() {
        let request = Request {
            id: 5,
            generation: 7,
            target: Target::Example,
        };
        let url = request.target.url().as_bytes();
        let mut bytes = b"GTF1".to_vec();
        bytes.extend(5u32.to_le_bytes());
        bytes.extend(7u64.to_le_bytes());
        bytes.push(1);
        bytes.extend((url.len() as u16).to_le_bytes());
        bytes.extend(url);
        bytes.extend(b"<p>fixture</p>");
        assert_eq!(request.accept(bytes.clone()).unwrap(), b"<p>fixture</p>");
        for offset in [4, 8, 16, 17, HEADER_BYTES + 8] {
            let mut corrupted = bytes.clone();
            corrupted[offset] ^= 1;
            assert_eq!(request.accept(corrupted), Err(Failure::BadResponse));
        }
    }

    #[test]
    fn old_launcher_reports_profile_needs_upgrade_without_echoing_diagnostics() {
        assert_eq!(
            exit_failure(
                Some(2),
                b"Usage: galagern-fetch https://allowed-origin/path"
            ),
            Failure::Incompatible
        );
        assert_eq!(
            exit_failure(Some(22), b"untrusted provider diagnostic"),
            Failure::Unavailable
        );
    }
}
