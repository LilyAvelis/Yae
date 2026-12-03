//! Resolve article links in the trusted broker and fetch through WSL.

use super::{
    navigation::Deadline,
    transport::{self, Request, Target},
    windows::Event,
};
use std::{
    sync::{Arc, mpsc},
    thread,
    time::Instant,
};
use windows_sys::Win32::Foundation::HANDLE;

const ORIGIN: &str = "https://ru.wikipedia.org";
pub(super) const OCTOPODS: &str = concat!(
    "https://ru.wikipedia.org/wiki/",
    "%D0%9E%D1%81%D1%8C%D0%BC%D0%B8%D0%BD%D0%BE%D0%B3%D0%B8"
);

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Link {
    pub url: Option<String>,
    pub anchor: Option<String>,
}

fn decode(value: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(value.len());
    let mut input = value.as_bytes().iter();
    while let Some(&next) = input.next() {
        if next == b'%' {
            let first = char::from(*input.next()?).to_digit(16)? as u8;
            let second = char::from(*input.next()?).to_digit(16)? as u8;
            bytes.push(first * 16 + second);
        } else {
            bytes.push(next);
        }
    }
    let value = String::from_utf8(bytes).ok()?;
    (!value.chars().any(char::is_control)).then_some(value)
}

pub(super) fn resolve(href: &str) -> Option<Link> {
    if href.len() > 2048 || href.contains('\\') || href.chars().any(char::is_control) {
        return None;
    }
    let (path, fragment) = href.split_once('#').unwrap_or((href, ""));
    let anchor = if fragment.is_empty() {
        None
    } else {
        let name = decode(fragment)?;
        (name.len() <= 256).then_some(name)
    };
    if path.is_empty() {
        return Some(Link {
            url: None,
            anchor: Some(anchor?),
        });
    }
    let path = path
        .strip_prefix(ORIGIN)
        .or_else(|| path.strip_prefix("//ru.wikipedia.org"))
        .unwrap_or(path);
    let title = decode(path.strip_prefix("/wiki/")?)?;
    if title.is_empty()
        || title == "."
        || title == ".."
        || title.contains(['/', '\\', ':', '?', '#'])
    {
        return None;
    }
    let mut url = String::from(ORIGIN);
    url.push_str("/wiki/");
    for byte in title.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            url.push(char::from(byte));
        } else {
            use std::fmt::Write;
            write!(&mut url, "%{byte:02X}").unwrap();
        }
    }
    Some(Link {
        url: Some(url),
        anchor,
    })
}

pub(super) fn fetch(request: &Request, deadline: &Deadline) -> Result<Vec<u8>, String> {
    let start = Instant::now();
    let bytes = transport::fetch_display(request, deadline)?;
    println!(
        "wikipedia_desktop_network bytes={} wall_ms={:.2}",
        bytes.len(),
        start.elapsed().as_secs_f64() * 1000.,
    );
    Ok(bytes)
}

#[derive(Clone)]
pub(super) struct Document {
    pub url: String,
    pub bundle: Arc<Vec<u8>>,
    pub scroll: u32,
}

pub(super) struct Navigation {
    ready: Arc<Event>,
    result: mpsc::Receiver<Result<(Document, Option<String>), String>>,
    deadline: Deadline,
}

impl Navigation {
    pub fn start(
        id: u32,
        generation: u64,
        url: String,
        anchor: Option<String>,
        deadline: Deadline,
    ) -> Result<Self, String> {
        let request = Request {
            id,
            generation,
            target: Target::WikiDesktop(url),
        };
        Self::start_with(request, anchor, deadline, fetch)
    }

    fn start_with(
        request: Request,
        anchor: Option<String>,
        deadline: Deadline,
        fetch: impl FnOnce(&Request, &Deadline) -> Result<Vec<u8>, String> + Send + 'static,
    ) -> Result<Self, String> {
        let ready = Arc::new(Event::new().map_err(super::message)?);
        let notify = Arc::clone(&ready);
        let scope = deadline.clone();
        let (send, result) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("wikipedia-navigation".into())
            .spawn(move || {
                let data = fetch(&request, &scope).map(|bundle| {
                    (
                        Document {
                            url: request.target.url().into(),
                            bundle: Arc::new(bundle),
                            scroll: 0,
                        },
                        anchor,
                    )
                });
                let _ = send.send(data);
                let _ = notify.signal();
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            ready,
            result,
            deadline,
        })
    }

    pub fn event(&self) -> HANDLE {
        self.ready.handle()
    }

    pub fn finish(self) -> Result<(Document, Option<String>, Deadline), String> {
        self.deadline.check().map_err(super::message)?;
        let (document, anchor) = self.result.try_recv().map_err(super::message)??;
        Ok((document, anchor, self.deadline))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wiki_links_normalize_articles_and_keep_sections() {
        assert_eq!(
            resolve("/wiki/Осьминоги#%D0%93%D0%B5%D0%BD%D0%BE%D0%BC"),
            Some(Link {
                url: Some(OCTOPODS.into()),
                anchor: Some("Геном".into()),
            })
        );
        assert_eq!(
            resolve("#Классификация").unwrap().anchor.as_deref(),
            Some("Классификация")
        );
        assert!(resolve("https://ru.wikipedia.org/wiki/Головоногие").is_some());
        for href in [
            "https://example.com/wiki/Article",
            "http://ru.wikipedia.org/wiki/Article",
            "https://ru.wikipedia.org.example.com/wiki/A",
            "/wiki/Служебная:Вход",
            "/wiki/%2e%2e",
            "/wiki/Article?action=edit",
            "/wiki/%0aArticle",
        ] {
            assert!(resolve(href).is_none(), "{href}");
        }
    }

    #[test]
    fn a_slow_fixture_cannot_promote_a_late_network_response_after_back_or_close() {
        use super::super::navigation::{Generation, WindowLifetime};
        use windows_sys::Win32::{
            Foundation::WAIT_OBJECT_0, System::Threading::WaitForSingleObject,
        };
        for close in [false, true] {
            let lifetime = WindowLifetime::default();
            let gate = Generation::default();
            let generation = gate.begin(0).unwrap();
            let deadline = Deadline::navigate(lifetime.clone()).bind(gate.clone(), generation);
            let (send, allow) = mpsc::channel();
            let request = Request {
                id: 5,
                generation,
                target: Target::WikiDesktop(OCTOPODS.into()),
            };
            let job = Navigation::start_with(request, None, deadline, move |_, _| {
                allow.recv().unwrap();
                Ok(b"stale response".to_vec())
            })
            .unwrap();
            if close {
                lifetime.close();
            } else {
                gate.revoke();
            }
            send.send(()).unwrap();
            assert_eq!(
                unsafe { WaitForSingleObject(job.event(), 1000) },
                WAIT_OBJECT_0
            );
            assert!(job.finish().is_err());
        }
    }
}
