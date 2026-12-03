//! A single Windows window for the local interactive Galagern page.

mod dx;

use super::{
    Broker, HEIGHT, Op, Packet, Status, WIDTH, WORKER_TIMEOUT, finish, message,
    navigation::{Deadline, Generation, WindowLifetime},
    require_ok,
    transport::{self, Request, Target},
    wiki,
    windows::Event,
    word,
};
use crate::cuda::native::display::MAX_DISPLAY_EDGE;
use crate::native::galagern::html::BROWSER_JS_MAX_TIME;
use dx::Presenter;
use std::{
    cell::Cell,
    collections::VecDeque,
    ffi::OsString,
    io::Write,
    ptr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::Instant,
};
use windows_sys::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WAIT_OBJECT_0, WPARAM},
    Graphics::Gdi::{BeginPaint, EndPaint, PAINTSTRUCT, ScreenToClient},
    System::{
        LibraryLoader::GetModuleHandleW,
        Threading::{INFINITE, WaitForMultipleObjects, WaitForSingleObject},
    },
    UI::{
        HiDpi::{
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForSystem,
            SetProcessDpiAwarenessContext,
        },
        WindowsAndMessaging::*,
    },
};

const MOTION: &[u8] = include_bytes!("../../../../demos/galagern-html/fixtures/js-motion.html");
const EXPEDITION: &[u8] =
    include_bytes!("../../../../demos/galagern-html/fixtures/js-expedition.html");

#[derive(Clone, Copy)]
enum Input {
    Click(u32, u32),
    Scroll(i32),
    Back,
}

struct WindowMessages {
    input: Cell<Option<Input>>,
    drag_strip: bool,
}

enum Work {
    Click {
        x: u32,
        y: u32,
        observed: u64,
        deadline: Deadline,
    },
    Scroll(i32),
    Back {
        cancelled: bool,
    },
}

const CAPTION_CHANGED: u32 = WM_APP + 1;
const MAX_PENDING_INPUTS: usize = 8;

struct Shared {
    changed: Event,
    lifetime: WindowLifetime,
    generation: Generation,
    loading: AtomicU64,
    pending: Mutex<VecDeque<Work>>,
    caption: Mutex<Option<String>>,
}

impl Shared {
    fn new() -> Result<Self, String> {
        Ok(Self {
            changed: Event::new().map_err(message)?,
            lifetime: WindowLifetime::default(),
            generation: Generation::default(),
            loading: AtomicU64::new(0),
            pending: Mutex::new(VecDeque::new()),
            caption: Mutex::new(None),
        })
    }

    fn push(&self, input: Input, article: bool, desktop: bool) {
        let mut pending = self.pending.lock().unwrap();
        let work = match input {
            Input::Scroll(delta) if article => {
                if let Some(Work::Scroll(previous)) = pending.back_mut() {
                    *previous = previous.saturating_add(delta);
                    return;
                }
                Work::Scroll(delta)
            }
            Input::Click(x, y) if desktop || !article => Work::Click {
                x,
                y,
                observed: self.generation.current(),
                deadline: Deadline::navigate(self.lifetime.clone()),
            },
            Input::Back if desktop => {
                let cancelled = self.loading.swap(0, Ordering::AcqRel) != 0;
                self.generation.revoke();
                pending.retain(|work| matches!(work, Work::Back { .. }));
                Work::Back { cancelled }
            }
            _ => return,
        };
        if pending.len() == MAX_PENDING_INPUTS {
            pending.pop_front();
        }
        pending.push_back(work);
        let _ = self.changed.signal();
    }

    fn pop(&self) -> Option<Work> {
        let mut pending = self.pending.lock().unwrap();
        let next = pending.pop_front();
        if !pending.is_empty() {
            let _ = self.changed.signal();
        }
        next
    }

    fn finish_navigation(&self, generation: u64) -> bool {
        self.loading
            .compare_exchange(generation, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn close(&self) {
        self.lifetime.close();
        self.generation.revoke();
        let _ = self.changed.signal();
    }

    fn set_title(&self, hwnd: HWND, title: &str) {
        *self.caption.lock().unwrap() = Some(title.into());
        unsafe { PostMessageW(hwnd, CAPTION_CHANGED, 0, 0) };
    }
}

#[derive(PartialEq, Eq)]
enum Page {
    Motion,
    Expedition,
    Wikipedia,
    Desktop,
}

struct Desktop {
    current: wiki::Document,
    back: VecDeque<wiki::Document>,
    loading: Option<(u64, wiki::Navigation)>,
    title: String,
}

struct Window(HWND);

impl Drop for Window {
    fn drop(&mut self) {
        unsafe {
            if IsWindow(self.0) != 0 {
                DestroyWindow(self.0);
            }
        }
    }
}

struct Viewer {
    hwnd: HWND,
    frame: [u32; 2],
    broker: Broker,
    presenter: Presenter,
    clock: Instant,
    next_id: u32,
    scroll_limit: Option<u32>,
    scroll: u32,
    desktop: Option<Desktop>,
    shared: Arc<Shared>,
}

impl Viewer {
    fn open(
        hwnd: HWND,
        html: Vec<u8>,
        frame: [u32; 2],
        page: Page,
        shared: Arc<Shared>,
        deadline: &Deadline,
    ) -> Result<Self, String> {
        let mut broker = Broker::open_with(deadline)?;
        let adapter = require_ok(
            broker.exchange_with(Packet::request(Op::DisplayAdapter, 2, vec![]), deadline)?,
        )?;
        let presenter = Presenter::open(hwnd, &adapter.body, frame)?;
        attach(&mut broker, &presenter, frame, 3, deadline)?;
        let mut viewer = Self {
            hwnd,
            frame,
            broker,
            presenter,
            clock: Instant::now(),
            next_id: 4,
            scroll_limit: None,
            scroll: 0,
            desktop: None,
            shared,
        };
        if page == Page::Wikipedia {
            viewer.broker.prepare_css_fonts(4, deadline)?;
            let request = viewer.packet(Op::LoadArticle, html);
            require_ok(viewer.broker.exchange_with(request, deadline)?)?;
            viewer.update_scroll_limit(deadline)?;
        } else if page == Page::Desktop {
            viewer.broker.prepare_css_fonts(4, deadline)?;
            let current = wiki::Document {
                url: wiki::OCTOPODS.into(),
                bundle: Arc::new(html),
                scroll: 0,
            };
            let title = viewer.install_desktop(&current, deadline)?;
            viewer.set_title(&title);
            viewer.desktop = Some(Desktop {
                current,
                back: VecDeque::new(),
                loading: None,
                title,
            });
        } else {
            let request = viewer.packet(Op::LoadJs, html);
            require_ok(viewer.broker.dispatch_with(request, deadline)?)?;
        }
        Ok(viewer)
    }

    fn update_scroll_limit(&mut self, deadline: &Deadline) -> Result<(), String> {
        let request = self.packet(Op::CssInfo, vec![]);
        let info = require_ok(self.broker.exchange_with(request, deadline)?)?;
        let height = word(&info.body[4..8]);
        let commands = word(&info.body[8..12]);
        println!("wikipedia_layout height={height} paint_commands={commands}");
        let extra = u64::from(height.saturating_sub(self.frame[1]));
        self.scroll_limit = Some((extra * HEIGHT as u64).div_ceil(u64::from(self.frame[1])) as u32);
        self.scroll = 0;
        Ok(())
    }

    fn set_title(&self, caption: &str) {
        self.shared.set_title(self.hwnd, caption);
    }

    fn install_desktop(
        &mut self,
        doc: &wiki::Document,
        deadline: &Deadline,
    ) -> Result<String, String> {
        let started = Instant::now();
        let request = self.packet(Op::LoadDesktop, doc.bundle.as_ref().clone());
        let reply = self.broker.exchange_with(request, deadline)?;
        if reply.status != Status::Ok {
            return Err(format!(
                "Wikipedia renderer: {}",
                String::from_utf8_lossy(&reply.body)
            ));
        }
        let (stats, title) = reply
            .body
            .split_at_checked(20)
            .ok_or("Missing document stats")?;
        let fields: Vec<_> = stats.chunks_exact(4).map(word).collect();
        let title = format!(
            "Галагерн — {}",
            std::str::from_utf8(title).map_err(message)?
        );
        self.update_scroll_limit(deadline)?;
        println!(
            "wikipedia_desktop_page html_bytes={} css_bytes={} stylesheets={} images={} failed={} load_ms={:.2}",
            fields[0],
            fields[1],
            fields[2],
            fields[3],
            fields[4],
            started.elapsed().as_secs_f64() * 1000.,
        );
        std::io::stdout().flush().map_err(message)?;
        Ok(title)
    }

    fn scroll_to(&mut self, target: u32, deadline: &Deadline) -> Result<(), String> {
        let target = target.min(self.scroll_limit.unwrap_or(0));
        if target != self.scroll {
            let mut body = target.to_le_bytes().to_vec();
            body.extend(self.timestamp().to_le_bytes());
            let request = self.packet(Op::ScrollTo, body);
            require_ok(self.broker.exchange_with(request, deadline)?)?;
            self.scroll = target;
        }
        Ok(())
    }

    fn jump_to(&mut self, anchor: &str, deadline: &Deadline) -> Result<(), String> {
        let request = self.packet(Op::FindAnchor, anchor.as_bytes().to_vec());
        let reply = self.broker.exchange_with(request, deadline)?;
        if reply.status == Status::Ok {
            let top = word(&reply.body);
            self.scroll_to(top.saturating_sub(12), deadline)?;
            println!("wikipedia_section scroll={}", self.scroll);
            std::io::stdout().flush().map_err(message)?;
        }
        Ok(())
    }

    fn follow_link(
        &mut self,
        x: u32,
        y: u32,
        observed: u64,
        deadline: Deadline,
    ) -> Result<(), String> {
        if deadline.check().is_err()
            || observed != self.shared.generation.current()
            || self
                .desktop
                .as_ref()
                .is_some_and(|page| page.loading.is_some())
        {
            return Ok(());
        }
        let mut point = x.to_le_bytes().to_vec();
        point.extend(y.to_le_bytes());
        let request = self.packet(Op::LinkAt, point);
        let id = request.id;
        let reply = self.broker.exchange_with(request, &deadline)?;
        if reply.status != Status::Ok {
            return Ok(());
        }
        let href = std::str::from_utf8(&reply.body).map_err(message)?;
        let Some(link) = wiki::resolve(href) else {
            return Ok(());
        };
        let desktop = self.desktop.as_mut().unwrap();
        if let Some(url) = link.url.filter(|url| url != &desktop.current.url) {
            let Some(generation) = self.shared.generation.begin(observed) else {
                return Ok(());
            };
            let deadline = deadline.bind(self.shared.generation.clone(), generation);
            self.shared.loading.store(generation, Ordering::Release);
            let navigation = wiki::Navigation::start(id, generation, url, link.anchor, deadline);
            match navigation {
                Ok(job) => {
                    desktop.loading = Some((generation, job));
                    self.set_title("Галагерн — Загрузка Википедии");
                }
                Err(error) => {
                    self.shared.finish_navigation(generation);
                    eprintln!("Wikipedia navigation: {error}");
                }
            };
        } else if let Some(anchor) = link.anchor {
            self.jump_to(&anchor, &deadline)?;
        } else {
            self.scroll_to(0, &deadline)?;
        }
        Ok(())
    }

    fn navigation_event(&self) -> Option<*mut std::ffi::c_void> {
        self.desktop
            .as_ref()?
            .loading
            .as_ref()
            .map(|(_, job)| job.event())
    }

    fn finish_navigation(&mut self) -> Result<Option<bool>, String> {
        let desktop = self.desktop.as_mut().unwrap();
        let Some((generation, job)) = desktop.loading.take() else {
            return Ok(None);
        };
        let previous_scroll = self.scroll;
        let (doc, anchor, deadline) = match job.finish() {
            Ok(data) => data,
            Err(error) => {
                if self.shared.finish_navigation(generation) {
                    eprintln!("Wikipedia navigation: {error}");
                }
                self.set_title(&self.desktop.as_ref().unwrap().title);
                return Ok(None);
            }
        };
        let mut frame_available = false;
        let staged: Result<_, String> = (|| {
            let title = self.install_desktop(&doc, &deadline)?;
            if let Some(anchor) = anchor {
                self.jump_to(&anchor, &deadline)?;
            }
            self.wait_for_frame(&deadline)?;
            frame_available = true;
            let active = self.stage_frame(&deadline)?;
            deadline.check().map_err(message)?;
            if !self.shared.finish_navigation(generation) {
                return Err("Wikipedia navigation cancelled".into());
            }
            Ok((title, active))
        })();
        let (title, active) = match staged {
            Ok(result) => result,
            Err(error) => {
                if self.shared.finish_navigation(generation) {
                    eprintln!("Wikipedia navigation: {error}");
                }
                if self.shared.lifetime.closed() {
                    return Ok(None);
                }
                self.restore_desktop(previous_scroll)?;
                self.set_title(&self.desktop.as_ref().unwrap().title);
                let recovery = self.operation_deadline();
                if !frame_available {
                    self.wait_for_frame(&recovery)?;
                }
                return self.show_frame_with(&recovery).map(Some);
            }
        };
        self.presenter.show_frame()?;
        self.set_title(&title);
        let desktop = self.desktop.as_mut().unwrap();
        desktop.current.scroll = previous_scroll;
        desktop
            .back
            .push_back(std::mem::replace(&mut desktop.current, doc));
        if desktop.back.len() > 5 {
            desktop.back.pop_front();
        }
        desktop.title = title;
        Ok(Some(active))
    }

    fn restore_desktop(&mut self, scroll: u32) -> Result<(), String> {
        let current = self
            .desktop
            .as_ref()
            .ok_or("Missing Wikipedia document")?
            .current
            .clone();
        let deadline = self.operation_deadline();
        let _ = self.broker.watchdog.terminate();
        let mut broker = Broker::open_with(&deadline)?;
        let id = self.packet(Op::AttachDisplay, Vec::new()).id;
        attach(&mut broker, &self.presenter, self.frame, id, &deadline)?;
        broker.prepare_css_fonts(id, &deadline)?;
        self.broker = broker;
        self.install_desktop(&current, &deadline)?;
        self.scroll_to(scroll, &deadline)
    }

    fn go_back(&mut self, cancelled: bool, deadline: &Deadline) -> Result<(), String> {
        let desktop = self.desktop.as_mut().unwrap();
        if cancelled {
            self.set_title(&self.desktop.as_ref().unwrap().title);
            return Ok(());
        }
        let Some(doc) = desktop.back.pop_back() else {
            return Ok(());
        };
        let previous_scroll = self.scroll;
        let loaded = self.install_desktop(&doc, deadline).and_then(|title| {
            self.scroll_to(doc.scroll, deadline)?;
            Ok(title)
        });
        let title = match loaded {
            Ok(title) => title,
            Err(error) => {
                eprintln!("{error}");
                self.desktop.as_mut().unwrap().back.push_back(doc);
                if !self.shared.lifetime.closed() {
                    self.restore_desktop(previous_scroll)?;
                }
                return Ok(());
            }
        };
        self.set_title(&title);
        let desktop = self.desktop.as_mut().unwrap();
        desktop.current = doc;
        desktop.title = title;
        Ok(())
    }

    fn packet(&mut self, op: Op, body: Vec<u8>) -> Packet {
        let id = self.next_id;
        self.next_id = id.wrapping_add(1).max(1);
        Packet::request(op, id, body)
    }

    fn tick(&mut self, timestamp: u32) -> Result<(), String> {
        self.tick_with(timestamp, &self.operation_deadline())
    }

    fn tick_with(&mut self, timestamp: u32, deadline: &Deadline) -> Result<(), String> {
        let packet = self.packet(Op::JsTick, timestamp.to_le_bytes().to_vec());
        require_ok(self.broker.dispatch_with(packet, deadline)?)?;
        Ok(())
    }

    fn click(&mut self, x: u32, y: u32) -> Result<bool, String> {
        self.click_with(x, y, &self.operation_deadline())
    }

    fn click_with(&mut self, x: u32, y: u32, deadline: &Deadline) -> Result<bool, String> {
        let mut point = x.to_le_bytes().to_vec();
        point.extend(y.to_le_bytes());
        let packet = self.packet(Op::JsPointer, point);
        let reply = self.broker.dispatch_with(packet, deadline)?;
        match reply.status {
            Status::Ok => Ok(true),
            Status::Rejected => Ok(false),
            _ => Err("The local page rejected the pointer coordinates".into()),
        }
    }

    fn show_frame(&mut self) -> Result<bool, String> {
        self.show_frame_with(&self.operation_deadline())
    }

    fn show_frame_with(&mut self, deadline: &Deadline) -> Result<bool, String> {
        let active = self.stage_frame(deadline)?;
        deadline.check().map_err(message)?;
        self.presenter.show_frame()?;
        Ok(active)
    }

    fn wait_for_frame(&self, deadline: &Deadline) -> Result<(), String> {
        loop {
            let remaining = deadline.remaining().map_err(message)?;
            let result = unsafe {
                WaitForSingleObject(
                    self.presenter.frame_event(),
                    remaining.min(super::POLL_INTERVAL).as_millis().max(1) as u32,
                )
            };
            if result == WAIT_OBJECT_0 {
                return Ok(());
            }
            if result != windows_sys::Win32::Foundation::WAIT_TIMEOUT {
                return Err(last_error("wait for a page frame"));
            }
        }
    }

    fn stage_frame(&mut self, deadline: &Deadline) -> Result<bool, String> {
        let request = self.packet(Op::Present, self.timestamp().to_le_bytes().to_vec());
        let response = require_ok(self.broker.exchange_with(request, deadline)?)?;
        match word(&response.body) {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("Invalid frame scheduling status".into()),
        }
    }

    fn timestamp(&self) -> u32 {
        self.clock
            .elapsed()
            .as_millis()
            .min(u128::from(BROWSER_JS_MAX_TIME)) as u32
    }

    fn operation_deadline(&self) -> Deadline {
        Deadline::new(WORKER_TIMEOUT, self.shared.lifetime.clone())
    }

    fn input(&mut self, input: Work) -> Result<(), String> {
        let operation = self.operation_deadline();
        if self.scroll_limit.is_some() {
            match input {
                Work::Scroll(delta) => {
                    self.scroll_to(self.scroll.saturating_add_signed(delta), &operation)?
                }
                Work::Click {
                    x,
                    y,
                    observed,
                    deadline,
                } if self.desktop.is_some() => self.follow_link(x, y, observed, deadline)?,
                Work::Back { cancelled } if self.desktop.is_some() => {
                    self.go_back(cancelled, &operation)?
                }
                _ => {}
            }
        } else if let Work::Click { x, y, deadline, .. } = input {
            self.tick_with(self.timestamp(), &deadline)?;
            self.click_with(x, y, &deadline)?;
        }
        Ok(())
    }

    fn shutdown(&mut self) -> Result<(), String> {
        let packet = self.packet(Op::Quit, Vec::new());
        require_ok(self.broker.dispatch(packet)?)?;
        finish(&self.broker)
    }
}

fn attach(
    broker: &mut Broker,
    presenter: &Presenter,
    frame: [u32; 2],
    id: u32,
    deadline: &Deadline,
) -> Result<(), String> {
    let (handle, allocation) = presenter.shared_handle();
    let remote_handle = broker
        .worker
        .duplicate_display_handle(handle)
        .map_err(message)?;
    let mut resource = remote_handle.to_le_bytes().to_vec();
    resource.extend(allocation.to_le_bytes());
    resource.extend(frame[0].to_le_bytes());
    resource.extend(frame[1].to_le_bytes());
    require_ok(broker.exchange_with(Packet::request(Op::AttachDisplay, id, resource), deadline)?)?;
    Ok(())
}

pub(super) fn run(args: &[OsString]) -> Result<(), String> {
    let (page, check) = match args {
        [] => (Page::Motion, false),
        [option] if option == "--check" => (Page::Motion, true),
        [option] if option == "--expedition" => (Page::Expedition, false),
        [option] if option == "--wikipedia" => (Page::Wikipedia, false),
        [option] if option == "--wikipedia-full" => (Page::Desktop, false),
        [demo, option] if demo == "--expedition" && option == "--check" => (Page::Expedition, true),
        _ => {
            return Err("Expected --browser-window [--expedition] [--check], --wikipedia or --wikipedia-full".into());
        }
    };
    let title = match page {
        Page::Motion => "Галагерн — Движение карточки",
        Page::Expedition => "Галагерн — Осьминог",
        Page::Wikipedia => "Галагерн — Осьминоги · Википедия",
        Page::Desktop => "Галагерн — Википедия",
    };
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let messages = Box::new(WindowMessages {
        input: Cell::new(None),
        drag_strip: page != Page::Desktop,
    });
    let window = open_window(title, &messages)?;
    let (w, h) = client_extent(window.0).ok_or("Missing page window dimensions")?;
    let expedition = page == Page::Expedition;
    let desktop = page == Page::Desktop;
    let article = desktop || page == Page::Wikipedia;
    let frame = [w as u32, h as u32];
    let shared = Arc::new(Shared::new()?);
    let deadline = Deadline::navigate(shared.lifetime.clone());
    if check {
        let html = initial_document(&page, &deadline)?;
        let mut viewer = Viewer::open(window.0, html, frame, page, shared, &deadline)?;
        if expedition {
            expedition_smoke(&window, &messages.input, &mut viewer)?;
        } else {
            smoke(&window, &messages.input, &mut viewer)?;
        }
        return viewer.shutdown();
    }
    // The launcher may hide its console. The page itself is explicitly shown.
    unsafe {
        if SetWindowPos(
            window.0,
            ptr::null_mut(),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        ) == 0
        {
            return Err(last_error("show page window"));
        }
        SetForegroundWindow(window.0);
    }

    let done = Arc::new(Event::new().map_err(message)?);
    let notify = Arc::clone(&done);
    let render_shared = Arc::clone(&shared);
    let (send, receive) = mpsc::sync_channel(1);
    let hwnd = window.0 as usize;
    thread::Builder::new()
        .name("galagern-window-renderer".into())
        .spawn(move || {
            let result = run_renderer(hwnd as HWND, frame, page, &render_shared, deadline);
            let _ = send.send(result);
            let _ = notify.signal();
        })
        .map_err(message)?;
    let mut msg = MSG::default();
    let result = 'window: loop {
        while unsafe { PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) } != 0 {
            if msg.message == WM_QUIT {
                break 'window Ok(());
            }
            if msg.message == CAPTION_CHANGED
                && let Some(title) = shared.caption.lock().unwrap().take()
            {
                let title: Vec<_> = title.encode_utf16().chain([0]).collect();
                unsafe { SetWindowTextW(window.0, title.as_ptr()) };
            }
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if let Some(event) = messages.input.take() {
                shared.push(event, article, desktop);
            }
        }
        let handle = done.handle();
        let result = unsafe {
            MsgWaitForMultipleObjectsEx(1, &handle, INFINITE, QS_ALLINPUT, MWMO_INPUTAVAILABLE)
        };
        if result == WAIT_OBJECT_0 + 1 {
            continue;
        }
        if result == WAIT_OBJECT_0 {
            break receive
                .try_recv()
                .map_err(message)
                .and_then(|result| result);
        }
        break Err(last_error("wait for a page message"));
    };
    shared.close();
    drop(window);
    // The HWND is already closed. Give the worker job a bounded cleanup window.
    unsafe { WaitForSingleObject(done.handle(), 3500) };
    result
}

fn initial_document(page: &Page, deadline: &Deadline) -> Result<Vec<u8>, String> {
    match page {
        Page::Motion => Ok(MOTION.to_vec()),
        Page::Expedition => Ok(EXPEDITION.to_vec()),
        Page::Wikipedia => transport::fetch_display(
            &Request {
                id: 1,
                generation: 1,
                target: Target::WikiArticle,
            },
            deadline,
        ),
        Page::Desktop => wiki::fetch(
            &Request {
                id: 1,
                generation: 1,
                target: Target::WikiDesktop(wiki::OCTOPODS.into()),
            },
            deadline,
        ),
    }
}

fn run_renderer(
    hwnd: HWND,
    frame: [u32; 2],
    page: Page,
    shared: &Arc<Shared>,
    startup: Deadline,
) -> Result<(), String> {
    let html = initial_document(&page, &startup)?;
    let mut viewer = Viewer::open(hwnd, html, frame, page, Arc::clone(shared), &startup)?;
    viewer.wait_for_frame(&startup)?;
    let mut active = viewer.show_frame_with(&startup)?;
    let [w, h] = frame;
    println!("browser_window_ready width={w} height={h} output=cuda-d3d12-shared-buffer vsync=1");
    std::io::stdout().flush().map_err(message)?;

    let mut dirty = false;
    while !shared.lifetime.closed() {
        // Input (including Back) is processed before a signalled navigation.
        let mut handles = [shared.changed.handle(), ptr::null_mut(), ptr::null_mut()];
        let mut count = 1;
        let navigation = viewer.navigation_event();
        if let Some(event) = navigation {
            handles[count] = event;
            count += 1;
        }
        let frame_index = count;
        if active || dirty {
            handles[count] = viewer.presenter.frame_event();
            count += 1;
        }
        let ready = unsafe { WaitForMultipleObjects(count as u32, handles.as_ptr(), 0, INFINITE) };
        if shared.lifetime.closed() {
            break;
        }
        if ready == WAIT_OBJECT_0 {
            if let Some(work) = shared.pop() {
                let previous_scroll = viewer.scroll;
                if let Err(error) = viewer.input(work) {
                    if viewer.desktop.is_none() || shared.lifetime.closed() {
                        return Err(error);
                    }
                    eprintln!("Wikipedia renderer: {error}");
                    viewer.restore_desktop(previous_scroll)?;
                }
                dirty = true;
            }
        } else if navigation.is_some() && ready == WAIT_OBJECT_0 + 1 {
            if let Some(animated) = viewer.finish_navigation()? {
                active = animated;
                dirty = false;
            }
        } else if frame_index < count && ready == WAIT_OBJECT_0 + frame_index as u32 {
            let deadline = viewer.operation_deadline();
            if active {
                viewer.tick_with(viewer.timestamp(), &deadline)?;
            }
            active = match viewer.show_frame_with(&deadline) {
                Ok(active) => active,
                Err(error) if viewer.desktop.is_some() && !shared.lifetime.closed() => {
                    eprintln!("Wikipedia renderer: {error}");
                    viewer.restore_desktop(viewer.scroll)?;
                    viewer.show_frame()?
                }
                Err(error) => return Err(error),
            };
            dirty = false;
        } else {
            return Err(last_error("wait for renderer input or frame"));
        }
    }
    Ok(())
}

fn open_window(title: &str, messages: &WindowMessages) -> Result<Window, String> {
    let class: Vec<u16> = "YaeGalagernPage".encode_utf16().chain([0]).collect();
    let title: Vec<u16> = title.encode_utf16().chain([0]).collect();
    unsafe {
        let instance = GetModuleHandleW(ptr::null());
        if instance.is_null() {
            return Err(last_error("get page window module"));
        }
        let registration = WNDCLASSW {
            lpfnWndProc: Some(window_proc),
            hInstance: instance,
            hCursor: LoadCursorW(ptr::null_mut(), IDC_ARROW),
            lpszClassName: class.as_ptr(),
            ..Default::default()
        };
        if RegisterClassW(&registration) == 0 {
            return Err(last_error("register page window"));
        }
        let mut work = RECT::default();
        if SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0) == 0 {
            return Err(last_error("read the desktop work area"));
        }
        let screen_w = work.right - work.left;
        let screen_h = work.bottom - work.top;
        let scale = (f64::from(GetDpiForSystem().max(96)) / 96.0)
            .min(f64::from(screen_w) / WIDTH as f64)
            .min(f64::from(screen_h) / HEIGHT as f64)
            .min(f64::from(MAX_DISPLAY_EDGE) / WIDTH.max(HEIGHT) as f64);
        if scale <= 0.0 {
            return Err("The desktop work area is empty".into());
        }
        let w = (WIDTH as f64 * scale).round() as i32;
        let h = (HEIGHT as f64 * scale).round() as i32;
        let hwnd = CreateWindowExW(
            WS_EX_APPWINDOW,
            class.as_ptr(),
            title.as_ptr(),
            WS_POPUP | WS_SYSMENU,
            work.left + (screen_w - w) / 2,
            work.top + (screen_h - h) / 2,
            w,
            h,
            ptr::null_mut(),
            ptr::null_mut(),
            instance,
            (messages as *const WindowMessages).cast(),
        );
        if hwnd.is_null() {
            return Err(last_error("create page window"));
        }
        Ok(Window(hwnd))
    }
}

unsafe extern "system" fn window_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    unsafe {
        let state = (GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WindowMessages).as_ref();
        match msg {
            WM_NCCREATE => {
                let create = &*(lp as *const CREATESTRUCTW);
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, create.lpCreateParams as isize);
                DefWindowProcW(hwnd, msg, wp, lp)
            }
            WM_NCDESTROY => {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                DefWindowProcW(hwnd, msg, wp, lp)
            }
            WM_ERASEBKGND => 1,
            WM_PAINT => {
                let mut paint = PAINTSTRUCT::default();
                BeginPaint(hwnd, &mut paint);
                EndPaint(hwnd, &paint);
                0
            }
            WM_NCHITTEST => {
                let mut point = POINT {
                    x: low(lp),
                    y: high(lp),
                };
                ScreenToClient(hwnd, &mut point);
                if state.is_some_and(|state| state.drag_strip)
                    && matches!(page_point(hwnd, point.x, point.y), Some((_, 0..=32)))
                {
                    HTCAPTION as LRESULT
                } else {
                    DefWindowProcW(hwnd, msg, wp, lp)
                }
            }
            WM_LBUTTONUP => {
                if let (Some(state), Some((x, y))) = (state, page_point(hwnd, low(lp), high(lp))) {
                    state.input.set(Some(Input::Click(x, y)));
                }
                0
            }
            WM_MOUSEWHEEL => {
                if let Some(state) = state {
                    state.input.set(Some(Input::Scroll(-high(wp as isize))));
                }
                0
            }
            WM_KEYDOWN if wp == 0x1b => {
                DestroyWindow(hwnd);
                0
            }
            WM_KEYDOWN | WM_SYSKEYDOWN
                if (msg == WM_KEYDOWN && wp == 0x08)
                    || (msg == WM_SYSKEYDOWN && wp == 0x25 && (lp & (1 << 29)) != 0) =>
            {
                if let Some(state) = state {
                    state.input.set(Some(Input::Back));
                }
                0
            }
            WM_KEYDOWN if matches!(wp, 0x21..=0x24 | 0x26 | 0x28) => {
                let delta = match wp {
                    0x21 => -(HEIGHT as i32 - 60),
                    0x22 => HEIGHT as i32 - 60,
                    0x23 => i32::MAX,
                    0x24 => -i32::MAX,
                    0x26 => -72,
                    _ => 72,
                };
                if let Some(state) = state {
                    state.input.set(Some(Input::Scroll(delta)));
                }
                0
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }
}

fn low(value: LPARAM) -> i32 {
    i32::from(value as i16)
}

fn high(value: LPARAM) -> i32 {
    i32::from((value >> 16) as i16)
}

fn page_point(hwnd: HWND, x: i32, y: i32) -> Option<(u32, u32)> {
    let (w, h) = client_extent(hwnd)?;
    if !(0..w).contains(&x) || !(0..h).contains(&y) {
        return None;
    }
    Some((
        (x as usize * WIDTH / w as usize) as u32,
        (y as usize * HEIGHT / h as usize) as u32,
    ))
}

fn client_extent(hwnd: HWND) -> Option<(i32, i32)> {
    let mut rect = RECT::default();
    if unsafe { GetClientRect(hwnd, &mut rect) } != 0 && rect.right > 0 && rect.bottom > 0 {
        Some((rect.right, rect.bottom))
    } else {
        None
    }
}

fn smoke_click(
    window: &Window,
    signal: &Cell<Option<Input>>,
    viewer: &mut Viewer,
    x: i32,
    y: i32,
) -> Result<bool, String> {
    let (w, h) = client_extent(window.0).ok_or("Missing smoke test window dimensions")?;
    let x = w * x / WIDTH as i32;
    let y = h * y / HEIGHT as i32;
    unsafe {
        SendMessageW(window.0, WM_LBUTTONUP, 0, ((y as isize) << 16) | x as isize);
    }
    let Some(Input::Click(x, y)) = signal.take() else {
        return Err("The Windows click did not map to the page".into());
    };
    viewer.click(x, y)
}

fn smoke(window: &Window, signal: &Cell<Option<Input>>, viewer: &mut Viewer) -> Result<(), String> {
    if viewer.show_frame()? || viewer.presenter.check_pixel(100, 234)? != [38, 114, 107, 255] {
        return Err("Initial D3D12 frame differs from the Galagern page".into());
    }
    if !smoke_click(window, signal, viewer, 72, 319)? || !viewer.show_frame()? {
        return Err("The Windows click did not start the page animation".into());
    }
    viewer.tick(200)?;
    if !viewer.show_frame()? || viewer.presenter.check_pixel(100, 234)? != [222, 233, 228, 255] {
        return Err("The D3D12 frame did not reveal the vacated background".into());
    }
    viewer.tick(400)?;
    if viewer.show_frame()? || viewer.presenter.check_pixel(145, 234)? != [222, 233, 228, 255] {
        return Err("The D3D12 frame did not reach the final animation state".into());
    }
    println!("verified hwnd_click cuda_d3d12_transfer initial_mid_final_rgba");
    Ok(())
}

fn expedition_smoke(
    window: &Window,
    signal: &Cell<Option<Input>>,
    viewer: &mut Viewer,
) -> Result<(), String> {
    const PROBE: [u8; 4] = [217, 239, 156, 255];
    if viewer.show_frame()? || viewer.presenter.check_pixel(200, 257)? != PROBE {
        return Err("Expedition did not display the probe at the station".into());
    }
    if !smoke_click(window, signal, viewer, 200, 495)? || !viewer.show_frame()? {
        return Err("The Windows launch click did not start the expedition".into());
    }
    viewer.tick(240)?;
    if !viewer.show_frame()? || viewer.presenter.check_pixel(270, 257)? != PROBE {
        return Err("Expedition probe did not move to the middle of the route".into());
    }
    viewer.tick(480)?;
    if viewer.show_frame()? || viewer.presenter.check_pixel(340, 257)? != PROBE {
        return Err("Expedition probe did not finish its route".into());
    }
    if !smoke_click(window, signal, viewer, 650, 503)? || !viewer.show_frame()? {
        return Err("The Windows sonar click did not schedule an update".into());
    }
    viewer.tick(496)?;
    if viewer.show_frame()? || viewer.presenter.check_pixel(300, 218)? != [110, 168, 139, 255] {
        return Err("Expedition sonar update did not reach the shared frame".into());
    }
    println!("verified hwnd_click expedition_probe sonar_update cuda_d3d12_transfer");
    Ok(())
}

fn last_error(operation: &str) -> String {
    format!("{operation}: {}", std::io::Error::last_os_error())
}
