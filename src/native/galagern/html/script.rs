//! A scripted local document running in the browser's isolated worker.

mod document;
mod vm;

use super::{css, css_font::Resident, draw};
use crate::cuda::native::Session;
use document::{Document, Motion, valid_key};
use std::{cell::RefCell, rc::Rc};
use vm::{SharedDocument, Vm};

pub(in super::super) const MAX_TARGET_BYTES: usize = document::MAX_KEY_BYTES;
pub(in super::super) const MAX_TIMESTAMP: u32 = u32::MAX - 60_000;

struct Playback {
    motion: Motion,
    start_ms: u32,
}

impl Playback {
    fn install(&self, page: &css::Page<'_, '_>) -> Result<(), String> {
        let m = &self.motion;
        page.start_animation(
            &m.id,
            css::Animation {
                start_ms: self.start_ms,
                duration_ms: m.duration,
                offsets: [m.from_x, m.to_x],
                opacity: [m.from_opacity, m.to_opacity],
            },
        )
    }
}

pub(super) struct Page<'s, 'ctx> {
    frame: [u32; 2],
    vm: Option<Vm>,
    document: SharedDocument,
    session: &'s Session<'ctx>,
    font: &'s Resident<'ctx>,
    scene: css::Prepared,
    gpu: css::Page<'s, 'ctx>,
    layer: Option<String>,
    playback: Option<Playback>,
    pending_frame: bool,
    now: u32,
    scroll: u32,
    geometry_batches: u32,
    replacements: u32,
}

impl<'s, 'ctx> Page<'s, 'ctx> {
    pub fn open(
        session: &'s Session<'ctx>,
        font: &'s Resident<'ctx>,
        bytes: &[u8],
        frame: [u32; 2],
    ) -> Result<Option<Self>, String> {
        let Ok(document) = Document::parse(bytes) else {
            return Ok(None);
        };
        let Ok(scripts) = document.scripts() else {
            return Ok(None);
        };
        let Ok(hint) = document.initial_layer() else {
            return Ok(None);
        };
        let document = Rc::new(RefCell::new(document));
        let vm = Vm::new(&document)?;
        if vm.load(&scripts).is_err() {
            return Ok(None);
        }
        let Ok(pending_frame) = vm.needs_frame() else {
            return Ok(None);
        };
        let playback = document.borrow_mut().motion().map(|motion| Playback {
            motion,
            start_ms: 0,
        });
        let layer = playback.as_ref().map(|p| p.motion.id.clone()).or(hint);
        let Ok(scene) = css::Prepared::compile_dom(
            document.borrow().current(),
            &font.metrics,
            font.bytes,
            layer.as_deref(),
            frame,
        ) else {
            return Ok(None);
        };
        let gpu = css::Page::upload_mutable(session, font, &scene)?;
        if let Some(playback) = &playback {
            playback.install(&gpu)?;
        }
        gpu.render_at(0, 0)?;
        session.wait_stream()?;
        document.borrow_mut().commit();
        Ok(Some(Self {
            frame,
            vm: Some(vm),
            document,
            session,
            font,
            scene,
            gpu,
            layer,
            playback,
            pending_frame,
            now: 0,
            scroll: 0,
            geometry_batches: 0,
            replacements: 0,
        }))
    }

    pub fn click(&mut self, id: &str) -> Result<bool, String> {
        if !valid_key(id) {
            return Ok(false);
        }
        let handle = self.document.borrow().find_id(id);
        let (Some(vm), Some(handle)) = (&self.vm, handle) else {
            return Ok(false);
        };
        self.document.borrow_mut().begin();
        let result = vm.click(handle, self.now).and_then(|()| vm.needs_frame());
        self.finish_turn(result)
    }

    pub fn pointer(&mut self, x: u32, y: u32) -> Result<bool, String> {
        if x >= draw::WIDTH as u32 || y >= draw::HEIGHT as u32 {
            return Ok(false);
        }
        let target = self
            .gpu
            .hit_test(x as i32, y as i32, self.scroll, self.now)
            .map(str::to_owned);
        match target {
            Some(id) => self.click(&id),
            None => Ok(false),
        }
    }

    pub fn tick(&mut self, timestamp: u32) -> Result<bool, String> {
        if timestamp < self.now || timestamp > MAX_TIMESTAMP {
            return Ok(false);
        }
        self.now = timestamp;
        if self.pending_frame
            && let Some(vm) = &self.vm
        {
            self.document.borrow_mut().begin();
            let result = vm.frame(timestamp).and_then(|()| vm.needs_frame());
            return self.finish_turn(result);
        }
        // Declarative animations need no invocation of the JS VM per frame.
        self.render()?;
        Ok(true)
    }

    fn reject_turn(&mut self) -> Result<bool, String> {
        self.document.borrow_mut().begin();
        self.pending_frame = false;
        self.vm = None;
        Ok(false)
    }

    fn finish_turn(&mut self, result: Result<bool, String>) -> Result<bool, String> {
        let Ok(pending_frame) = result else {
            return self.reject_turn();
        };
        let playback = self.document.borrow_mut().motion().map(|motion| Playback {
            motion,
            start_ms: self.now,
        });
        let changed = self.document.borrow().changed();
        let layer = playback
            .as_ref()
            .map(|p| p.motion.id.as_str())
            .or(self.layer.as_deref());
        let rebuild = changed || layer != self.layer.as_deref();
        if rebuild {
            let prepared = css::Prepared::compile_dom(
                self.document.borrow().current(),
                &self.font.metrics,
                self.font.bytes,
                layer,
                self.frame,
            );
            let Ok(prepared) = prepared else {
                return self.reject_turn();
            };
            if !self.gpu.patch_static(&self.scene, &prepared)? {
                let replacement = css::Page::upload_mutable(self.session, self.font, &prepared)?;
                if let Some(state) = playback.as_ref().or(self.playback.as_ref()) {
                    state.install(&replacement)?;
                }
                self.gpu = replacement;
                self.replacements = self.replacements.saturating_add(1);
            }
            self.layer = layer.map(str::to_owned);
            self.scene = prepared;
        } else if let Some(state) = &playback {
            state.install(&self.gpu)?;
        }
        if let Some(playback) = playback {
            self.playback = Some(playback);
        }
        if changed {
            self.geometry_batches = self.geometry_batches.saturating_add(1);
        }
        self.pending_frame = pending_frame;
        self.document.borrow_mut().commit();
        self.render()?;
        Ok(true)
    }

    fn render(&self) -> Result<(), String> {
        self.gpu.render_at(self.scroll, self.now)?;
        self.session.wait_stream()
    }

    pub fn scroll(&mut self, offset: u32) -> Result<(), String> {
        self.scroll = offset;
        self.render()
    }

    pub fn pixels(&self) -> Result<Vec<u32>, String> {
        self.gpu.pixels()
    }

    pub fn present(
        &self,
        surface: &crate::cuda::native::display::Surface<'_>,
    ) -> Result<bool, String> {
        surface.copy_frame(self.session, self.gpu.surface()?)?;
        Ok(self.pending_frame
            || self
                .playback
                .as_ref()
                .is_some_and(|p| self.now.saturating_sub(p.start_ms) < p.motion.duration))
    }

    pub fn css_info(&self) -> [u32; 4] {
        self.gpu.info()
    }

    pub fn info(&self) -> [u32; 8] {
        let (ranges, bytes) = self.gpu.last_patch();
        [
            self.now,
            u32::from(self.pending_frame),
            u32::from(self.vm.is_some()),
            self.geometry_batches,
            ranges as u32,
            bytes as u32,
            self.replacements,
            self.document.borrow().element_count() as u32,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::css_font::Atlas;
    use super::*;
    use crate::{cuda::native::Context, native::galagern::os};

    #[test]
    #[ignore = "requires CUDA, used for the scripted GPU transfer trace"]
    fn js_motion_runtime_keeps_frames_resident() {
        let context = Context::open(0).unwrap();
        let (session, _) = os::html_module(&context).unwrap();
        let packet = Atlas::windows().unwrap().encode();
        let atlas = Resident::load(&session, &packet).unwrap();
        let html = include_bytes!("../../../../demos/galagern-html/fixtures/js-motion.html");
        let frame = [draw::WIDTH as u32, draw::HEIGHT as u32];
        let mut page = Page::open(&session, &atlas, html, frame).unwrap().unwrap();
        assert!(page.pointer(72, 319).unwrap());
        for i in 1..=64 {
            assert!(page.tick(i * 6).unwrap());
        }
        assert_eq!(page.info()[1..7], [0, 1, 0, 0, 0, 0]);
        assert_eq!(page.pixels().unwrap().len(), draw::WIDTH * draw::HEIGHT);
    }
}
