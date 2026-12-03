use super::document::Document;
use rquickjs::{Context, Ctx, Error, Function, Object, Persistent, Runtime, qjs};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

const INITIAL_BUDGET: Duration = Duration::from_millis(80);
const TURN_BUDGET: Duration = Duration::from_millis(20);
const JS_HEAP_BYTES: usize = 16 * 1024 * 1024;
const JS_STACK_BYTES: usize = 256 * 1024;
const MAX_JOBS_PER_TURN: usize = 128;
const JS_HOST: &str = include_str!("host.js");

pub(super) type SharedDocument = Rc<RefCell<Document>>;

struct Budget {
    epoch: Instant,
    deadline: AtomicU64,
}

impl Budget {
    fn now(&self) -> u64 {
        self.epoch.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
    }

    fn expired(&self) -> bool {
        self.now() >= self.deadline.load(Ordering::Relaxed)
    }
}

pub(super) struct Vm {
    // Persistent JS handles are dropped before their owning context/runtime.
    browser: Persistent<Object<'static>>,
    context: Context,
    runtime: Runtime,
    budget: Arc<Budget>,
}

impl Vm {
    pub fn new(document: &SharedDocument) -> Result<Self, String> {
        let runtime = Runtime::new().map_err(message)?;
        runtime.set_memory_limit(JS_HEAP_BYTES);
        runtime.set_max_stack_size(JS_STACK_BYTES);
        let budget = Arc::new(Budget {
            epoch: Instant::now(),
            deadline: AtomicU64::new(u64::MAX),
        });
        let interrupt = Arc::clone(&budget);
        runtime.set_interrupt_handler(Some(Box::new(move || interrupt.expired())));
        let context = Context::full(&runtime).map_err(message)?;
        let browser = context
            .with(|ctx| -> rquickjs::Result<_> {
                let bootstrap: Function = ctx.eval(JS_HOST)?;
                let browser: Object = bootstrap.call((bindings(&ctx, document)?,))?;
                Ok(Persistent::save(&ctx, browser))
            })
            .map_err(message)?;
        Ok(Self {
            browser,
            context,
            runtime,
            budget,
        })
    }

    pub fn load(&self, scripts: &[String]) -> Result<(), String> {
        self.turn(INITIAL_BUDGET, || {
            self.context.with(|ctx| {
                for script in scripts {
                    let result = ctx.eval::<(), _>(script.as_bytes());
                    if result.is_err() {
                        drop(ctx.catch());
                    }
                    result?;
                }
                Ok(())
            })
        })
    }

    pub fn click(&self, handle: u32, timestamp: u32) -> Result<(), String> {
        self.turn(TURN_BUDGET, || {
            self.context.with(|ctx| {
                let controller = self.browser.clone().restore(&ctx)?;
                let click: Function = controller.get("click")?;
                let result = click.call((handle, timestamp));
                if result.is_err() {
                    drop(ctx.catch());
                }
                result
            })
        })
    }

    pub fn frame(&self, timestamp: u32) -> Result<(), String> {
        self.turn(TURN_BUDGET, || {
            self.context.with(|ctx| {
                let controller = self.browser.clone().restore(&ctx)?;
                let frame: Function = controller.get("frame")?;
                let result = frame.call((timestamp,));
                if result.is_err() {
                    drop(ctx.catch());
                }
                result
            })
        })
    }

    pub fn needs_frame(&self) -> Result<bool, String> {
        self.turn(TURN_BUDGET, || {
            self.context.with(|ctx| {
                let controller = self.browser.clone().restore(&ctx)?;
                let needs_frame: Function = controller.get("needsFrame")?;
                needs_frame.call(())
            })
        })
    }

    fn turn<T>(
        &self,
        limit: Duration,
        action: impl FnOnce() -> rquickjs::Result<T>,
    ) -> Result<T, String> {
        let until = self.budget.now().saturating_add(limit.as_micros() as u64);
        self.budget.deadline.store(until, Ordering::Relaxed);
        let result = action()
            .map_err(message)
            .and_then(|value| self.drain_jobs().map(|()| value));
        let expired = self.budget.expired();
        self.budget.deadline.store(u64::MAX, Ordering::Relaxed);
        if expired {
            Err("JavaScript turn exceeded its time budget".into())
        } else {
            result
        }
    }

    fn drain_jobs(&self) -> Result<(), String> {
        self.context.with(|ctx| -> Result<(), String> {
            // rquickjs exposes an unbounded drain. Step the same runtime
            // under its context lock so both the count and time are bounded.
            let raw = ctx.as_raw().as_ptr();
            let runtime = unsafe { qjs::JS_GetRuntime(raw) };
            for _ in 0..MAX_JOBS_PER_TURN {
                if self.budget.expired() {
                    break;
                }
                let mut job_context = std::ptr::null_mut();
                let result = unsafe { qjs::JS_ExecutePendingJob(runtime, &mut job_context) };
                if result == 0 {
                    return Ok(());
                }
                if result < 0 {
                    if job_context == raw {
                        drop(ctx.catch());
                    }
                    return Err("A JavaScript microtask failed".into());
                }
            }
            Ok(())
        })?;
        if self.runtime.is_job_pending() {
            return Err("JavaScript microtask budget exceeded".into());
        }
        Ok(())
    }
}

fn message(error: Error) -> String {
    format!("JavaScript: {error}")
}

fn host<T>(
    doc: &SharedDocument,
    action: impl FnOnce(&mut Document) -> Result<T, String>,
) -> rquickjs::Result<T> {
    let mut doc = doc
        .try_borrow_mut()
        .map_err(|_| Error::new_from_js_message("script", "DOM", "DOM is already borrowed"))?;
    doc.host_call()
        .and_then(|()| action(&mut doc))
        .map_err(|error| Error::new_from_js_message("script", "DOM", error))
}

fn bindings<'js>(ctx: &Ctx<'js>, doc: &SharedDocument) -> rquickjs::Result<Object<'js>> {
    let result = Object::new(ctx.clone())?;
    let state = doc.clone();
    result.set(
        "findId",
        Function::new(ctx.clone(), move |id: String| {
            host(&state, |doc| Ok(doc.find_id(&id)))
        })?,
    )?;
    let state = doc.clone();
    result.set(
        "query",
        Function::new(ctx.clone(), move |selector: String| {
            host(&state, |doc| doc.query(&selector))
        })?,
    )?;
    let state = doc.clone();
    result.set(
        "text",
        Function::new(ctx.clone(), move |handle: u32| {
            host(&state, |doc| doc.read_text(handle))
        })?,
    )?;
    let state = doc.clone();
    result.set(
        "setText",
        Function::new(ctx.clone(), move |handle: u32, text: String| {
            host(&state, |doc| doc.set_text(handle, &text))
        })?,
    )?;
    let state = doc.clone();
    result.set(
        "klass",
        Function::new(
            ctx.clone(),
            move |handle: u32, token: String, action: String| {
                host(&state, |doc| doc.class(handle, &token, &action))
            },
        )?,
    )?;
    let state = doc.clone();
    result.set(
        "style",
        Function::new(
            ctx.clone(),
            move |handle: u32, name: String, value: String| {
                host(&state, |doc| doc.style(handle, &name, &value))
            },
        )?,
    )?;
    let state = doc.clone();
    result.set(
        "animate",
        Function::new(
            ctx.clone(),
            move |handle: u32, duration: u32, x0: i32, x1: i32, a0: f32, a1: f32| {
                host(&state, |doc| {
                    doc.animate(handle, (duration, x0, x1, a0, a1))
                })
            },
        )?,
    )?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn js_vm_orders_click_microtasks_and_frame_callbacks() {
        let document = Rc::new(RefCell::new(
            Document::parse(b"<button id='click'>Go</button><p id='text'>0</p>").unwrap(),
        ));
        let vm = Vm::new(&document).unwrap();
        vm.load(&[r#"
            const text = document.querySelector('#text');
            document.getElementById('click').addEventListener('click', () => {
                const cancelled = requestAnimationFrame(() => { throw new Error('cancel'); });
                cancelAnimationFrame(cancelled);
                Promise.resolve().then(() => { text.textContent = 'ready'; });
                requestAnimationFrame(t => {
                    if (text.textContent !== 'ready') throw new Error('order');
                    text.textContent = String(t);
                    requestAnimationFrame(t => {
                        text.classList.add('done');
                        text.textContent += ':' + t;
                    });
                });
            });
        "#
        .into()])
            .unwrap();
        let click = document.borrow().find_id("click").unwrap();
        let text = document.borrow().find_id("text").unwrap();
        vm.click(click, 3).unwrap();
        assert_eq!(document.borrow().read_text(text).unwrap(), "ready");
        document.borrow_mut().commit();
        document.borrow_mut().begin();
        vm.frame(7).unwrap();
        assert!(vm.needs_frame().unwrap());
        assert_eq!(document.borrow().read_text(text).unwrap(), "7");
        document.borrow_mut().commit();
        document.borrow_mut().begin();
        vm.frame(11).unwrap();
        assert!(!vm.needs_frame().unwrap());
        assert_eq!(document.borrow().query(".done").unwrap(), Some(text));
        assert_eq!(document.borrow().read_text(text).unwrap(), "7:11");
    }

    #[test]
    fn js_vm_interrupts_long_turns_and_limits_capabilities() {
        let document = Rc::new(RefCell::new(Document::parse(b"<p>local</p>").unwrap()));
        let vm = Vm::new(&document).unwrap();
        vm.load(&[r#"
            if ([typeof fetch, typeof require, typeof process, typeof Atomics, typeof SharedArrayBuffer]
                .some(value => value !== "undefined")) throw new Error("host capabilities");
        "#.into()]).unwrap();
        let long = vm.load(&["let x=0; for(let i=0;i<1000000000;i++) x+=Math.sin(i);".into()]);
        assert!(long.unwrap_err().contains("time budget"));
    }
}
