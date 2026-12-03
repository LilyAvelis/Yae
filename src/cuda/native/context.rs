use super::*;

type GetCurrent = unsafe extern "system" fn(*mut Handle) -> c_int;
pub(super) type Destroy = unsafe extern "system" fn(Handle) -> c_int;

/// Owns a CUDA context. It can open sessions repeatedly on its host thread.
pub struct Context {
    pub(crate) library: Library,
    handle: Handle,
    destroy: Destroy,
    get_current: GetCurrent,
    push: Destroy,
    pop: GetCurrent,
}

impl Context {
    pub fn open(ordinal: c_int) -> Result<Self, String> {
        // Keep the library loaded for all copied function pointers and children.
        unsafe {
            let library: Library =
                WindowsLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)
                    .map_err(|error| format!("Could not load nvcuda.dll: {error}"))?
                    .into();
            let init =
                *symbol::<unsafe extern "system" fn(c_uint) -> c_int>(&library, b"cuInit\0")?;
            let device_get = *symbol::<unsafe extern "system" fn(*mut c_int, c_int) -> c_int>(
                &library,
                b"cuDeviceGet\0",
            )?;
            let create = *symbol::<unsafe extern "system" fn(*mut Handle, c_uint, c_int) -> c_int>(
                &library,
                b"cuCtxCreate_v2\0",
            )?;
            let destroy = *symbol::<Destroy>(&library, b"cuCtxDestroy_v2\0")?;
            let get_current = *symbol::<GetCurrent>(&library, b"cuCtxGetCurrent\0")?;
            let push = *symbol::<Destroy>(&library, b"cuCtxPushCurrent_v2\0")?;
            let pop = *symbol::<GetCurrent>(&library, b"cuCtxPopCurrent_v2\0")?;
            check(init(0), "cuInit")?;
            let mut device = 0;
            check(device_get(&mut device, ordinal), "cuDeviceGet")?;
            let mut handle = ptr::null_mut();
            check(create(&mut handle, 0, device), "cuCtxCreate_v2")?;
            let context = Self {
                library,
                handle,
                destroy,
                get_current,
                push,
                pop,
            };
            // cuCtxCreate makes the context current. Detach it before returning.
            context.pop_current()?;
            Ok(context)
        }
    }

    pub(crate) fn with_current<T>(
        &self,
        operation: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let mut guard = self.enter()?;
        let result = operation();
        match (result, guard.restore()) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(restore)) => {
                Err(format!("{error}\nRestoring CUDA context: {restore}"))
            }
        }
    }

    fn enter(&self) -> Result<Current<'_>, String> {
        let push = self.current()? != self.handle;
        if push {
            // Only this thread may use the context, and the handle remains owned.
            check(unsafe { (self.push)(self.handle) }, "cuCtxPushCurrent_v2")?;
        }
        Ok(Current {
            owner: self,
            pushed: push,
        })
    }

    pub(super) fn current(&self) -> Result<Handle, String> {
        let mut current = ptr::null_mut();
        check(
            unsafe { (self.get_current)(&mut current) },
            "cuCtxGetCurrent",
        )?;
        Ok(current)
    }

    fn pop_current(&self) -> Result<(), String> {
        let mut popped = ptr::null_mut();
        check(unsafe { (self.pop)(&mut popped) }, "cuCtxPopCurrent_v2")?;
        if popped != self.handle {
            return Err("CUDA context stack changed during the operation".into());
        }
        Ok(())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // A context may be destroyed while detached. All safe children borrow it.
        unsafe { (self.destroy)(self.handle) };
    }
}

struct Current<'a> {
    owner: &'a Context,
    pushed: bool,
}

impl Current<'_> {
    fn restore(&mut self) -> Result<(), String> {
        if std::mem::take(&mut self.pushed) {
            self.owner.pop_current()?;
        }
        Ok(())
    }
}

impl Drop for Current<'_> {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}
