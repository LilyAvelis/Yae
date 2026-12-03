use super::*;

type Begin = unsafe extern "system" fn(Handle, c_uint) -> c_int;
type End = unsafe extern "system" fn(Handle, *mut Handle) -> c_int;
type Instantiate = unsafe extern "system" fn(*mut Handle, Handle, u64) -> c_int;
type Submit = unsafe extern "system" fn(Handle, Handle) -> c_int;

/// A CUDA graph executable tied to the session that owns its kernels and stream.
pub(crate) struct Graph<'s, 'ctx> {
    session: &'s Session<'ctx>,
    executable: Resource<'ctx>,
    submit: Submit,
}

impl<'ctx> Session<'ctx> {
    /// Capture a sequence of kernel launches for replay as a single submission.
    ///
    /// The caller must keep everything referenced by the captured kernels alive
    /// and valid for every replay. The closure may only enqueue capturable work.
    pub(crate) unsafe fn capture(
        &self,
        enqueue: impl FnOnce() -> Result<(), String>,
    ) -> Result<Graph<'_, 'ctx>, String> {
        let lib = self.driver();
        let begin = unsafe { *symbol::<Begin>(lib, b"cuStreamBeginCapture_v2\0")? };
        let end = unsafe { *symbol::<End>(lib, b"cuStreamEndCapture\0")? };
        let instantiate = unsafe { *symbol::<Instantiate>(lib, b"cuGraphInstantiateWithFlags\0")? };
        let destroy = unsafe { *symbol::<Destroy>(lib, b"cuGraphDestroy\0")? };
        let destroy_exec = unsafe { *symbol::<Destroy>(lib, b"cuGraphExecDestroy\0")? };
        let submit = unsafe { *symbol::<Submit>(lib, b"cuGraphLaunch\0")? };
        self.context.with_current(|| {
            let stream = self.stream();
            check(unsafe { begin(stream, 0) }, "cuStreamBeginCapture_v2")?;
            let enqueued = enqueue();
            let mut handle = ptr::null_mut();
            let ended = check(unsafe { end(stream, &mut handle) }, "cuStreamEndCapture");
            let graph = ended.map(|()| Resource {
                owner: self.context,
                handle,
                destroy,
                operation: "cuGraphDestroy",
            });
            enqueued?;
            let graph = graph?;
            let mut executable = ptr::null_mut();
            check(
                unsafe { instantiate(&mut executable, graph.handle, 0) },
                "cuGraphInstantiateWithFlags",
            )?;
            Ok(Graph {
                session: self,
                executable: Resource {
                    owner: self.context,
                    handle: executable,
                    destroy: destroy_exec,
                    operation: "cuGraphExecDestroy",
                },
                submit,
            })
        })
    }
}

impl Graph<'_, '_> {
    pub(crate) fn launch(&self) -> Result<(), String> {
        self.session.context.with_current(|| {
            check(
                unsafe { (self.submit)(self.executable.handle, self.session.stream()) },
                "cuGraphLaunch",
            )
        })
    }
}

impl Drop for Graph<'_, '_> {
    fn drop(&mut self) {
        let _ = self.session.wait_stream();
    }
}
#[cfg(test)]
impl Graph<'_, '_> {
    pub(super) fn replace_submit_for_test(&mut self, submit: Submit) {
        self.submit = submit;
    }
}
