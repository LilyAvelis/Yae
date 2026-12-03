use super::*;

// Reusable pinned slots are tied to a session and its stream. Only copying from
// a Rust slice is exposed: callers never hold a mutable alias of pinned memory.
type HostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> c_int;
type HostFree = unsafe extern "system" fn(*mut c_void) -> c_int;
type AsyncCopy = unsafe extern "system" fn(DevicePtr, *const c_void, usize, Handle) -> c_int;
type AsyncRead = unsafe extern "system" fn(*mut c_void, DevicePtr, usize, Handle) -> c_int;
type EventCreate = unsafe extern "system" fn(*mut Handle, c_uint) -> c_int;
type EventRecord = unsafe extern "system" fn(Handle, Handle) -> c_int;
type EventWait = unsafe extern "system" fn(Handle) -> c_int;

/// Host storage for synchronous, allocation-free device readback.
pub(crate) struct PinnedDownload<'s, 'ctx, T> {
    session: &'s Session<'ctx>,
    ptr: std::ptr::NonNull<T>,
    len: usize,
    free: HostFree,
    release: bool,
}

impl<'s, 'ctx, T: Word> PinnedDownload<'s, 'ctx, T> {
    pub(crate) fn new(session: &'s Session<'ctx>, len: usize) -> Result<Self, String> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .filter(|&bytes| bytes != 0 && bytes <= isize::MAX as usize)
            .ok_or("Invalid pinned download size")?;
        let alloc = unsafe { *symbol::<HostAlloc>(session.driver(), b"cuMemHostAlloc\0")? };
        let free = unsafe { *symbol::<HostFree>(session.driver(), b"cuMemFreeHost\0")? };
        session.context.with_current(|| {
            let mut address = ptr::null_mut();
            check(
                unsafe { alloc(&mut address, bytes, 0) },
                "cuMemHostAlloc (download)",
            )?;
            let ptr =
                std::ptr::NonNull::<T>::new(address.cast()).ok_or("Null pinned allocation")?;
            // The driver returns page-aligned storage. Zero is valid for every Word.
            unsafe { ptr.as_ptr().write_bytes(0, len) };
            Ok(Self {
                session,
                ptr,
                len,
                free,
                release: true,
            })
        })
    }

    pub(crate) fn read(&mut self, buffer: &Buffer<'_, T>) -> Result<&[T], String> {
        // download_into is synchronous; the host storage is initialized and
        // exclusively borrowed through this method for the duration of the copy.
        let target = unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) };
        self.session.download_into(buffer, target)?;
        Ok(target)
    }
}

impl<T> Drop for PinnedDownload<'_, '_, T> {
    fn drop(&mut self) {
        if !self.release {
            return;
        }
        let _ = self.session.context.with_current(|| {
            check(
                unsafe { (self.free)(self.ptr.as_ptr().cast()) },
                "cuMemFreeHost (download)",
            )
        });
    }
}

/// One graph submission copies in a command, executes it, and copies out its reply.
pub(crate) struct Exchange<'s, 'ctx, const INPUT: usize, const OUTPUT: usize> {
    // Drop waits for the graph before releasing either pinned endpoint.
    graph: super::graph::Graph<'s, 'ctx>,
    input: PinnedDownload<'s, 'ctx, u8>,
    reply: PinnedDownload<'s, 'ctx, u32>,
    _command: Buffer<'ctx, u8>,
    result: Buffer<'ctx, u32>,
    state: Buffer<'ctx, u32>,
    failed: bool,
}

impl<'s, 'ctx, const INPUT: usize, const OUTPUT: usize> Exchange<'s, 'ctx, INPUT, OUTPUT> {
    /// Additional resources referenced by the closure must outlive the exchange.
    /// The exchange owns its device endpoints and state across all replays.
    pub(crate) unsafe fn new(
        session: &'s Session<'ctx>,
        command: Buffer<'ctx, u8>,
        result: Buffer<'ctx, u32>,
        state: Buffer<'ctx, u32>,
        enqueue: impl FnOnce(u64, u64, u64) -> Result<(), String>,
    ) -> Result<Self, String> {
        session.verify_owner(&command)?;
        session.verify_owner(&result)?;
        session.verify_owner(&state)?;
        if command.len != INPUT || result.len < OUTPUT {
            return Err("Invalid CUDA command exchange size".into());
        }
        let input = PinnedDownload::<u8>::new(session, INPUT)?;
        let reply = PinnedDownload::<u32>::new(session, OUTPUT)?;
        let upload = unsafe { *symbol::<AsyncCopy>(session.driver(), b"cuMemcpyHtoDAsync_v2\0")? };
        let download =
            unsafe { *symbol::<AsyncRead>(session.driver(), b"cuMemcpyDtoHAsync_v2\0")? };
        // Both pinned allocations move into the returned owner after capture.
        let graph = unsafe {
            session.capture(|| {
                let stream = session.stream();
                check(
                    upload(command.address(), input.ptr.as_ptr().cast(), INPUT, stream),
                    "cuMemcpyHtoDAsync_v2 (command graph)",
                )?;
                enqueue(command.address(), result.address(), state.address())?;
                check(
                    download(
                        reply.ptr.as_ptr().cast(),
                        result.address(),
                        OUTPUT * size_of::<u32>(),
                        stream,
                    ),
                    "cuMemcpyDtoHAsync_v2 (command graph)",
                )
            })?
        };
        Ok(Self {
            graph,
            input,
            reply,
            _command: command,
            result,
            state,
            failed: false,
        })
    }

    pub(crate) fn result(&self) -> &Buffer<'ctx, u32> {
        &self.result
    }

    pub(crate) fn state(&self) -> &Buffer<'ctx, u32> {
        &self.state
    }

    pub(crate) fn submit(&mut self, packet: &[u8; INPUT]) -> Result<&[u32; OUTPUT], String> {
        if self.failed {
            return Err("CUDA command exchange failed on an earlier submission".into());
        }
        // A failed launch or wait must not permit mutation of either pinned
        // region on a later call.
        self.failed = true;
        unsafe { ptr::copy_nonoverlapping(packet.as_ptr(), self.input.ptr.as_ptr(), INPUT) };
        self.graph.launch()?;
        self.input.session.wait_stream()?;
        self.failed = false;
        Ok(unsafe { &*self.reply.ptr.as_ptr().cast::<[u32; OUTPUT]>() })
    }
}

impl<const INPUT: usize, const OUTPUT: usize> Drop for Exchange<'_, '_, INPUT, OUTPUT> {
    fn drop(&mut self) {
        // A failed submission may still own both endpoints through DMA.
        if self.failed && self.input.session.wait_stream().is_err() {
            self.input.release = false;
            self.reply.release = false;
        }
    }
}

#[derive(Clone, Copy)]
enum Pending {
    None,
    Recorded,
    Untracked,
}

struct Slot<'s, 'ctx> {
    session: &'s Session<'ctx>,
    ptr: *mut c_void,
    event: Handle,
    free: HostFree,
    destroy: Destroy,
    wait: EventWait,
    pending: Pending,
}
impl Slot<'_, '_> {
    fn wait(&mut self) -> Result<(), String> {
        match self.pending {
            Pending::None => Ok(()),
            Pending::Recorded => {
                let result = self.session.context.with_current(|| {
                    check(
                        unsafe { (self.wait)(self.event) },
                        "cuEventSynchronize (staging)",
                    )
                });
                if result.is_ok() {
                    self.pending = Pending::None;
                    return Ok(());
                }
                self.pending = Pending::Untracked;
                self.session.wait_stream()?;
                self.pending = Pending::None;
                result
            }
            Pending::Untracked => {
                self.session.wait_stream()?;
                self.pending = Pending::None;
                Ok(())
            }
        }
    }
}
impl Drop for Slot<'_, '_> {
    fn drop(&mut self) {
        // On an unavailable context or failed synchronization, leak rather than
        // free host storage that a DMA operation might still reference.
        if self.wait().is_err() && self.session.wait_stream().is_err() {
            return;
        }
        let _ = self.session.context.with_current(|| {
            let event = check(
                unsafe { (self.destroy)(self.event) },
                "cuEventDestroy (staging)",
            );
            let host = check(unsafe { (self.free)(self.ptr) }, "cuMemFreeHost (staging)");
            event.and(host)
        });
    }
}

/// Two independently reusable pinned upload buffers on one session stream.
/// Copies are queued in stream order; reusing a slot waits for its copy event.
pub struct Staging<'s, 'ctx> {
    session: &'s Session<'ctx>,
    slots: [Slot<'s, 'ctx>; 2],
    bytes: usize,
    copy: AsyncCopy,
    record: EventRecord,
    cursor: usize,
}
impl<'s, 'ctx> Staging<'s, 'ctx> {
    pub fn new(session: &'s Session<'ctx>, bytes: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Err("Pinned staging capacity must be nonzero".into());
        }
        let lib = session.driver();
        let alloc = unsafe { *symbol::<HostAlloc>(lib, b"cuMemHostAlloc\0")? };
        let free = unsafe { *symbol::<HostFree>(lib, b"cuMemFreeHost\0")? };
        let copy = unsafe { *symbol::<AsyncCopy>(lib, b"cuMemcpyHtoDAsync_v2\0")? };
        let create = unsafe { *symbol::<EventCreate>(lib, b"cuEventCreate\0")? };
        let record = unsafe { *symbol::<EventRecord>(lib, b"cuEventRecord\0")? };
        let wait = unsafe { *symbol::<EventWait>(lib, b"cuEventSynchronize\0")? };
        let destroy = unsafe { *symbol::<Destroy>(lib, b"cuEventDestroy_v2\0")? };
        let make = || {
            session.context.with_current(|| {
                let mut p = ptr::null_mut();
                check(unsafe { alloc(&mut p, bytes, 0) }, "cuMemHostAlloc")?;
                let mut event = ptr::null_mut();
                if let Err(e) = check(unsafe { create(&mut event, 2) }, "cuEventCreate (staging)") {
                    let _ = unsafe { free(p) };
                    return Err(e);
                }
                Ok(Slot {
                    session,
                    ptr: p,
                    event,
                    free,
                    destroy,
                    wait,
                    pending: Pending::None,
                })
            })
        };
        let first = make()?;
        let second = make()?;
        Ok(Self {
            session,
            slots: [first, second],
            bytes,
            copy,
            record,
            cursor: 0,
        })
    }
    pub fn write<T: Word>(&mut self, buffer: &Buffer<'_, T>, data: &[T]) -> Result<(), String> {
        self.enqueue_upload(buffer, data, true)
    }

    /// Queues a write from the start of a larger allocation, leaving its tail intact.
    pub(crate) fn write_prefix<T: Word>(
        &mut self,
        buffer: &Buffer<'_, T>,
        data: &[T],
    ) -> Result<(), String> {
        self.enqueue_upload(buffer, data, false)
    }

    fn enqueue_upload<T: Word>(
        &mut self,
        buffer: &Buffer<'_, T>,
        data: &[T],
        require_exact_length: bool,
    ) -> Result<(), String> {
        self.session.verify_owner(buffer)?;
        if require_exact_length && buffer.len != data.len() {
            return Err("CUDA upload length differs from device buffer".into());
        }
        if data.len() > buffer.len {
            return Err("CUDA upload exceeds device buffer".into());
        }
        let bytes = size_of_val(data);
        if bytes > self.bytes {
            return Err("CUDA upload exceeds pinned slot capacity".into());
        }
        if bytes == 0 {
            return Ok(());
        }
        let slot = &mut self.slots[self.cursor];
        slot.wait()?;
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), slot.ptr.cast::<u8>(), bytes);
        }
        self.session.context.with_current(|| {
            // A failing asynchronous call can report an earlier stream error;
            // conservatively retain the host slot until the stream is drained.
            slot.pending = Pending::Untracked;
            check(
                unsafe { (self.copy)(buffer.address, slot.ptr, bytes, self.session.stream.handle) },
                "cuMemcpyHtoDAsync_v2",
            )?;
            if let Err(e) = check(
                unsafe { (self.record)(slot.event, self.session.stream.handle) },
                "cuEventRecord (staging)",
            ) {
                if self.session.wait_stream().is_ok() {
                    slot.pending = Pending::None;
                }
                return Err(e);
            }
            slot.pending = Pending::Recorded;
            Ok(())
        })?;
        self.cursor ^= 1;
        Ok(())
    }
    pub fn finish(&mut self) -> Result<(), String> {
        for slot in &mut self.slots {
            slot.wait()?;
        }
        Ok(())
    }
}

const STRESS_SOURCE: &str = r#"
extern "C" __global__ void staging_check(const unsigned* input,unsigned* output,unsigned request) {
    if(threadIdx.x==0) { unsigned sum=0;for(unsigned i=0;i<32;++i)sum+=input[i];output[request]=sum; }
}
"#;

/// Runs 10,000 distinct requests and checks every returned checksum.
pub fn upload_experiment() -> Result<(), String> {
    const REQUESTS: usize = 10_000;
    const WORDS: usize = 32;
    println!(
        "H2D stress: 10,000 ordered requests of 32 u32 words per trial; one warm-up and seven alternating samples. Times include all writes, launches, synchronization and full checksum readback; CUDA context/module and allocations excluded."
    );
    with_gpu(STRESS_SOURCE, |session| {
        let kernel = session.kernel(c"staging_check")?;
        let input = session.allocate::<u32>(WORDS)?;
        let output = session.allocate::<u32>(REQUESTS)?;
        let mut staging = Staging::new(session, WORDS * size_of::<u32>())?;
        let mut expected = vec![0u32; REQUESTS];
        for (i, entry) in expected.iter_mut().enumerate() {
            *entry = (0..WORDS)
                .map(|j| (i as u32).wrapping_mul(31).wrapping_add(j as u32))
                .fold(0u32, u32::wrapping_add);
        }
        let mut run = |async_mode: bool| {
            let start = Instant::now();
            for request in 0..REQUESTS {
                let data: [u32; WORDS] = std::array::from_fn(|j| {
                    (request as u32).wrapping_mul(31).wrapping_add(j as u32)
                });
                if async_mode {
                    staging.write(&input, &data)?;
                } else {
                    session.write(&input, &data)?;
                }
                let (mut src, mut dst, mut number) =
                    (input.address(), output.address(), request as u32);
                let mut args = [
                    ptr::from_mut(&mut src).cast(),
                    ptr::from_mut(&mut dst).cast(),
                    ptr::from_mut(&mut number).cast(),
                ];
                unsafe {
                    session.launch(&kernel, [1, 1, 1], [1, 1, 1], &mut args)?;
                }
            }
            if async_mode {
                staging.finish()?;
            }
            session.wait_stream()?;
            let actual = session.download(&output)?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            if actual != expected {
                return Err(format!(
                    "{} staging request mismatch at {:?}",
                    if async_mode { "async" } else { "sync" },
                    actual.iter().zip(&expected).position(|(a, b)| a != b)
                ));
            }
            Ok::<_, String>(elapsed)
        };
        run(false)?;
        run(true)?;
        let mut timings = [[0.; 2]; 7];
        for (i, row) in timings.iter_mut().enumerate() {
            for variant in [i % 2, 1 - i % 2] {
                row[variant] = run(variant == 1)?;
            }
        }
        for (variant, name) in ["sync", "two-pinned-slots"].into_iter().enumerate() {
            let mut samples = timings.map(|row| row[variant]);
            samples.sort_by(f64::total_cmp);
            println!(
                "H2D stress mode={name} requests={REQUESTS} median_ms={:.3} min_ms={:.3} max_ms={:.3} parity=10000/10000 per trial",
                samples[3], samples[0], samples[6]
            );
        }
        Ok(())
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires NVIDIA CUDA and NVRTC"]
    fn failed_graph_submission_rejects_reuse() -> Result<(), String> {
        unsafe extern "system" fn fail(_: Handle, _: Handle) -> c_int {
            1
        }
        with_gpu(STRESS_SOURCE, |session| {
            let input = session.allocate::<u8>(8)?;
            let output = session.upload(&[0u32])?;
            let state = session.upload(&[0u32])?;
            // Capture only DMA between the two persistent endpoints.
            let mut exchange =
                unsafe { Exchange::<8, 1>::new(session, input, output, state, |_, _, _| Ok(()))? };
            assert_eq!(exchange.submit(&[1; 8])?, &[0]);
            exchange.graph.replace_submit_for_test(fail);
            assert!(
                exchange
                    .submit(&[2; 8])
                    .unwrap_err()
                    .contains("cuGraphLaunch")
            );
            assert!(
                exchange
                    .submit(&[3; 8])
                    .unwrap_err()
                    .contains("earlier submission")
            );
            Ok(())
        })
    }
}
