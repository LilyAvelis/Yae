use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

const SOURCE: &str = r#"
extern "C" __global__ void add_value(unsigned* value, unsigned delta) {
    *value += delta;
}
"#;

fn add_value(
    session: &Session<'_>,
    kernel: &Kernel<'_>,
    buffer: &Buffer<'_, u32>,
    mut delta: u32,
) -> Result<(), String> {
    let mut address = buffer.address();
    // The kernel receives two correctly typed arguments. Buffer::drop waits for queued work.
    let mut args = [
        ptr::from_mut(&mut address).cast(),
        ptr::from_mut(&mut delta).cast(),
    ];
    unsafe { session.launch(kernel, [1, 1, 1], [1, 1, 1], &mut args) }
}

#[test]
#[ignore = "requires an NVIDIA GPU and NVRTC"]
fn reuses_session_and_resident_buffer() -> Result<(), String> {
    let context = Context::open(0)?;
    let buffer = {
        let session = context.session(SOURCE)?;
        let kernel = session.kernel(c"add_value")?;
        let buffer = session.upload(&[7u32])?;
        for _ in 0..16 {
            session.timed(|| add_value(&session, &kernel, &buffer, 2))?;
        }
        assert_eq!(session.download(&buffer)?, [39]);
        add_value(&session, &kernel, &buffer, 1)?;
        buffer
    };

    let session = context.session(SOURCE)?;
    let kernel = session.kernel(c"add_value")?;
    assert_eq!(session.download(&buffer)?, [40]);
    add_value(&session, &kernel, &buffer, 2)?;
    assert_eq!(session.download(&buffer)?, [42]);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and NVRTC"]
fn rejects_foreign_resources_and_restores_current_context() -> Result<(), String> {
    let first = Context::open(0)?;
    let original = first.current()?;
    first.with_current(|| {
        let first_handle = first.current()?;
        let second = Context::open(0)?;
        assert_eq!(first.current()?, first_handle);
        let first_session = first.session(SOURCE)?;
        let second_session = second.session(SOURCE)?;
        let buffer = first_session.upload(&[1u32])?;
        let kernel = first_session.kernel(c"add_value")?;
        assert_eq!(
            second_session.write(&buffer, &[2]).unwrap_err(),
            "CUDA buffer belongs to another context"
        );
        assert_eq!(
            second_session.download(&buffer).unwrap_err(),
            "CUDA buffer belongs to another context"
        );
        let another_session = first.session(SOURCE)?;
        assert_eq!(
            add_value(&another_session, &kernel, &buffer, 1).unwrap_err(),
            "CUDA kernel belongs to another session"
        );

        let failed = second.with_current(|| Err::<(), _>("operation failed".into()));
        assert_eq!(failed.unwrap_err(), "operation failed");
        assert_eq!(first.current()?, first_handle);
        let unwind = catch_unwind(AssertUnwindSafe(|| {
            second.with_current(|| -> Result<(), String> {
                assert_ne!(second.current()?, first_handle);
                panic!("test unwind");
            })
        }));
        assert!(unwind.is_err());
        assert_eq!(first.current()?, first_handle);
        add_value(&first_session, &kernel, &buffer, 4)?;
        assert_eq!(first_session.download(&buffer)?, [5]);
        Ok(())
    })?;
    assert_eq!(first.current()?, original);
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and NVRTC"]
fn drops_buffer_with_work_queued() -> Result<(), String> {
    type GetRange = unsafe extern "system" fn(*mut DevicePtr, *mut usize, DevicePtr) -> c_int;

    let context = Context::open(0)?;
    let session = context.session(SOURCE)?;
    let kernel = session.kernel(c"add_value")?;
    let get_range = unsafe { symbol::<GetRange>(&context.library, b"cuMemGetAddressRange_v2\0")? };
    let buffer = session.upload(&[0u32])?;
    let address = buffer.address();
    let range_status = || {
        context.with_current(|| {
            let mut base = 0;
            let mut bytes = 0;
            // Query the address as a number. The driver never dereferences it on the host.
            Ok(unsafe { get_range(&mut base, &mut bytes, address) })
        })
    };
    check(range_status()?, "cuMemGetAddressRange_v2 (live buffer)")?;
    add_value(&session, &kernel, &buffer, 1)?;
    let other = Context::open(0)?;
    other.with_current(|| {
        let current = other.current()?;
        drop(buffer);
        assert_eq!(other.current()?, current);
        Ok(())
    })?;
    assert_ne!(range_status()?, 0, "the CUDA allocation is still live");
    Ok(())
}
#[test]
#[ignore = "requires an NVIDIA GPU and NVRTC"]
fn independent_streams_share_one_context() -> Result<(), String> {
    let context = Context::open(0)?;
    let first = context.session(SOURCE)?;
    let second = context.session(SOURCE)?;
    let a = first.upload(&[0u32])?;
    let b = second.upload(&[0u32])?;
    let ka = first.kernel(c"add_value")?;
    let kb = second.kernel(c"add_value")?;
    let mut samples = Vec::new();
    for sample in 0..8 {
        let start = Instant::now();
        for _ in 0..128 {
            add_value(&first, &ka, &a, 1)?;
            add_value(&second, &kb, &b, 2)?;
        }
        first.wait_stream()?;
        second.wait_stream()?;
        if sample != 0 {
            samples.push(start.elapsed().as_secs_f64() * 1000.);
        }
    }
    assert_eq!(first.download(&a)?, [1024]);
    assert_eq!(second.download(&b)?, [2048]);
    println!(
        "two streams in one context: 128 one-thread add launches per stream, host submission plus two stream waits, readback outside timer; one warm-up, seven ms samples {samples:?}"
    );
    Ok(())
}
