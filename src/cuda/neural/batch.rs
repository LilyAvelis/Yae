use super::*;
use crate::cuda::native::{Session, with_gpu};
use std::time::Instant;

const SIZES: [usize; 3] = [512, 256, 64];
const SOURCE: &str = include_str!("../../../neuron-batch.cu");
type Gemm = unsafe extern "system" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    *const f32,
    c_int,
    *const f32,
    *mut f32,
    c_int,
) -> c_int;
struct Blas {
    handle: Handle,
    destroy: unsafe extern "system" fn(Handle) -> c_int,
    gemm: Gemm,
    _lib: Library,
}
impl Blas {
    fn new(g: &Session<'_>) -> Result<Self, String> {
        let bin = toolkit()?.join("bin");
        let path = [bin.join("x64/cublas64_13.dll"), bin.join("cublas64_13.dll")]
            .into_iter()
            .find(|p| p.is_file())
            .ok_or("cuBLAS 13 not found")?;
        let path = std::path::absolute(path).map_err(|e| e.to_string())?;
        let lib: Library = unsafe {
            WindowsLibrary::load_with_flags(
                &path,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        }
        .map_err(|e| e.to_string())?
        .into();
        unsafe {
            let create = *symbol::<unsafe extern "system" fn(*mut Handle) -> c_int>(
                &lib,
                b"cublasCreate_v2\0",
            )?;
            let destroy =
                *symbol::<unsafe extern "system" fn(Handle) -> c_int>(&lib, b"cublasDestroy_v2\0")?;
            let set_stream = *symbol::<unsafe extern "system" fn(Handle, Handle) -> c_int>(
                &lib,
                b"cublasSetStream_v2\0",
            )?;
            let gemm = *symbol::<Gemm>(&lib, b"cublasSgemm_v2\0")?;
            let mut handle = ptr::null_mut();
            check(create(&mut handle), "cublasCreate_v2")?;
            if let Err(e) = check(set_stream(handle, g.stream()), "cublasSetStream_v2") {
                let _ = destroy(handle);
                return Err(e);
            }
            Ok(Self {
                handle,
                destroy,
                gemm,
                _lib: lib,
            })
        }
    }
}
impl Drop for Blas {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.handle);
        }
    }
}
fn pointer(address: u64) -> *mut f32 {
    address as usize as *mut f32
}
fn arg<T>(v: &mut T) -> *mut c_void {
    ptr::from_mut(v).cast()
}
fn median(mut x: [f64; 5]) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    x[2]
}
fn cpu(weights: &[Vec<f32>], input: &[f32], batch: usize) -> Vec<f32> {
    let mut x = input.to_vec();
    for (layer, pair) in weights.iter().zip(SIZES.windows(2)) {
        let (src, dst) = (pair[0], pair[1]);
        let mut y = vec![0.; batch * dst];
        for sample in 0..batch {
            for i in 0..src {
                let a = x[sample * src + i];
                for j in 0..dst {
                    y[sample * dst + j] += a * layer[i * dst + j];
                }
            }
        }
        for v in &mut y {
            *v = v.max(0.);
        }
        x = y;
    }
    x
}
pub fn batch_comparison() -> Result<(), String> {
    let weights: Vec<Vec<f32>> = SIZES
        .windows(2)
        .enumerate()
        .map(|(layer, pair)| {
            (0..pair[0] * pair[1])
                .map(|i| (((i * 7 + layer * 3 + i / 19) % 3) as i32 - 1) as f32)
                .collect()
        })
        .collect();
    println!(
        "Neural batch 512→256→64, dense source-major atlas, ReLU each layer, FP32; integer inputs/weights keep every intermediate exactly representable. One network shared across each batch. 1 warmup + median 5. GPU device event, resident+full output, and H2D inputs+full output; excludes plan/weights/context creation."
    );
    with_gpu(SOURCE, |g| {
        let blas = Blas::new(g)?;
        let atlas_kernel = g.kernel(c"atlas_batch")?;
        let relu = g.kernel(c"batch_relu")?;
        let mut dense = Vec::new();
        let mut atlas = Vec::new();
        let mut strides = Vec::new();
        for (layer, pair) in weights.iter().zip(SIZES.windows(2)) {
            let side =
                (pair[1] + 1).isqrt() + usize::from((pair[1] + 1).isqrt().pow(2) < pair[1] + 1);
            let stride = side * side;
            let mut padded = vec![0f32; pair[0] * stride];
            for i in 0..pair[0] {
                padded[i * stride + 1..i * stride + 1 + pair[1]]
                    .copy_from_slice(&layer[i * pair[1]..(i + 1) * pair[1]]);
            }
            dense.push(g.upload(layer)?);
            atlas.push(g.upload(&padded)?);
            strides.push(stride as u32);
        }
        for batch in [1usize, 8, 32, 128] {
            let inputs: Vec<f32> = (0..batch * SIZES[0])
                .map(|i| ((i * 13 + i / 11) % 3) as f32)
                .collect();
            let expected = cpu(&weights, &inputs, batch);
            let mut cpu_times = [0.; 5];
            for t in &mut cpu_times {
                let start = Instant::now();
                let result = cpu(&weights, &inputs, batch);
                *t = start.elapsed().as_secs_f64() * 1000.;
                if result != expected {
                    return Err("CPU neural repeat mismatch".into());
                }
            }
            let cpu_ms = median(cpu_times);
            let input = g.upload(&inputs)?;
            let a = g.allocate::<f32>(batch * SIZES[1])?;
            let b = g.allocate::<f32>(batch * SIZES[2])?;
            let submit = |tiled: bool| -> Result<(), String> {
                let mut current = input.address();
                for (i, pair) in SIZES.windows(2).enumerate() {
                    let mut out = if i == 0 { a.address() } else { b.address() };
                    let (mut src, mut dst, mut count, mut batch_arg) = (
                        pair[0] as u32,
                        pair[1] as u32,
                        (pair[1] * batch) as u32,
                        batch as u32,
                    );
                    if tiled {
                        let (mut w, mut input_ptr, mut stride) =
                            (atlas[i].address(), current, strides[i]);
                        let mut args = [
                            arg(&mut w),
                            arg(&mut input_ptr),
                            arg(&mut out),
                            arg(&mut src),
                            arg(&mut dst),
                            arg(&mut stride),
                            arg(&mut batch_arg),
                        ];
                        unsafe {
                            g.launch(
                                &atlas_kernel,
                                [count.div_ceil(256), 1, 1],
                                [256, 1, 1],
                                &mut args,
                            )?;
                        }
                    } else {
                        let alpha = 1f32;
                        let beta = 0f32;
                        check(
                            unsafe {
                                (blas.gemm)(
                                    blas.handle,
                                    0,
                                    0,
                                    dst as i32,
                                    batch as i32,
                                    src as i32,
                                    &alpha,
                                    pointer(dense[i].address()),
                                    dst as i32,
                                    pointer(current),
                                    src as i32,
                                    &beta,
                                    pointer(out),
                                    dst as i32,
                                )
                            },
                            "cublasSgemm_v2",
                        )?;
                        let mut args = [arg(&mut out), arg(&mut count)];
                        unsafe {
                            g.launch(&relu, [count.div_ceil(256), 1, 1], [256, 1, 1], &mut args)?;
                        }
                    }
                    current = out;
                }
                Ok(())
            };
            for tiled in [true, false] {
                let verify = |actual: Vec<f32>| -> Result<(), String> {
                    if actual != expected {
                        let i = actual.iter().zip(&expected).position(|(x, y)| x != y);
                        return Err(format!("neural batch mismatch at {i:?}"));
                    }
                    Ok(())
                };
                submit(tiled)?;
                g.sync()?;
                verify(g.download(&b)?)?;
                let (mut device, mut returning, mut exchange) = ([0.; 5], [0.; 5], [0.; 5]);
                for i in 0..5 {
                    device[i] = g.timed(|| submit(tiled))?.1;
                    verify(g.download(&b)?)?;
                    let start = Instant::now();
                    submit(tiled)?;
                    g.sync()?;
                    let actual = g.download(&b)?;
                    returning[i] = start.elapsed().as_secs_f64() * 1000.;
                    verify(actual)?;
                    let start = Instant::now();
                    g.write(&input, &inputs)?;
                    submit(tiled)?;
                    g.sync()?;
                    let actual = g.download(&b)?;
                    exchange[i] = start.elapsed().as_secs_f64() * 1000.;
                    verify(actual)?;
                }
                let d = median(device);
                let r = median(returning);
                let e = median(exchange);
                println!(
                    "neural batch={batch} method={} CPU_single_sample_equivalent={:.4}ms CPU_batch={cpu_ms:.4}ms GPU_device={d:.4}ms resident_return={r:.4}ms input_return={e:.4}ms throughput={:.1} samples/s parity=exact",
                    if tiled {
                        "shared-atlas"
                    } else {
                        "cublas-sgemm"
                    },
                    cpu_ms / batch as f64,
                    batch as f64 * 1000. / e
                );
            }
        }
        Ok(())
    })
}
