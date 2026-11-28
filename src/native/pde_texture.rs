use super::KernelArg;
use super::{Session, TAU, as_f64, bilinear, error, max_abs, vector_error, vector_norm};
use libloading::{Library, Symbol};
use std::ffi::c_void;
use std::time::Instant;

// CUDA_RESOURCE_DESC_v1::res is a union with 128-byte reserved storage.
#[repr(C)]
#[derive(Clone, Copy)]
struct Pitch2d {
    device: u64,
    format: i32,
    channels: u32,
    width: usize,
    height: usize,
    pitch: usize,
}
#[repr(C)]
union Resource {
    pitched: Pitch2d,
    reserved: [i32; 32],
}
#[repr(C)]
struct ResourceDesc {
    kind: i32,
    resource: Resource,
    flags: u32,
}
#[repr(C)]
struct TextureDesc {
    address_mode: [i32; 3],
    filter_mode: i32,
    flags: u32,
    max_anisotropy: u32,
    mipmap_filter: i32,
    mipmap_bias: f32,
    mipmap_min: f32,
    mipmap_max: f32,
    border_color: [f32; 4],
    reserved: [i32; 12],
}
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Pitch2d>() == 40);
    assert!(offset_of!(Pitch2d, format) == 8);
    assert!(offset_of!(Pitch2d, width) == 16);
    assert!(offset_of!(Pitch2d, pitch) == 32);
    assert!(size_of::<ResourceDesc>() == 144);
    assert!(align_of::<ResourceDesc>() == 8);
    assert!(offset_of!(ResourceDesc, resource) == 8);
    assert!(offset_of!(ResourceDesc, flags) == 136);
    assert!(size_of::<TextureDesc>() == 104);
    assert!(offset_of!(TextureDesc, flags) == 16);
    assert!(offset_of!(TextureDesc, border_color) == 40);
    assert!(offset_of!(TextureDesc, reserved) == 56);
};

type Allocate = unsafe extern "system" fn(*mut u64, *mut usize, usize, usize, u32) -> i32;
type Free = unsafe extern "system" fn(u64) -> i32;
type Write = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
type Create = unsafe extern "system" fn(
    *mut u64,
    *const ResourceDesc,
    *const TextureDesc,
    *const c_void,
) -> i32;
type Destroy = unsafe extern "system" fn(u64) -> i32;

struct TextureApi<'a> {
    allocate: Symbol<'a, Allocate>,
    free: Symbol<'a, Free>,
    write: Symbol<'a, Write>,
    create: Symbol<'a, Create>,
    destroy: Symbol<'a, Destroy>,
}

struct PitchedField<'a> {
    address: u64,
    pitch: usize,
    free: &'a Symbol<'a, Free>,
}

impl Drop for PitchedField<'_> {
    fn drop(&mut self) {
        // The allocation belongs to the active CUDA context.
        unsafe { (self.free)(self.address) };
    }
}

struct Texture<'a> {
    handle: u64,
    destroy: &'a Symbol<'a, Destroy>,
    _field: &'a PitchedField<'a>,
}

impl Drop for Texture<'_> {
    fn drop(&mut self) {
        // The session is still active and the bound field outlives the object.
        unsafe { (self.destroy)(self.handle) };
    }
}

fn check(code: i32, operation: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{operation} CUDA error {code}"))
    }
}

impl<'a> TextureApi<'a> {
    fn load(cuda: &'a Library) -> Result<Self, String> {
        // These signatures mirror the CUDA Driver header on Win64.
        let symbols = unsafe {
            (|| {
                Ok::<_, libloading::Error>(Self {
                    allocate: cuda.get(b"cuMemAllocPitch_v2\0")?,
                    free: cuda.get(b"cuMemFree_v2\0")?,
                    write: cuda.get(b"cuMemcpyHtoD_v2\0")?,
                    create: cuda.get(b"cuTexObjectCreate\0")?,
                    destroy: cuda.get(b"cuTexObjectDestroy\0")?,
                })
            })()
        };
        symbols.map_err(|error| format!("CUDA texture API: {error}"))
    }

    fn upload(&self, n: usize, data: &[f32]) -> Result<PitchedField<'_>, String> {
        let mut address = 0;
        let mut pitch = 0;
        let width = n * size_of::<f32>();
        // cuMemAllocPitch supplies the texture-aligned address and row pitch.
        check(
            unsafe { (self.allocate)(&mut address, &mut pitch, width, n, 4) },
            "cuMemAllocPitch",
        )?;
        let field = PitchedField {
            address,
            pitch,
            free: &self.free,
        };
        let columns = pitch / size_of::<f32>();
        let mut padded = vec![0.0f32; columns * n];
        for (row, source) in padded.chunks_exact_mut(columns).zip(data.chunks_exact(n)) {
            row[..n].copy_from_slice(source);
        }
        check(
            unsafe {
                (self.write)(
                    address,
                    padded.as_ptr().cast(),
                    size_of_val(padded.as_slice()),
                )
            },
            "cuMemcpyHtoD pitched",
        )?;
        Ok(field)
    }

    fn bind<'b>(&'b self, field: &'b PitchedField<'b>, n: usize) -> Result<Texture<'b>, String> {
        const PITCH_2D: i32 = 3;
        const FLOAT: i32 = 0x20;
        const WRAP: i32 = 0;
        const LINEAR: i32 = 1;
        const NORMALIZED_COORDINATES: u32 = 2;
        let mut resource = Resource { reserved: [0; 32] };
        resource.pitched = Pitch2d {
            device: field.address,
            format: FLOAT,
            channels: 1,
            width: n,
            height: n,
            pitch: field.pitch,
        };
        let resource = ResourceDesc {
            kind: PITCH_2D,
            resource,
            flags: 0,
        };
        let descriptor = TextureDesc {
            address_mode: [WRAP; 3],
            filter_mode: LINEAR,
            flags: NORMALIZED_COORDINATES,
            max_anisotropy: 1,
            mipmap_filter: 0,
            mipmap_bias: 0.0,
            mipmap_min: 0.0,
            mipmap_max: 0.0,
            border_color: [0.0; 4],
            reserved: [0; 12],
        };
        let mut handle = 0;
        check(
            unsafe { (self.create)(&mut handle, &resource, &descriptor, std::ptr::null()) },
            "cuTexObjectCreate",
        )?;
        Ok(Texture {
            handle,
            destroy: &self.destroy,
            _field: field,
        })
    }
}

fn seed(n: usize) -> [Vec<f32>; 2] {
    let mut fields = [vec![0.0; n * n], vec![0.0; n * n]];
    let [u, v] = &mut fields;
    for (i, (u, v)) in u.iter_mut().zip(v.iter_mut()).enumerate() {
        let x = TAU * (i % n) as f64 / n as f64;
        let y = TAU * (i / n) as f64 / n as f64;
        // Backtracing positive U and negative V crosses the low-x and high-y seams.
        *u = (0.45 + 0.3 * (3.0 * x + 5.0 * y).sin() + 0.1 * (7.0 * x - 2.0 * y).cos()) as f32;
        *v = (-0.45 + 0.3 * (4.0 * x - 3.0 * y).cos() + 0.1 * (2.0 * x + 7.0 * y).sin()) as f32;
    }
    fields
}

fn reference(u: &[f32], v: &[f32], n: usize, tau: f64) -> [Vec<f64>; 2] {
    let u: Vec<_> = u.iter().copied().map(f64::from).collect();
    let v: Vec<_> = v.iter().copied().map(f64::from).collect();
    let mut out = [vec![0.0; n * n], vec![0.0; n * n]];
    for i in 0..n * n {
        let (x, y) = ((i % n) as f64, (i / n) as f64);
        let vy = bilinear(&v, n, x - 0.5, y + 0.5);
        let ux = bilinear(&u, n, x + 0.5, y - 0.5);
        out[0][i] = bilinear(&u, n, x - tau * u[i], y - tau * vy);
        out[1][i] = bilinear(&v, n, x - tau * ux, y - tau * v[i]);
    }
    out
}

pub(super) fn run(gpu: &Session<'_>) -> Result<(), String> {
    let api = TextureApi::load(gpu.driver())?;
    let manual = gpu.kernel(c"advect_mac_pitched")?;
    let texture = gpu.kernel(c"advect_mac_texture")?;
    const TAU_STEP: f32 = 0.375;
    const REPEATS: usize = 32;
    const TRIALS: usize = 5;
    for n in [128, 512, 1024] {
        let [u, v] = seed(n);
        let exact = reference(&u, &v, n, TAU_STEP.into());
        let begin = Instant::now();
        let u = api.upload(n, &u)?;
        let v = api.upload(n, &v)?;
        gpu.sync()?;
        let upload_ms = begin.elapsed().as_secs_f64() * 1000.0;
        let stride_u = (u.pitch / size_of::<f32>()) as i32;
        let stride_v = (v.pitch / size_of::<f32>()) as i32;
        let a = gpu.allocate::<f32>(n * n)?;
        let b = gpu.allocate::<f32>(n * n)?;
        let begin = Instant::now();
        let t_u = api.bind(&u, n)?;
        let t_v = api.bind(&v, n)?;
        let bind_ms = begin.elapsed().as_secs_f64() * 1000.0;

        let batch = |hardware: bool, count: usize| -> Result<f64, String> {
            let start = Instant::now();
            for _ in 0..count {
                if hardware {
                    launch!(
                        gpu,
                        texture,
                        n * n,
                        u.address,
                        v.address,
                        a.address(),
                        b.address(),
                        n as i32,
                        stride_u,
                        stride_v,
                        TAU_STEP,
                        t_u.handle,
                        t_v.handle
                    )?;
                } else {
                    launch!(
                        gpu,
                        manual,
                        n * n,
                        u.address,
                        v.address,
                        a.address(),
                        b.address(),
                        n as i32,
                        stride_u,
                        stride_v,
                        TAU_STEP
                    )?;
                }
            }
            gpu.sync()?;
            Ok(start.elapsed().as_secs_f64() * 1000.0 / count as f64)
        };
        let read = || -> Result<[Vec<f64>; 2], String> {
            Ok([as_f64(gpu.download(&a)?), as_f64(gpu.download(&b)?)])
        };
        batch(false, 1)?;
        let scalar = read()?;
        batch(true, 1)?;
        let sampled = read()?;
        let max_error = |test: &[Vec<f64>; 2]| {
            max_abs(&error(&test[0], &exact[0])).max(max_abs(&error(&test[1], &exact[1])))
        };
        let scalar_error = max_error(&scalar);
        let tex_error = max_error(&sampled);
        let tex_rel = vector_error(&sampled, &exact) / vector_norm(&exact);
        super::expect("MAC manual advection vs CPU bilinear", scalar_error, 3e-5)?;
        super::expect("MAC texture advection vs CPU bilinear", tex_error, 3e-4)?;

        let mut manual_ms = Vec::new();
        let mut texture_ms = Vec::new();
        for trial in 0..TRIALS {
            for hardware in [trial % 2 != 0, trial % 2 == 0] {
                let ms = batch(hardware, REPEATS)?;
                if hardware {
                    texture_ms.push(ms);
                } else {
                    manual_ms.push(ms);
                }
            }
        }
        manual_ms.sort_by(f64::total_cmp);
        texture_ms.sort_by(f64::total_cmp);
        let median = TRIALS / 2;
        println!(
            "fluid MAC advection {n}x{n}, {TRIALS} batches of {REPEATS} independent calls: manual {:.4} ms/call [{:.4}, {:.4}], hardware texture {:.4} ms/call [{:.4}, {:.4}]; shared pitched FP32 inputs/pad+upload {upload_ms:.3} ms, bind {bind_ms:.3} ms, no additional texture copy; max errors against CPU FP64 manual {scalar_error:.3e}, texture {tex_error:.3e}, texture rel L2 {tex_rel:.3e}",
            manual_ms[median],
            manual_ms[0],
            manual_ms[TRIALS - 1],
            texture_ms[median],
            texture_ms[0],
            texture_ms[TRIALS - 1]
        );
    }
    Ok(())
}
