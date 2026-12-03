use super::*;
use crate::neural::{Network, Step};
mod batch;
mod dense;
pub use batch::batch_comparison;
pub use dense::compare_cublas;

pub struct Measurement {
    pub cells: Vec<f32>,
    pub elapsed_ms: f64,
}

pub fn run(networks: &[Network]) -> Result<Vec<Measurement>, String> {
    let jobs: Vec<_> = networks
        .iter()
        .map(|network| Job {
            network,
            inputs: &[],
        })
        .collect();
    let mut results = Vec::with_capacity(networks.len());
    run_jobs(&jobs, |_, _, result| {
        results.push(result);
        Ok(())
    })?;
    Ok(results)
}

pub struct Job<'a> {
    pub network: &'a Network,
    pub inputs: &'a [&'a [f32]],
}

pub fn run_jobs(
    jobs: &[Job<'_>],
    consume: impl FnMut(usize, usize, Measurement) -> Result<(), String>,
) -> Result<(), String> {
    let ptx = compile_source(include_bytes!("../../neuron-atlas.cu"), false)?;
    matrix::with_device_context(|cuda| run_in_context(cuda, &ptx, jobs, consume))
}

fn run_in_context(
    cuda: &Library,
    ptx: &[u8],
    jobs: &[Job<'_>],
    mut consume: impl FnMut(usize, usize, Measurement) -> Result<(), String>,
) -> Result<(), String> {
    type Load = unsafe extern "system" fn(*mut Handle, *const c_void) -> c_int;
    type Function = unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> c_int;
    type Alloc = unsafe extern "system" fn(*mut DevicePtr, usize) -> c_int;
    type Free = unsafe extern "system" fn(DevicePtr) -> c_int;
    type Upload = unsafe extern "system" fn(DevicePtr, *const c_void, usize) -> c_int;
    type Download = unsafe extern "system" fn(*mut c_void, DevicePtr, usize) -> c_int;
    type Sync = unsafe extern "system" fn() -> c_int;
    type Launch = unsafe extern "system" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;
    // Both pointers and the repr(C) Step match the CUDA kernel parameters.
    unsafe {
        let load = symbol::<Load>(cuda, b"cuModuleLoadData\0")?;
        let get = symbol::<Function>(cuda, b"cuModuleGetFunction\0")?;
        let alloc = symbol::<Alloc>(cuda, b"cuMemAlloc_v2\0")?;
        let free = symbol::<Free>(cuda, b"cuMemFree_v2\0")?;
        let upload = symbol::<Upload>(cuda, b"cuMemcpyHtoD_v2\0")?;
        let download = symbol::<Download>(cuda, b"cuMemcpyDtoH_v2\0")?;
        let sync = symbol::<Sync>(cuda, b"cuCtxSynchronize\0")?;
        let launch = symbol::<Launch>(cuda, b"cuLaunchKernel\0")?;
        let mut module = ptr::null_mut();
        let mut kernel = ptr::null_mut();
        check(load(&mut module, ptx.as_ptr().cast()), "cuModuleLoadData")?;
        check(
            get(&mut kernel, module, c"activate_layer".as_ptr()),
            "cuModuleGetFunction (activate_layer)",
        )?;
        let mut seed = ptr::null_mut();
        check(
            get(&mut seed, module, c"seed_atlas".as_ptr()),
            "cuModuleGetFunction (seed_atlas)",
        )?;
        for (job_index, job) in jobs.iter().enumerate() {
            let network = job.network;
            let bytes = size_of_val(network.atlas.as_slice());
            let mut device_atlas = 0;
            check(alloc(&mut device_atlas, bytes), "cuMemAlloc_v2 (atlas)")?;
            check(
                upload(device_atlas, network.atlas.as_ptr().cast(), bytes),
                "cuMemcpyHtoD_v2 (atlas)",
            )?;
            check(sync(), "cuCtxSynchronize (upload)")?;
            let mut device_input = 0;
            let mut first = network.steps[0];
            let input_bytes = first.neurons as usize * size_of::<f32>();
            if !job.inputs.is_empty() {
                check(
                    alloc(&mut device_input, input_bytes),
                    "cuMemAlloc_v2 (input)",
                )?;
            }
            let forward = || {
                let mut atlas_address = device_atlas;
                for &step in &network.steps {
                    let mut step = step;
                    let mut arguments = [
                        ptr::from_mut(&mut atlas_address).cast(),
                        ptr::from_mut::<Step>(&mut step).cast(),
                    ];
                    check(
                        launch(
                            kernel,
                            step.destinations.div_ceil(32),
                            1,
                            1,
                            32,
                            8,
                            1,
                            0,
                            ptr::null_mut(),
                            arguments.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "cuLaunchKernel (activate_layer)",
                    )?;
                }
                check(sync(), "cuCtxSynchronize (forward)")
            };
            for index in 0..job.inputs.len().max(1) {
                if let Some(&input) = job.inputs.get(index) {
                    if size_of_val(input) != input_bytes {
                        return Err(
                            "Neural atlas input length does not match its first layer".into()
                        );
                    }
                    check(
                        upload(device_input, input.as_ptr().cast(), input_bytes),
                        "cuMemcpyHtoD_v2 (input)",
                    )?;
                    let mut atlas_address = device_atlas;
                    let mut arguments = [
                        ptr::from_mut(&mut atlas_address).cast(),
                        ptr::from_mut(&mut device_input).cast(),
                        ptr::from_mut(&mut first).cast(),
                    ];
                    check(
                        launch(
                            seed,
                            first.neurons.div_ceil(256),
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            arguments.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "cuLaunchKernel (seed_atlas)",
                    )?;
                }
                forward()?;
                let mut samples = [Duration::ZERO; 31];
                for sample in &mut samples {
                    let start = Instant::now();
                    forward()?;
                    *sample = start.elapsed();
                }
                samples.sort_unstable();
                let mut cells = vec![0.; network.atlas.len()];
                check(
                    download(cells.as_mut_ptr().cast(), device_atlas, bytes),
                    "cuMemcpyDtoH_v2 (atlas)",
                )?;
                consume(
                    job_index,
                    index,
                    Measurement {
                        cells,
                        elapsed_ms: samples[samples.len() / 2].as_secs_f64() * 1000.,
                    },
                )?;
            }
            if device_input != 0 {
                check(free(device_input), "cuMemFree_v2 (input)")?;
            }
            check(free(device_atlas), "cuMemFree_v2 (atlas)")?;
        }
        Ok(())
    }
}
