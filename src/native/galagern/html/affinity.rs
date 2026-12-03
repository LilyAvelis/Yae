use std::{io, mem::size_of, ptr, sync::mpsc, time::Duration};
use windows_sys::Win32::{
    Foundation::ERROR_INSUFFICIENT_BUFFER,
    System::{
        SystemInformation::{
            GetLogicalProcessorInformation, RelationProcessorCore,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
        },
        Threading::{
            GetActiveProcessorGroupCount, GetCurrentProcess, GetCurrentProcessorNumber,
            GetCurrentThread, GetProcessAffinityMask, SetThreadAffinityMask,
        },
    },
};

pub struct Baseline {
    pub pool: rayon::ThreadPool,
    pub cpu_ids: Vec<u32>,
    pub host_cores: usize,
    pub host_logical: u32,
    single_mask: usize,
}

impl Baseline {
    pub fn new(max_cores: usize) -> Result<Self, String> {
        let topology = core_masks()?;
        let host_logical = topology.iter().map(|mask| mask.count_ones()).sum();
        let mut allowed = 0;
        let mut system = 0;
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) } == 0 {
            return Err(os_error("GetProcessAffinityMask"));
        }
        let masks: Vec<usize> = topology
            .iter()
            .map(|&mask| mask & allowed)
            .filter(|&mask| mask != 0)
            .map(|mask| 1usize << mask.trailing_zeros())
            .take(max_cores)
            .collect();
        let single_mask = *masks
            .first()
            .ok_or("No physical cores available to the process")?;
        let cpu_ids: Vec<_> = masks.iter().map(|mask| mask.trailing_zeros()).collect();
        let (ready, receipts) = mpsc::channel();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(masks.len())
            .start_handler(move |index| {
                let result =
                    set_current(masks[index]).map(|_| unsafe { GetCurrentProcessorNumber() });
                let _ = ready.send((index, result));
            })
            .build()
            .map_err(|e| format!("Could not create CPU baseline: {e}"))?;
        for _ in &cpu_ids {
            let (index, result) = receipts
                .recv_timeout(Duration::from_secs(5))
                .map_err(|e| format!("CPU affinity was not confirmed: {e}"))?;
            if result? != cpu_ids[index] {
                return Err("A benchmark worker is outside its assigned physical core".into());
            }
        }
        Ok(Self {
            pool,
            cpu_ids,
            host_cores: topology.len(),
            host_logical,
            single_mask,
        })
    }

    pub fn pin_serial(&self) -> Result<SerialPin, String> {
        Ok(SerialPin(set_current(self.single_mask)?))
    }
}

// Benchmarks run on the calling thread. Restore its original mask on return.
pub struct SerialPin(usize);

impl Drop for SerialPin {
    fn drop(&mut self) {
        unsafe { SetThreadAffinityMask(GetCurrentThread(), self.0) };
    }
}

fn set_current(mask: usize) -> Result<usize, String> {
    let previous = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
    if previous == 0 {
        return Err(os_error("SetThreadAffinityMask"));
    }
    Ok(previous)
}

fn core_masks() -> Result<Vec<usize>, String> {
    // Stop instead of labelling a partial/misplaced worker pool as a full
    // physical-core baseline on a system with multiple processor groups.
    if unsafe { GetActiveProcessorGroupCount() } != 1 {
        return Err("This CPU benchmark requires one Windows processor group".into());
    }
    let mut bytes = 0;
    let queried = unsafe { GetLogicalProcessorInformation(ptr::null_mut(), &mut bytes) };
    if queried != 0
        || io::Error::last_os_error().raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32)
    {
        return Err(os_error("GetLogicalProcessorInformation size"));
    }
    let size = size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    let mut topology =
        vec![SYSTEM_LOGICAL_PROCESSOR_INFORMATION::default(); (bytes as usize).div_ceil(size)];
    if unsafe { GetLogicalProcessorInformation(topology.as_mut_ptr(), &mut bytes) } == 0 {
        return Err(os_error("GetLogicalProcessorInformation"));
    }
    let mut masks = Vec::new();
    let mut covered = 0;
    for relation in &topology[..bytes as usize / size] {
        if relation.Relationship != RelationProcessorCore {
            continue;
        }
        let mask = relation.ProcessorMask;
        if mask == 0 || covered & mask != 0 {
            return Err("Windows returned overlapping or empty physical core masks".into());
        }
        covered |= mask;
        masks.push(mask);
    }
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    Ok(masks)
}

fn os_error(operation: &str) -> String {
    format!("{operation}: {}", io::Error::last_os_error())
}
