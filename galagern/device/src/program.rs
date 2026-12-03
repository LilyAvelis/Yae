use core::str;

use crate::abi::{
    BYTECODE_VERSION, DENIED, EXISTS, FULL, INVALID, MAX_LABEL_BYTES, NOT_FOUND, OP_EXIT,
    OP_EXPECT_DENIED, OP_HISTOGRAM, OP_PUBLISH, OP_WAIT, START_LIMIT, TOO_LARGE,
};
pub use crate::abi::{
    MAX_NAME_BYTES, MAX_PROCESSES, MAX_PROGRAM_BYTES, MAX_PROGRAMS, MAX_RUN_STEPS,
};
use crate::atlas::{Layout, U8};
use crate::fs::Fs;

const MAX_TRACE: usize = 64;

pub const READY: u32 = 1;
pub const WAITING: u32 = 2;
pub const DONE: u32 = 3;
pub const CANCELLED: u32 = 4;
pub const FAILED: u32 = 5;

pub const EVENT_START: u32 = 1;
pub const EVENT_WAIT: u32 = 2;
pub const EVENT_WAKE: u32 = 3;
pub const EVENT_PUBLISH: u32 = 4;
pub const EVENT_HISTOGRAM: u32 = 5;
pub const EVENT_DENIED: u32 = 6;
pub const EVENT_EXIT: u32 = 7;
pub const EVENT_FAIL: u32 = 8;
pub const EVENT_CANCEL: u32 = 9;

const ROOT: u32 = 0;

// Only fixed-width integers and byte arrays are persisted. Empty entries are
// zeroed so validation can reject holes and data beyond declared lengths.
#[repr(C)]
struct Package {
    name_len: u32,
    layout: Layout,
    name: [u8; MAX_NAME_BYTES],
    code: [u8; MAX_PROGRAM_BYTES],
}

impl Package {
    fn name(&self) -> &[u8] {
        self.name.get(..self.name_len as usize).unwrap_or_default()
    }

    fn code(&self) -> Option<&[u8]> {
        let cells = *self.layout.dims().first()?;
        let stored = self.code.get(..cells as usize)?;
        self.layout.plane_bytes(stored, 0).ok()
    }

    fn validate(&self, installed: bool) -> bool {
        if !installed {
            return self.name_len == 0
                && self.layout == Layout::EMPTY
                && zeroed(&self.name)
                && zeroed(&self.code);
        }
        let Some(code) = self.code() else {
            return false;
        };
        self.name_len as usize <= MAX_NAME_BYTES
            && self.layout == Layout::program(code.len() as u32)
            && valid_name(self.name(), MAX_NAME_BYTES)
            && valid_code(code)
            && zeroed(&self.name[self.name_len as usize..])
            && zeroed(&self.code[code.len()..])
    }
}

#[repr(C)]
pub struct Programs {
    count: u32,
    packages: [Package; MAX_PROGRAMS],
}

const _: () = {
    assert!(
        core::mem::size_of::<Package>()
            == 4 + core::mem::size_of::<Layout>() + MAX_NAME_BYTES + MAX_PROGRAM_BYTES
    );
    assert!(core::mem::size_of::<Programs>() == 4 + MAX_PROGRAMS * core::mem::size_of::<Package>());
};

impl Programs {
    pub(crate) fn v2(&mut self, io: &mut impl crate::volume_v2::Fields) {
        const {
            assert!(
                MAX_PROGRAMS == crate::volume_v2::PACKAGE_COUNT
                    && MAX_NAME_BYTES == 32
                    && MAX_PROGRAM_BYTES == 256
            )
        };
        io.word(&mut self.count);
        for package in &mut self.packages {
            io.word(&mut package.name_len);
            package.layout.v2(io);
            io.bytes(&mut package.name);
            io.bytes(&mut package.code);
        }
    }
    pub fn install(&mut self, name: &[u8], bytecode: &[u8]) -> Result<u32, u32> {
        if name.len() > MAX_NAME_BYTES || bytecode.len() > MAX_PROGRAM_BYTES {
            return Err(TOO_LARGE);
        }
        if !valid_name(name, MAX_NAME_BYTES) || !valid_code(bytecode) {
            return Err(INVALID);
        }
        if self.find(name).is_ok() {
            return Err(EXISTS);
        }
        let slot = self.packages.get_mut(self.count as usize).ok_or(FULL)?;
        slot.name[..name.len()].copy_from_slice(name);
        slot.code[..bytecode.len()].copy_from_slice(bytecode);
        slot.name_len = name.len() as u32;
        slot.layout = Layout::program(bytecode.len() as u32);
        self.count += 1;
        Ok(self.count)
    }

    pub fn find(&self, name: &[u8]) -> Result<u32, u32> {
        self.packages
            .iter()
            .take(self.count as usize)
            .position(|package| package.name() == name)
            .map(|index| (index + 1) as u32)
            .ok_or(NOT_FOUND)
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn has(&self, app: u32) -> bool {
        app != 0 && app <= self.count && app <= MAX_PROGRAMS as u32
    }

    pub fn name(&self, app: u32) -> Result<&[u8], u32> {
        self.package(app).map(Package::name).ok_or(NOT_FOUND)
    }

    pub fn validate(&self) -> bool {
        if self.count as usize > MAX_PROGRAMS {
            return false;
        }
        for (index, package) in self.packages.iter().enumerate() {
            let installed = index < self.count as usize;
            if !package.validate(installed) {
                return false;
            }
            if installed && self.find(package.name()) != Ok((index + 1) as u32) {
                return false;
            }
        }
        true
    }

    fn code(&self, app: u32) -> Option<&[u8]> {
        self.package(app).and_then(Package::code)
    }

    fn package(&self, app: u32) -> Option<&Package> {
        if !self.has(app) {
            return None;
        }
        self.packages.get((app - 1) as usize)
    }
}

fn zeroed(bytes: &[u8]) -> bool {
    bytes.iter().all(|&byte| byte == 0)
}

fn valid_name(bytes: &[u8], limit: usize) -> bool {
    !bytes.is_empty()
        && bytes.len() <= limit
        && !bytes.contains(&0)
        && str::from_utf8(bytes).is_ok()
}

enum Instruction<'a> {
    Wait(&'a [u8]),
    Publish {
        label: &'a [u8],
        reader: &'a [u8],
        data: &'a [u8],
    },
    Histogram,
    ExpectDenied,
    Exit,
}

fn operand<'a>(code: &'a [u8], offset: &mut usize) -> Option<&'a [u8]> {
    let len = usize::from(*code.get(*offset)?);
    let from = *offset + 1;
    let end = from + len;
    let value = code.get(from..end)?;
    *offset = end;
    Some(value)
}

fn instruction(code: &[u8], pc: u32) -> Option<(Instruction<'_>, u32)> {
    let offset = pc as usize;
    let opcode = *code.get(offset)?;
    let mut next = offset + 1;
    let decoded = match opcode {
        OP_WAIT => Instruction::Wait(operand(code, &mut next)?),
        OP_PUBLISH => Instruction::Publish {
            label: operand(code, &mut next)?,
            reader: operand(code, &mut next)?,
            data: operand(code, &mut next)?,
        },
        OP_HISTOGRAM => Instruction::Histogram,
        OP_EXPECT_DENIED => Instruction::ExpectDenied,
        OP_EXIT => Instruction::Exit,
        _ => return None,
    };
    Some((decoded, next as u32))
}

fn valid_code(code: &[u8]) -> bool {
    if code.first() != Some(&BYTECODE_VERSION) || code.len() > MAX_PROGRAM_BYTES {
        return false;
    }
    let mut pc = 1;
    let mut opened = false;
    while let Some((operation, next)) = instruction(code, pc) {
        match operation {
            Instruction::Wait(label) => {
                if !valid_name(label, MAX_LABEL_BYTES) {
                    return false;
                }
                opened = true;
            }
            Instruction::Publish { label, reader, .. } => {
                if !valid_name(label, MAX_LABEL_BYTES) || !valid_name(reader, MAX_NAME_BYTES) {
                    return false;
                }
                opened = true;
            }
            Instruction::Histogram | Instruction::ExpectDenied if !opened => return false,
            Instruction::Exit => return next as usize == code.len(),
            Instruction::Histogram | Instruction::ExpectDenied => {}
        }
        pc = next;
    }
    false
}

#[derive(Clone, Copy)]
pub struct ProcessStatus {
    pub pid: u32,
    pub app: u32,
    pub state: u32,
    pub error: u32,
    pub waiting_node: u32,
    pub steps: u32,
    pub histogram: [u32; 3],
    pub denied: u32,
}

#[derive(Clone, Copy)]
struct Process {
    status: ProcessStatus,
    pc: u32,
    opened_id: [u8; 32],
    opened_version: u32,
}

impl Process {
    const EMPTY: Self = Self {
        status: ProcessStatus {
            pid: 0,
            app: 0,
            state: 0,
            error: 0,
            waiting_node: 0,
            steps: 0,
            histogram: [0; 3],
            denied: 0,
        },
        pc: 0,
        opened_id: [0; 32],
        opened_version: 0,
    };

    fn follow(&mut self, fs: &Fs, node: u32) -> Result<(), u32> {
        let (id, version) = fs.identity(node)?;
        self.status.waiting_node = node;
        self.opened_id = id;
        self.opened_version = version;
        Ok(())
    }

    fn check_open(&self, fs: &Fs) -> Result<u32, u32> {
        let node = self.status.waiting_node;
        let (id, version) = fs.identity(node)?;
        if id != self.opened_id || version != self.opened_version {
            return Err(NOT_FOUND);
        }
        Ok(node)
    }
}

#[derive(Clone, Copy)]
pub struct TraceEntry {
    pub seq: u32,
    pub pid: u32,
    pub event: u32,
    pub arg: u32,
}

impl TraceEntry {
    const EMPTY: Self = Self {
        seq: 0,
        pid: 0,
        event: 0,
        arg: 0,
    };
}

#[derive(Default)]
pub struct RunStats {
    pub executed: u32,
    pub ready: u32,
    pub waiting: u32,
    pub done: u32,
    pub failed: u32,
    pub cancelled: u32,
}

#[repr(C)]
pub struct Scheduler {
    processes: [Process; MAX_PROCESSES],
    events: [TraceEntry; MAX_TRACE],
    cursor: u32,
    next_event: u32,
    event_count: u32,
    last_seq: u32,
    last_pid: u32,
}

impl Scheduler {
    // Process IDs, trace sequence numbers, and handles are scoped to this boot.
    pub fn reset(&mut self) {
        self.processes.fill(Process::EMPTY);
        self.events.fill(TraceEntry::EMPTY);
        self.cursor = 0;
        self.next_event = 0;
        self.event_count = 0;
        self.last_seq = 0;
        self.last_pid = 0;
    }

    pub fn start(&mut self, programs: &Programs, app: u32) -> Result<u32, u32> {
        let mut pids = [0];
        self.start_many(programs, &[app], &mut pids)?;
        Ok(pids[0])
    }

    pub fn start_many(
        &mut self,
        programs: &Programs,
        apps: &[u32],
        pids: &mut [u32],
    ) -> Result<(), u32> {
        if apps.is_empty() || apps.len() != pids.len() {
            return Err(INVALID);
        }
        if apps.len() > MAX_PROCESSES {
            return Err(START_LIMIT);
        }
        if apps.iter().any(|&app| !programs.has(app)) {
            return Err(NOT_FOUND);
        }
        let last_pid = self
            .last_pid
            .checked_add(apps.len() as u32)
            .ok_or(START_LIMIT)?;

        // Build the complete reservation before changing any process or PID.
        let mut reservation = [0; MAX_PROCESSES];
        let mut reserved = 0;
        for (index, process) in self.processes.iter().enumerate() {
            if process.status.state == 0 && reserved < apps.len() {
                reservation[reserved] = index;
                reserved += 1;
            }
        }
        for (index, process) in self.processes.iter().enumerate() {
            if reserved == apps.len() {
                break;
            }
            if matches!(process.status.state, DONE | CANCELLED | FAILED) {
                reservation[reserved] = index;
                reserved += 1;
            }
        }
        if reserved != apps.len() {
            return Err(FULL);
        }
        for (offset, (&app, output)) in apps.iter().zip(pids.iter_mut()).enumerate() {
            let pid = self.last_pid + offset as u32 + 1;
            let mut process = Process::EMPTY;
            process.status.pid = pid;
            process.status.app = app;
            process.status.state = READY;
            process.pc = 1;
            self.processes[reservation[offset]] = process;
            *output = pid;
            self.record(pid, EVENT_START, app);
        }
        self.last_pid = last_pid;
        Ok(())
    }

    pub fn run(&mut self, programs: &Programs, fs: &mut Fs, budget: u32) -> Result<RunStats, u32> {
        if budget as usize > MAX_RUN_STEPS {
            return Err(INVALID);
        }
        let mut executed = 0;
        if budget != 0 {
            self.wake_waiters(programs, fs);
        }
        while executed < budget {
            let Some(index) = self.next_ready() else {
                break;
            };
            let (pid, event, arg) = self.step(programs, fs, index);
            self.record(pid, event, arg);
            if event == EVENT_PUBLISH {
                self.wake_waiters(programs, fs);
            }
            executed += 1;
        }
        Ok(self.stats(executed))
    }

    pub fn status(&self, pid: u32) -> Result<ProcessStatus, u32> {
        self.process_index(pid)
            .map(|index| self.processes[index].status)
            .ok_or(NOT_FOUND)
    }

    pub fn trace_len(&self) -> u32 {
        self.event_count
    }

    pub fn trace(&self, index: u32) -> Result<TraceEntry, u32> {
        if index >= self.event_count {
            return Err(NOT_FOUND);
        }
        let first = self.next_event as usize + MAX_TRACE - self.event_count as usize;
        Ok(self.events[(first + index as usize) % MAX_TRACE])
    }

    pub fn cancel(&mut self, pid: u32) -> Result<(), u32> {
        let index = self.process_index(pid).ok_or(NOT_FOUND)?;
        let status = &mut self.processes[index].status;
        if !matches!(status.state, READY | WAITING) {
            return Err(INVALID);
        }
        status.state = CANCELLED;
        self.record(pid, EVENT_CANCEL, 0);
        Ok(())
    }

    fn stats(&self, executed: u32) -> RunStats {
        let mut stats = RunStats {
            executed,
            ..RunStats::default()
        };
        for process in &self.processes {
            match process.status.state {
                READY => stats.ready += 1,
                WAITING => stats.waiting += 1,
                DONE => stats.done += 1,
                FAILED => stats.failed += 1,
                CANCELLED => stats.cancelled += 1,
                _ => {}
            }
        }
        stats
    }

    fn process_index(&self, pid: u32) -> Option<usize> {
        if pid == 0 {
            return None;
        }
        self.processes
            .iter()
            .position(|process| process.status.pid == pid)
    }

    fn record(&mut self, pid: u32, event: u32, arg: u32) {
        if event == 0 {
            return;
        }
        self.last_seq = self.last_seq.wrapping_add(1);
        self.events[self.next_event as usize] = TraceEntry {
            seq: self.last_seq,
            pid,
            event,
            arg,
        };
        self.next_event = (self.next_event + 1) % MAX_TRACE as u32;
        self.event_count = (self.event_count + 1).min(MAX_TRACE as u32);
    }

    fn next_ready(&mut self) -> Option<usize> {
        for distance in 0..MAX_PROCESSES {
            let index = (self.cursor as usize + distance) % MAX_PROCESSES;
            if self.processes[index].status.state == READY {
                self.cursor = ((index + 1) % MAX_PROCESSES) as u32;
                return Some(index);
            }
        }
        None
    }

    fn wake_waiters(&mut self, programs: &Programs, fs: &Fs) {
        for index in 0..MAX_PROCESSES {
            let process = &mut self.processes[index];
            if process.status.state != WAITING {
                continue;
            }
            let operation = programs
                .code(process.status.app)
                .and_then(|code| instruction(code, process.pc));
            let result = match operation {
                Some((Instruction::Wait(label), _)) => wait_node(fs, process.status.app, label),
                _ => Err(INVALID),
            };
            let pid = process.status.pid;
            match result {
                Ok(Some(node)) => {
                    process.status.state = READY;
                    self.record(pid, EVENT_WAKE, node);
                }
                Ok(None) => {}
                Err(error) => {
                    process.status.state = FAILED;
                    process.status.error = error;
                    self.record(pid, EVENT_FAIL, error);
                }
            }
        }
    }

    fn step(&mut self, programs: &Programs, fs: &mut Fs, index: usize) -> (u32, u32, u32) {
        let process = &mut self.processes[index];
        process.status.steps += 1;
        let pid = process.status.pid;
        match execute(programs, fs, process) {
            Ok((event, arg)) => (pid, event, arg),
            Err(error) => {
                process.status.state = FAILED;
                process.status.error = error;
                (pid, EVENT_FAIL, error)
            }
        }
    }
}

fn wait_node(fs: &Fs, app: u32, label: &[u8]) -> Result<Option<u32>, u32> {
    let result = fs
        .find(app, ROOT, label)
        .and_then(|node| fs.atlas(app, node).map(|_| node));
    match result {
        Ok(node) => Ok(Some(node)),
        Err(NOT_FOUND | DENIED) => Ok(None),
        Err(error) => Err(error),
    }
}

fn execute(programs: &Programs, fs: &mut Fs, process: &mut Process) -> Result<(u32, u32), u32> {
    let app = process.status.app;
    let (operation, next) = programs
        .code(app)
        .and_then(|code| instruction(code, process.pc))
        .ok_or(INVALID)?;
    let event = match operation {
        Instruction::Wait(label) => match wait_node(fs, app, label)? {
            Some(found) => {
                process.follow(fs, found)?;
                (0, 0)
            }
            None => {
                process.status.state = WAITING;
                process.status.waiting_node = 0;
                return Ok((EVENT_WAIT, process.pc));
            }
        },
        Instruction::Publish {
            label,
            reader,
            data,
        } => {
            let reader = programs.find(reader)?;
            let published = fs.publish(app, ROOT, label, data, reader)?;
            process.follow(fs, published)?;
            (EVENT_PUBLISH, published)
        }
        Instruction::Histogram => {
            let node = process.check_open(fs)?;
            let (layout, data) = fs.atlas(app, node)?;
            let values = if layout == Layout::EMPTY {
                &[]
            } else {
                let plane = layout
                    .planes()
                    .iter()
                    .position(|plane| plane.kind == U8)
                    .ok_or(INVALID)?;
                layout.plane_bytes(data, plane)?
            };
            let mut histogram = [0; 3];
            for &value in values {
                let count = histogram.get_mut(usize::from(value)).ok_or(INVALID)?;
                *count += 1;
            }
            process.status.histogram = histogram;
            (EVENT_HISTOGRAM, node)
        }
        Instruction::ExpectDenied => {
            let node = process.check_open(fs)?;
            match fs.can_write(app, node) {
                Err(DENIED) => process.status.denied += 1,
                Ok(()) => return Err(INVALID),
                Err(error) => return Err(error),
            }
            (EVENT_DENIED, node)
        }
        Instruction::Exit => {
            process.status.state = DONE;
            (EVENT_EXIT, 0)
        }
    };
    process.pc = next;
    Ok(event)
}
