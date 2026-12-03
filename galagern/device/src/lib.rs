#![no_std]
// The host harness exercises the parser and formats without launching PTX kernels.
#![cfg_attr(all(test, not(target_arch = "nvptx64")), allow(dead_code))]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, asm_experimental_arch))]

#[path = "../../abi.rs"]
mod abi;
mod atlas;
#[path = "../../atlas_program.rs"]
mod atlas_program;
#[cfg(target_arch = "nvptx64")]
mod css_render;
mod dao;
#[cfg(target_arch = "nvptx64")]
mod display;
mod fs;
#[cfg(target_arch = "nvptx64")]
#[path = "../../html_atlas.rs"]
mod html_atlas;
#[cfg(target_arch = "nvptx64")]
mod html_parse;
#[cfg(target_arch = "nvptx64")]
mod html_render;
#[cfg(target_arch = "nvptx64")]
mod html_tree;
#[cfg(target_arch = "nvptx64")]
mod intrinsics;
mod math;
mod pointwise;
mod program;
mod reply;
mod system;
mod volume_v2;
mod wave;

use abi::*;
use core::mem::size_of;
#[cfg(target_arch = "nvptx64")]
use core::{ptr, slice};
use fs::Fs;
use program::{Programs, Scheduler};

#[repr(C)]
struct Volume {
    fs: Fs,
    programs: Programs,
}

#[repr(C)]
struct State {
    volume: Volume,
    scheduler: Scheduler,
    math: math::Workspace,
    wave: wave::Job,
    pointwise: pointwise::Job,
}

const SNAPSHOT_BYTES: usize = VOLUME_HEADER_BYTES + volume_v2::PAYLOAD_BYTES;

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    unsafe { core::arch::asm!("trap;", options(noreturn, nomem, nostack)) }
}

const _: () = {
    assert!(size_of::<Volume>() == size_of::<Fs>() + size_of::<Programs>());
    assert!(VOLUME_HEADER_BYTES.is_multiple_of(core::mem::align_of::<Volume>()));
    assert!(SNAPSHOT_BYTES <= MAX_VOLUME_BYTES);
};

impl Volume {
    fn save(&mut self, out: &mut [u8]) {
        let (header, payload) = out.split_at_mut(VOLUME_HEADER_BYTES);
        let mut writer = volume_v2::Writer(payload);
        self.fs.v2(&mut writer);
        self.programs.v2(&mut writer);
        header[..8].copy_from_slice(&VOLUME_MAGIC);
        header[8..12].copy_from_slice(&VOLUME_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&checksum(payload).to_le_bytes());
    }

    fn restore(&mut self, image: &[u8]) -> Result<(), u32> {
        if image.len() != SNAPSHOT_BYTES || image[..8] != VOLUME_MAGIC {
            return Err(BAD_VOLUME);
        }
        let (header, payload) = image.split_at(VOLUME_HEADER_BYTES);
        if header[8..12] != VOLUME_VERSION.to_le_bytes()
            || header[12..16] != checksum(payload).to_le_bytes()
        {
            return Err(BAD_VOLUME);
        }

        // Boot owns a fresh state; it is published only on successful validation.
        let mut reader = volume_v2::Reader(payload);
        self.fs.v2(&mut reader);
        self.programs.v2(&mut reader);
        if !self.programs.validate()
            || !self.fs.validate()
            || !self.fs.validate_principals(self.programs.count())
        {
            return Err(BAD_VOLUME);
        }
        Ok(())
    }
}

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut index = 0;
    while index < table.len() {
        let mut part = index as u32;
        let mut bit = 0;
        while bit < 8 {
            part = (part >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(part & 1));
            bit += 1;
        }
        table[index] = part;
        index += 1;
    }
    table
}

static CRC: [u32; 256] = crc_table();

fn checksum(payload: &[u8]) -> u32 {
    let mut crc = !0;
    for &byte in payload {
        crc = (crc >> 8) ^ CRC[((crc ^ u32::from(byte)) & 255) as usize];
    }
    !crc
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_layout(reply: *mut Reply) {
    // The host allocates aligned storage and launches just one thread.
    unsafe {
        ptr::write_bytes(reply, 0, 1);
        (*reply).kind = REPLY_READY;
        (*reply).len = size_of::<State>() as u32;
        (*reply).reserved = SNAPSHOT_BYTES as u32;
    }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_boot(
    state: *mut State,
    staging: *const u8,
    length: u32,
    seed_low: u64,
    seed_high: u64,
    reply: *mut Reply,
) {
    // The host provides the lengths negotiated by galagern_layout.
    let (state, reply) = unsafe {
        ptr::write_bytes(state, 0, 1);
        (&mut *state, &mut *reply)
    };
    reply.kind = REPLY_READY;
    reply.len = 0;
    reply.reserved = 0;
    if length == 0 {
        state.volume.fs.init([
            seed_low as u32,
            (seed_low >> 32) as u32,
            seed_high as u32,
            (seed_high >> 32) as u32,
        ]);
        reply.status = OK;
    } else if length as usize == SNAPSHOT_BYTES {
        let image = unsafe { slice::from_raw_parts(staging, SNAPSHOT_BYTES) };
        reply.status = state.volume.restore(image).err().unwrap_or(OK);
    } else {
        reply.status = BAD_VOLUME;
    }
    state.scheduler.reset();
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_request(
    state: *mut State,
    input: *const u8,
    length: u32,
    staging: *mut u8,
    reply: *mut Reply,
) {
    unsafe { run_request(state, input, length, staging, reply) }
}

#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
unsafe extern "ptx-kernel" fn galagern_wave_prepare(
    state: *mut State,
    packet: *const u32,
    staging: *mut u8,
    reply: *mut Reply,
) {
    // The graph uses a fixed device address; the packet supplies the actual length.
    unsafe {
        (*state).wave.clear();
        (*state).pointwise.clear();
        let length = (*packet).min((REQUEST_BYTES - WORD_BYTES) as u32);
        run_request(state, packet.add(1).cast(), length, staging, reply);
    }
}

#[cfg(target_arch = "nvptx64")]
unsafe fn run_request(
    state: *mut State,
    input: *const u8,
    length: u32,
    staging: *mut u8,
    reply: *mut Reply,
) {
    // An initialized device session executes one request at a time.
    let reply = unsafe { &mut *reply };
    reply.status = OK;
    reply.kind = REPLY_JSON;
    reply.len = 0;
    reply.reserved = 0;
    if length as usize > REQUEST_BYTES {
        reply.status = TOO_LARGE;
        return;
    }
    let command = unsafe { slice::from_raw_parts(input, length as usize) };
    let state = unsafe { &mut *state };
    match system::dispatch(state, command, reply) {
        Ok(system::Action::Complete(length)) => reply.len = length,
        Ok(system::Action::Save) => {
            let image = unsafe { slice::from_raw_parts_mut(staging, SNAPSHOT_BYTES) };
            state.volume.save(image);
            reply.kind = REPLY_SAVE;
            reply.len = SNAPSHOT_BYTES as u32;
        }
        Err(error) => reply.status = error,
    }
}
#[cfg(test)]
mod persistence_tests {
    extern crate std;
    use super::*;
    use std::{boxed::Box, vec};

    fn empty() -> Box<Volume> {
        let mut volume = Box::<Volume>::new_uninit();
        unsafe {
            volume.as_mut_ptr().write_bytes(0, 1);
            volume.assume_init()
        }
    }

    #[test]
    fn v2_fixture_round_trips_permissions_addresses_and_planes() {
        let image = include_bytes!("../../../tests/fixtures/galvram-v2.gal");
        let mut volume = empty();
        volume.restore(image).unwrap();
        let directory = volume.fs.find(2, 0, b"directory").unwrap();
        for rank in 1..8 {
            let name = std::format!("rank{rank}");
            let slot = volume.fs.find(1, directory, name.as_bytes()).unwrap();
            let (shape, data) = volume.fs.atlas(1, slot).unwrap();
            assert_eq!(shape.dims(), &vec![1; rank]);
            assert_eq!(data, &[rank as u8]);
        }
        let atlas = volume.fs.find(2, directory, b"atlas").unwrap();
        assert_eq!(volume.programs.find(b"reader"), Ok(2));
        assert_eq!(volume.fs.can_write(2, atlas), Err(DENIED));
        let (layout, bytes) = volume.fs.atlas(2, atlas).unwrap();
        assert_eq!(layout.dims(), &[1; 8]);
        assert_eq!(layout.planes().len(), 5);
        assert_eq!(bytes.len(), 15);
        let mut saved = vec![0; SNAPSHOT_BYTES];
        volume.save(&mut saved);
        assert_eq!(saved.as_slice(), image.as_slice());
        saved[VOLUME_HEADER_BYTES + 2] ^= 1;
        assert_eq!(volume.restore(&saved), Err(BAD_VOLUME));
    }

    #[test]
    fn full_live_slots_can_be_reclaimed_without_reusing_an_address() {
        let mut volume = empty();
        let fs = &mut volume.fs;
        fs.init([1, 2, 3, 4]);
        for i in 1..crate::fs::MAX_NODES {
            let name = std::format!("node{i}");
            fs.create(0, 0, name.as_bytes()).unwrap();
        }
        assert_eq!(fs.create(0, 0, b"extra"), Err(NODE_SLOTS_FULL));
        let old = fs.find(0, 0, b"node1").unwrap();
        let mut path = [0; 128];
        let len = fs.path(old, &mut path).unwrap();
        fs.remove(0, old).unwrap();
        assert_eq!(fs.create(0, 0, b"extra"), Ok(old));
        assert_eq!(fs.lookup(0, &path[..len]), Err(NOT_FOUND));
    }

    #[test]
    fn deleted_addresses_are_never_reissued() {
        let mut volume = empty();
        let fs = &mut volume.fs;
        fs.init([1, 2, 3, 4]);
        let mut first = [0; 128];
        let mut first_len = 0;
        for i in 0..256 {
            let slot = fs.create(0, 0, b"x").unwrap();
            if i == 0 {
                first_len = fs.path(slot, &mut first).unwrap();
            } else {
                assert_eq!(fs.lookup(0, &first[..first_len]), Err(NOT_FOUND));
            }
            fs.remove(0, slot).unwrap();
        }
        assert_eq!(fs.create(0, 0, b"x"), Err(ADDRESS_EXHAUSTED));
        assert_eq!(fs.lookup(0, &first[..first_len]), Err(NOT_FOUND));
    }
}
