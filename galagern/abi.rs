pub const REQUEST_BYTES: usize = 16 * 1024;
pub const RESPONSE_BYTES: usize = 16 * 1024;
pub const WORD_BYTES: usize = 4;
pub const HEADER_WORDS: usize = 4;
pub const RESPONSE_WORDS: usize = HEADER_WORDS + RESPONSE_BYTES / WORD_BYTES;
pub const HEADER_BYTES: usize = HEADER_WORDS * WORD_BYTES;
pub const MAX_STATE_BYTES: usize = 2 * 1024 * 1024;
pub const DESKTOP_WAVE_COMMAND: &str = "作图波";
pub const DESKTOP_WAVE_SIDE: usize = 24;
pub const DESKTOP_GPU_SLOTS: u32 = 3;

pub const OK: u32 = 0;
pub const INVALID: u32 = 1;
pub const NOT_FOUND: u32 = 2;
pub const DENIED: u32 = 3;
pub const FULL: u32 = 4;
pub const EXISTS: u32 = 5;
pub const NOT_EMPTY: u32 = 6;
pub const TOO_LARGE: u32 = 7;
pub const UNKNOWN_COMMAND: u32 = 8;
pub const BAD_VOLUME: u32 = 9;
pub const START_LIMIT: u32 = 10;
pub const NO_VOLUME: u32 = 11;
pub const VOLUME_IO: u32 = 12;
pub const ADDRESS_EXHAUSTED: u32 = 13;
pub const NODE_SLOTS_FULL: u32 = 14;
pub const VRAM_EXHAUSTED: u32 = 15;

pub const MATH_LIMIT: usize = 4_194_304;
pub const MATH_THREADS: u32 = 128;
pub const MATH_BATCH_LIMIT: usize = 32;
pub const MATH_JOB_BYTES: usize = 48 + 24 * MATH_BATCH_LIMIT;
pub const BRIGHT_MAX_WIDTH: u32 = 8192;
pub const BRIGHT_THREADS: u32 = 256;
pub const MATH_ARENA_WORDS: usize = BRIGHT_MAX_WIDTH as usize * BRIGHT_MAX_WIDTH as usize;

pub const REPLY_JSON: u32 = 0;
pub const REPLY_SAVE: u32 = 1;
pub const REPLY_READY: u32 = 2;

pub const VOLUME_MAGIC: [u8; 8] = *b"GALVRAM\0";
pub const VOLUME_VERSION: u32 = 2;
pub const VOLUME_HEADER_BYTES: usize = 16;
pub const MAX_VOLUME_BYTES: usize = 2 * 1024 * 1024;

pub const BYTECODE_VERSION: u8 = 1;
pub const OP_WAIT: u8 = 1;
pub const OP_PUBLISH: u8 = 2;
pub const OP_HISTOGRAM: u8 = 3;
pub const OP_EXPECT_DENIED: u8 = 4;
pub const OP_EXIT: u8 = 5;
pub const MAX_NAME_BYTES: usize = 32;
pub const MAX_LABEL_BYTES: usize = 64;
pub const MAX_PROGRAM_BYTES: usize = 256;
pub const MAX_PROGRAMS: usize = 8;
pub const MAX_PROCESSES: usize = 16;
pub const MAX_RUN_STEPS: usize = 256;

#[repr(C)]
pub struct Reply {
    pub status: u32,
    pub kind: u32,
    pub len: u32,
    pub reserved: u32,
    pub bytes: [u8; RESPONSE_BYTES],
}

const _: () = assert!(core::mem::size_of::<Reply>() == RESPONSE_WORDS * WORD_BYTES);
