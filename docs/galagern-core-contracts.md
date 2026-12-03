# Galagern storage, execution and operation contracts

## GALVRAM v2

The file is exactly 692,360 bytes. The 16-byte header contains eight bytes `GALVRAM\0`, a little-endian u32 version (2), and IEEE CRC-32 of the entire payload. The codec visits these fields in order independently of Rust field offsets. The host checks magic and version before applying the length contract. Unknown versions fail without opening a checkpoint for writing. The device validates the checksum, object graph, layouts and principals before publishing the session.

| Record | Fixed v2 encoding |
| --- | --- |
| FS | Four u32 seed words, next serial u32, 128 node records |
| Node, 5,384 bytes | Eight u32 values (serial, parent, ticket, owner, version, cursor, label length, data length), layout, 16 u32 readers, 256 u32 child slots, 64 label bytes, 4096 data bytes |
| Layout, 104 bytes | Rank and plane count, eight dimensions, eight role/type pairs, all u32. Unused entries are zero |
| Programs | Count u32 and eight packages |
| Package, 396 bytes | Name length u32, layout, 32 name bytes, 256 code bytes |

v2 remains the current writer. For a capacity or semantic change, introduce a new version and retain this decoder. The migration reads and validates v2 into fresh state, copies seeds, serials, issued-ticket cursors, edge assignments, IDs, readers, package order and layouts, then writes a **separate destination** with the new encoder. Reopen the destination, validate it and compare identities, rights and bytes before switching the selected path. Keep the v2 source for rollback. Capacity guards in the codec require this decision when fixed limits change. A checkpoint of the current version uses a locked path and a flushed sibling temporary file followed by atomic replacement. Runtime scheduler, display, graphs and arenas are session resources.

The synthetic fixture at `tests/fixtures/galvram-v2.gal` contains a tree, two packages, a granted reader and atlases at each rank from one through eight with all five scalar types. SHA-256 is `24e15c9eb196dab01528111c9b8c5c776d64298b4e790fe7738fb6fe739182e6`. Run `python -B tests/fixtures/galvram_v2.py` to reconstruct every byte from public constants and compare it with the fixture. Add `--output <new-path>` to create a copy. On 2026-12-03 the November 29 Windows release executable (SHA-256 `fd2e5ebfdf28d336eb5c132a0bfdef91f6c164208530966cf494975948bd5cdd`) opened a temporary copy, returned both packages and all five planes, and reproduced the file byte for byte. The current host device test also checks denied writes, checksum failure and exact re-encoding. Existing hardware tests cover 1D, 2D and 3D atlases, program execution and reopening. The Windows replacement-failure test holds the destination open without delete sharing and verifies the previous checkpoint survives.

## Command and session results

For a single graph or system command, exit 0 means success, exit 1 means a command failure. A graph command emits an `error` field, a DAO command emits `错误`. In a stream, each reply describes its own command. Graph errors allow further commands and do not accumulate into the stream exit code. Noninteractive DAO errors accumulate and produce exit 1 at EOF. Interactive sessions continue after command errors. Startup, I/O and CUDA driver errors travel on stderr and terminate the invocation. The Python external-file commands have their own JSON response contract.

| DAO status | Scope |
| --- | --- |
| 4 FULL | Fixed resource quota such as a package, reader or scheduler slot |
| 10 START_LIMIT | Process launch count or u32 PID exhaustion |
| 13 ADDRESS_EXHAUSTED | Parent has issued all 256 lifetime tickets. Deletion frees the object slot but never reassigns its address |
| 14 NODE_SLOTS_FULL | All 128 node slots, including the root, are live |
| 15 VRAM_EXHAUSTED | The device driver could not allocate the session's math arena or job |

There are eight installed packages, sixteen live processes, up to 256 instructions per scheduler call, and a 64-event circular trace. A scheduler quantum counts instructions rather than elapsed wall time. A nonzero budget wakes eligible waiters. Cancellation applies to ready or waiting processes at command boundaries. PIDs increase within a session and reset on boot. A terminal process slot may be reused by a different PID. The first math command reserves 67,108,864 u32 words plus its job. Following math commands use the same arena.

On 2026-12-03, `cuMemGetInfo_v2` was sampled in one context with two already booted DAO sessions. The first request had one value and the other had 4,194,304 values. Each session added 268,435,456 resident bytes after its first request, and both results were checked. This single sample per transition measures allocation granularity after boot. Timing and a CPU baseline are outside this memory check.

## CUDA ownership and heat

The typed heat pass owns two disjoint, equally sized FP32 fields, a u32 counter and its stencil kernel. Successive time steps alternate the two fields in one stream. A benchmark can read the field and the optional count after completion. The CPU evaluator is in `src/native/heat/reference.rs`. The existing CLI, linear and tiled layouts, analytical checks and parity tests share this operation.

The graph exchange owns both pinned endpoints, the command and result device allocations, and the persistent device state. Upload, kernel and readback run in stream order. Completion permits reusing the pinned endpoints. A failed launch or wait permanently disables replay on that exchange. Drop retries the wait after failure and quarantines endpoints if the driver cannot confirm DMA is finished. Device buffer release requires successful context synchronization because different sessions may have queued raw accesses. Direct pageable copies retain the existing context barrier. Staging uses recorded completion events before reusing a slot. Independent streams with disjoint buffers can submit work without an inter-stream wait. Clients sharing mutable device memory must establish completion before a conflicting access.

## YAE1 and other formats

YAE1 is the stable little-endian interchange for packed opcode/operand cells. Both file runners validate the magic, nonzero dimensions, checked cell limit and exact length before reading the payload. Instruction-level errors remain per-input results. The following three routes are checked against the same fixed status/value/step triples for the four historical atlases at input 7 and for invalid register, division by zero, exhausted steps, invalid address and unknown opcode.

| Route | Representation | Check |
| --- | --- | --- |
| CPU oracle | Decoded opcode/operand pairs | `cpu_oracle_matches_golden_cases` |
| CUDA C++ | Packed YAE1 bytes via normal CLI | `cuda_and_dao_match_golden_cases` |
| DAO Rust/PTX | Two resident u32 instruction planes | Same hardware test, independently submitted DAO commands |

YAENET1 is owned by the neural model converter and its Safetensors interchange. The object-program map is a native experiment input. Neither is a GALVRAM checkpoint.

## Reproduce

Run in the Windows/CUDA profile from the repository root. All volume writes below use temporary synthetic data.

```powershell
cargo test --test galagern_device_host
cargo test --bin yae rejects_unknown_volume_version
cargo test --test yae1_matrix -- --include-ignored
cargo test --test galagern_os -- --ignored --test-threads=1
cargo test --bin yae records_two_resident_math_sessions -- --ignored --nocapture
cargo test --bin yae cuda::native -- --include-ignored --test-threads=1 --nocapture
cargo run --release -- heat2d 32 1
```
