"""Upload a YAE1 file as-is and run its cells on an NVIDIA GPU."""

import argparse
import ctypes as c
import os
import shutil
import struct
from pathlib import Path

U32 = c.c_uint32
DevicePtr = c.c_uint64
Handle = c.c_void_p


def api(library, name, *argtypes):
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = c.c_int

    def call(*args):
        code = function(*args)
        if code:
            raise RuntimeError(f"{name} failed ({code})")

    return call


def compile_kernel():
    toolkit = os.environ.get("CUDA_PATH")
    if not toolkit:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("CUDA Toolkit not found. Set CUDA_PATH.")
        toolkit = Path(nvcc).parent.parent
    binary_dir = Path(toolkit) / "bin"
    candidates = sorted(binary_dir.rglob("nvrtc64_*.dll"), reverse=True)
    if not candidates:
        raise RuntimeError(f"NVRTC not found under {binary_dir}")
    dll_path = candidates[0]
    with os.add_dll_directory(str(dll_path.parent)):
        rtc = c.WinDLL(str(dll_path))
        program = Handle()
        handle_pointer = c.POINTER(Handle)
        source = Path(__file__).with_name("execute.cu").read_bytes()
        api(rtc, "nvrtcCreateProgram", handle_pointer, c.c_char_p, c.c_char_p,
            c.c_int, Handle, Handle)(c.byref(program), source, b"execute.cu", 0, None, None)
        try:
            option = (c.c_char_p * 1)(b"--gpu-architecture=compute_120")
            try:
                api(rtc, "nvrtcCompileProgram", Handle, c.c_int,
                    c.POINTER(c.c_char_p))(program, 1, option)
            except RuntimeError as error:
                size = c.c_size_t()
                api(rtc, "nvrtcGetProgramLogSize", Handle,
                    c.POINTER(c.c_size_t))(program, c.byref(size))
                log = c.create_string_buffer(size.value)
                api(rtc, "nvrtcGetProgramLog", Handle, Handle)(program, log)
                raise RuntimeError(log.value.decode(errors="replace")) from error
            size = c.c_size_t()
            api(rtc, "nvrtcGetPTXSize", Handle,
                c.POINTER(c.c_size_t))(program, c.byref(size))
            ptx = c.create_string_buffer(size.value)
            api(rtc, "nvrtcGetPTX", Handle, Handle)(program, ptx)
            return ptx
        finally:
            api(rtc, "nvrtcDestroyProgram", handle_pointer)(c.byref(program))


def atlas_cells(header):
    if len(header) < 12:
        raise ValueError("Incomplete YAE1 header")
    magic, width, height = struct.unpack_from("<4sII", header)
    cells = width * height
    if magic != b"YAE1" or not 1 <= cells <= 1_048_576:
        raise ValueError("Invalid YAE1 magic or dimensions")
    return cells


def read_atlas(path):
    with path.open("rb") as file:
        header = file.read(12)
        length = 8 * atlas_cells(header)
        if os.fstat(file.fileno()).st_size != length + 12:
            raise ValueError("YAE1 dimensions do not match file length")
        payload = file.read(length + 1)
        if len(payload) != length:
            raise ValueError("YAE1 file length changed during read")
        return header + payload


def execute(file_bytes, values):
    cell_count = atlas_cells(file_bytes)
    if len(file_bytes) != 12 + cell_count * 8:
        raise ValueError("YAE1 dimensions do not match file length")
    if cell_count > 1_048_576 or not 1 <= len(values) <= 65_536:
        raise ValueError("Prototype limit is 1,048,576 cells and 65,536 inputs")
    if any(not 0 <= value < 2**32 for value in values):
        raise ValueError("Inputs must fit in unsigned 32-bit integers")

    ptx = compile_kernel()
    cuda = c.WinDLL("nvcuda.dll")
    api(cuda, "cuInit", U32)(0)
    device = c.c_int()
    api(cuda, "cuDeviceGet", c.POINTER(c.c_int), c.c_int)(c.byref(device), 0)
    context = Handle()
    handle_pointer = c.POINTER(Handle)
    api(cuda, "cuCtxCreate_v2", handle_pointer, U32, c.c_int)(c.byref(context), 0, device)
    try:
        module = Handle()
        api(cuda, "cuModuleLoadData", handle_pointer, Handle)(c.byref(module), ptx)
        kernel = Handle()
        api(cuda, "cuModuleGetFunction", handle_pointer, Handle,
            c.c_char_p)(c.byref(kernel), module, b"execute")
        alloc = api(cuda, "cuMemAlloc_v2", c.POINTER(DevicePtr), c.c_size_t)
        upload = api(cuda, "cuMemcpyHtoD_v2", DevicePtr, Handle, c.c_size_t)
        file_buffer, input_buffer, output_buffer = DevicePtr(), DevicePtr(), DevicePtr()
        inputs = (U32 * len(values))(*values)
        output = (U32 * (3 * len(values)))()
        alloc(c.byref(file_buffer), len(file_bytes))
        alloc(c.byref(input_buffer), c.sizeof(inputs))
        alloc(c.byref(output_buffer), c.sizeof(output))
        upload(file_buffer, c.create_string_buffer(file_bytes), len(file_bytes))
        upload(input_buffer, inputs, c.sizeof(inputs))
        cells, count = U32(cell_count), U32(len(values))
        arguments = (Handle * 5)(*(c.addressof(arg) for arg in (
            file_buffer, cells, input_buffer, output_buffer, count,
        )))
        launch = api(cuda, "cuLaunchKernel", Handle, U32, U32, U32, U32, U32, U32,
                     U32, Handle, handle_pointer, handle_pointer)
        launch(kernel, (len(values) + 127) // 128, 1, 1, 128, 1, 1, 0, None, arguments, None)
        api(cuda, "cuMemcpyDtoH_v2", Handle, DevicePtr, c.c_size_t)(
            output, output_buffer, c.sizeof(output))
        return [tuple(output[i:i + 3]) for i in range(0, len(output), 3)]
    finally:
        api(cuda, "cuCtxDestroy_v2", Handle)(context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="write the four-cell example")
    demo.add_argument("file", type=Path)
    run = commands.add_parser("run", help="run a file with one GPU thread per input")
    run.add_argument("file", type=Path)
    run.add_argument("inputs", metavar="input", nargs="+", type=int)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            # ADD 1, JLT10 back to cell (0,0), MUL 2, HALT.
            with args.file.open("xb") as target:
                target.write(struct.pack("<4s10I", b"YAE1", 2, 2, 1, 1, 3, 0, 2, 2, 0, 0))
            return 0
        results = execute(read_atlas(args.file), args.inputs)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    messages = {0: "ok", 1: "step limit", 2: "bad header", 3: "invalid cell address",
                4: "unknown opcode", 5: "invalid register", 6: "division by zero"}
    for input_value, (status, value, steps) in zip(args.inputs, results):
        print(f"{input_value} -> {value} ({steps} steps, {messages[status]})")
    return int(any(status for status, _, _ in results))


if __name__ == "__main__":
    raise SystemExit(main())
