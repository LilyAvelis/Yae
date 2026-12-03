"""Windows NTFS metadata handles for DAO Deva addresses."""

import ctypes as c
import os
from ctypes import wintypes as w
from contextlib import contextmanager
from functools import lru_cache
from pathlib import PureWindowsPath


kernel = c.WinDLL("kernel32", use_last_error=True)
INVALID_HANDLE = c.c_void_p(-1).value
ATTRIBUTES = 0x80
DELETE = 0x10000
SHARE_ALL = 7
OPEN_EXISTING = 3
BACKUP_SEMANTICS = 0x02000000
OPEN_REPARSE_POINT = 0x00200000
FILE_ID_INFO = 18


class FileIdInfo(c.Structure):
    _fields_ = [("VolumeSerialNumber", c.c_uint64), ("FileId", c.c_ubyte * 16)]


class FileId(c.Union):
    _fields_ = [("short", c.c_int64), ("extended", c.c_ubyte * 16)]


class FileIdDescriptor(c.Structure):
    _fields_ = [("size", w.DWORD), ("type", c.c_int), ("id", FileId)]


class RenameInfo(c.Structure):
    _fields_ = [("flags", w.DWORD), ("root", w.HANDLE),
                ("length", w.DWORD), ("name", w.WCHAR * 1)]


def win(name, result, *arguments):
    function = getattr(kernel, name)
    function.restype = result
    function.argtypes = arguments
    return function


create = win("CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p,
             w.DWORD, w.DWORD, w.HANDLE)
close = win("CloseHandle", w.BOOL, w.HANDLE)
file_info = win("GetFileInformationByHandleEx", w.BOOL, w.HANDLE, c.c_int,
                c.c_void_p, w.DWORD)
open_id = win("OpenFileById", w.HANDLE, w.HANDLE, c.POINTER(FileIdDescriptor),
              w.DWORD, w.DWORD, c.c_void_p, w.DWORD)
final_path = win("GetFinalPathNameByHandleW", w.DWORD, w.HANDLE, w.LPWSTR, w.DWORD, w.DWORD)
volume_name = win("GetVolumeNameForVolumeMountPointW", w.BOOL, w.LPCWSTR, w.LPWSTR, w.DWORD)
set_info = win("SetFileInformationByHandle", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD)


@contextmanager
def owned(handle):
    if handle == INVALID_HANDLE:
        raise c.WinError(c.get_last_error())
    try:
        yield handle
    finally:
        close(handle)


@lru_cache(maxsize=16)
def volume_guid(root):
    buffer = c.create_unicode_buffer(1024)
    if not volume_name(root, buffer, len(buffer)):
        raise c.WinError(c.get_last_error())
    return buffer.value


def identity_for_handle(handle):
    info = FileIdInfo()
    if not file_info(handle, FILE_ID_INFO, c.byref(info), c.sizeof(info)):
        raise c.WinError(c.get_last_error())
    return info.VolumeSerialNumber, bytes(info.FileId)


def file_identity(path):
    root = PureWindowsPath(path).anchor
    with owned(create(path, ATTRIBUTES, SHARE_ALL, None, OPEN_EXISTING,
                      OPEN_REPARSE_POINT, None)) as handle:
        return volume_guid(root), identity_for_handle(handle)[1]


@contextmanager
def open_bound(volume, file_id, access=ATTRIBUTES):
    if len(file_id) != 16:
        raise ValueError("File ID must contain 16 bytes")
    with owned(create(volume, ATTRIBUTES, SHARE_ALL, None, OPEN_EXISTING,
                      BACKUP_SEMANTICS, None)) as root:
        descriptor = FileIdDescriptor()
        descriptor.size = c.sizeof(descriptor)
        descriptor.type = 2  # ExtendedFileIdType
        descriptor.id.extended[:] = file_id
        handle = open_id(root, c.byref(descriptor), access, SHARE_ALL, None,
                         OPEN_REPARSE_POINT)
        if (handle == INVALID_HANDLE and c.get_last_error() in (50, 87)
                and not any(file_id[8:])):
            descriptor.type = 0  # NTFS 64-bit reference, including sequence number.
            descriptor.id.short = int.from_bytes(file_id[:8], "little", signed=True)
            handle = open_id(root, c.byref(descriptor), access, SHARE_ALL, None,
                             OPEN_REPARSE_POINT)
        with owned(handle):
            if identity_for_handle(handle)[1] != file_id:
                raise ValueError("File ID resolved to a different object")
            yield handle


def path_for_handle(handle):
    buffer = c.create_unicode_buffer(512)
    while True:
        needed = final_path(handle, buffer, len(buffer), 0)
        if not needed:
            raise c.WinError(c.get_last_error())
        if needed < len(buffer):
            return buffer.value
        buffer = c.create_unicode_buffer(needed + 1)


def locate(volume, file_id):
    with open_bound(volume, file_id) as handle:
        return path_for_handle(handle)


def move_bound(volume, file_id, destination):
    path = os.path.abspath(destination)
    name = PureWindowsPath(path).name
    if not name or ":" in name:
        raise ValueError("Destination must be a file path")
    encoded = path.encode("utf-16-le", "surrogatepass")
    offset = RenameInfo.name.offset
    buffer = c.create_string_buffer(max(c.sizeof(RenameInfo), offset + len(encoded) + 2))
    header = RenameInfo.from_buffer(buffer)
    header.length = len(encoded)
    c.memmove(c.addressof(buffer) + offset, encoded, len(encoded))
    with open_bound(volume, file_id) as bound:
        source = path_for_handle(bound)
        expected = identity_for_handle(bound)
    # Compare exact names so a case-only rename still reaches NTFS. The handle
    # reports an extended path even when the caller uses a regular drive path.
    extended = path if path.startswith('\\\\?\\') else (
        '\\\\?\\UNC\\' + path[2:] if path.startswith('\\\\') else '\\\\?\\' + path)
    # NTFS admits rename on a path-opened handle. Verify the reopened object
    # before mutating it, even if another process reused the source path.
    with owned(create(source, ATTRIBUTES | DELETE, SHARE_ALL, None, OPEN_EXISTING,
                      OPEN_REPARSE_POINT, None)) as handle:
        if identity_for_handle(handle) != expected:
            raise ValueError("Source changed while opening it for a move")
        if path_for_handle(handle) == extended:
            return extended
        # FileRenameInfo with zero flags rejects existing targets and cross-volume moves.
        if not set_info(handle, 3, buffer, len(buffer)):
            raise c.WinError(c.get_last_error())
        try:
            return path_for_handle(handle)
        except OSError:
            return extended  # NTFS has already committed the rename.
