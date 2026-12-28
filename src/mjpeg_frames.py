"""
Read single frames from the 2016 .TLV and 2017 .AVI time-lapse files.

Both are motion-JPEG video: every frame is a complete JPEG stored inside the file, and an index at the end lists
where each one starts. Reading the index and jumping to a frame is much faster than playing the video, and needs no
video software. Files are opened read-only.
"""

import struct


def frame_index(path):
    """Return [(byte offset, byte length), ...], one entry per frame."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        pos, movi, idx = 12, None, None  # 12 = length of the RIFF/AVI file header
        while pos + 8 <= size:
            f.seek(pos)
            head = f.read(12)
            if len(head) < 8:
                break
            name, length = head[:4], struct.unpack("<I", head[4:8])[0]
            if name == b"LIST" and head[8:12] == b"movi":
                movi = pos + 8
            elif name == b"idx1":
                idx = (pos + 8, length)
            if length == 0:
                break
            pos += 8 + length + (length & 1)  # blocks are padded to an even length
        if movi is None or idx is None:
            raise ValueError(f"no frame index in {path}")

        f.seek(idx[0])
        raw = f.read(idx[1])
        entries = [struct.unpack_from("<4sIII", raw, i) for i in range(0, len(raw) - 15, 16)]
        entries = [(off, n) for name, _, off, n in entries if name[2:] in (b"dc", b"db") and n > 0]
        if not entries:
            raise ValueError(f"empty frame index in {path}")
        # Offsets are counted from the 'movi' block in some files and from the start of the file in others
        f.seek(movi + entries[0][0])
        base = movi if f.read(4)[2:] in (b"dc", b"db") else 0
    return [(base + off + 8, n) for off, n in entries]


def read_frame(path, offset, length):
    """Return the JPEG bytes of one frame."""
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(length)
