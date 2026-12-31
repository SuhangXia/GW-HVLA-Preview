"""Little endian sparse descriptor codec. Lossless with respect to the 50-microunit lattice."""

import struct
import numpy as np


def encode(g):
    v = np.asarray(g, dtype=np.float64).ravel()
    if not (10 <= len(v) <= 127 and np.isfinite(v).all() and abs(v).max() <= 100000):
        raise ValueError("invalid contact frame")
    q = np.rint(v * 20000).astype(np.int64)
    # Most transmitted scalars are small distances, object angles or binary flags.
    # Tag 0 encodes zero; 1 selects a one-byte code; 2 and 3 use 16 and 32 bits.
    tag = bytearray((len(q) + 3) // 4)
    payload = bytearray()
    for j, x in enumerate(q.tolist()):
        if x == 0:
            continue
        if x in (20000, -20000):
            b = 1
            payload.append(127 if x > 0 else 128)
        elif -127 <= x <= 126:
            b = 1
            payload.extend(struct.pack("b", x))
        elif -32768 <= x <= 32767:
            b = 2
            payload.extend(struct.pack("<h", x))
        else:
            b = 3
            payload.extend(struct.pack("<i", x))
        tag[j // 4] |= b << ((j % 4) * 2)
    buf = bytes([0xC1, len(q)]) + bytes(tag) + bytes(payload)
    # Avoid the 22 byte legacy layout used for the original 8 tasks.
    if len(buf) == 22:
        buf += bytes([0])
    return buf


def decode(buf):
    if buf[0] != 0xC1 or not 10 <= buf[1] <= 127:
        raise ValueError("invalid frame tag")
    n = buf[1]
    i = 2 + (n + 3) // 4
    out = np.empty(n, dtype=np.float64)
    for j in range(n):
        b = (buf[2 + j // 4] >> ((j % 4) * 2)) & 3
        if b == 0:
            x = 0
        elif b == 1:
            x = buf[i]
            i += 1
            x = 20000 if x == 127 else (-20000 if x == 128 else (x if x < 128 else x - 256))
        elif b == 2:
            x = struct.unpack_from("<h", buf, i)[0]
            i += 2
        else:
            x = struct.unpack_from("<i", buf, i)[0]
            i += 4
        out[j] = x
    if i != len(buf) and not (i == 22 and buf[i:] == bytes([0])):
        raise ValueError("frame length")
    return out / 20000.0
