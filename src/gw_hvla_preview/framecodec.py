"""Task-conditional code for a quantized observation. Uses the same cached
motion dictionary at both ends. Entropy coding only, never changes a coordinate.
A message is exactly one byte-delimited payload for an already known task.
"""

import numpy as np
from collections import Counter
from .geo import T, SCALE, encode_repr, decode_repr


def zz(n):
    n = int(n)
    return 2 * n if n >= 0 else -1 - 2 * n


def unzz(x):
    return x // 2 if x % 2 == 0 else -1 - x // 2


class Writer:
    def __init__(self):
        self.buf = 0
        self.n = 0

    def put(self, u, w):
        n = int(u)
        if w < 0 or n < 0 or n >= 1 << w:
            raise ValueError("invalid symbol")
        self.buf |= n << self.n
        self.n += w

    def gamma(self, x):
        v = int(x) + 1
        if v < 1:
            raise ValueError("negative gamma input")
        k = v.bit_length() - 1
        self.put(1 << k, k + 1)
        self.put(v - (1 << k), k)

    def finish(self):
        return self.buf.to_bytes((self.n + 7) // 8, "little")


class Reader:
    def __init__(self, buf):
        if not (1 <= len(buf) <= 1024):
            raise ValueError("packet length")
        self.x = int.from_bytes(buf, "little")
        self.n = len(buf) * 8

    def get(self, w):
        if w < 0 or w > self.n:
            raise ValueError("missing codeword")
        r = self.x & ((1 << w) - 1)
        self.x >>= w
        self.n -= w
        return r

    def gamma(self):
        k = 0
        while not self.get(1):
            k += 1
            if k > 35:
                raise ValueError("overflow")
        return (1 << k) - 1 + self.get(k)

    def finish(self):
        if self.x or self.n > 7:
            raise ValueError("invalid padding")


class FrameCodec:
    def __init__(self, task, F):
        self.task = task
        self.scale = SCALE.copy() if task in T else np.full(F.shape[1], 20000.0)
        x = np.rint(F * self.scale).astype(np.int64)
        if task in ("shake_bottle", "shake_bottle_horizontally"):
            # The bottle profile resides at the encoder. Only the optional
            # one-byte correction crosses the internal interface.
            x[:, 3:6] = 0
            x[:, 9] = 0
        if len(x) < 2 or not np.isfinite(F).all():
            raise ValueError("no codebook")
        self.n = x.shape[1]
        self.common = []
        self.fields = []
        for j, col in enumerate(x.T.tolist()):
            counts = Counter(col)
            vals = sorted(counts, key=lambda v: (-counts[v], v))
            if len(vals) == 1:
                self.common.append((j, vals[0]))
                continue
            if len(vals) <= 8:
                # Frequently seen low-cardinality categories. Keep an
                # escape for a shape absent from the demonstrations.
                self.fields.append((j, tuple(vals), len(vals).bit_length(), vals[0]))
            else:
                lo, hi = min(vals), max(vals)
                b = (hi - lo + 1).bit_length()
                self.fields.append((j, (), b, (hi + lo) // 2))
        self.slot = max(1, (len(self.common) - 1).bit_length())

    def pack(self, legacy):
        f = decode_repr(legacy)
        if len(f) != self.n:
            raise ValueError("incorrect task dimensions")
        v = np.rint(f * self.scale).astype(np.int64).tolist()
        b = Writer()
        b.put(0, 1)
        diff = [(idx, v[j] - x) for idx, (j, x) in enumerate(self.common) if v[j] != x]
        if self.common:
            b.gamma(len(diff))
            for j, d in diff:
                b.put(j, self.slot)
                b.gamma(zz(d))
        for j, vals, w, c in self.fields:
            val = v[j]
            if vals:
                if val in vals:
                    b.put(vals.index(val), w)
                else:
                    b.put(len(vals), w)
                    b.gamma(zz(val - c))
            else:
                adj = zz(val - c)
                lim = (1 << w) - 1
                b.put(min(adj, lim), w)
                if adj >= lim:
                    b.gamma(adj - lim)
        out = b.finish()
        # Literal escape includes its marker. Never re-quantize input.
        return out if len(out) <= len(legacy) else b"\x01" + legacy

    def unpack(self, wire):
        raw, n = self._prefix(wire)
        if n != len(wire):
            raise ValueError("unexpected refinement")
        return raw

    def _prefix(self, wire):
        r = Reader(wire)
        if r.get(1):
            if wire[0] != 1:
                raise ValueError("unknown frame mode")
            if self.task in T:
                length = 2 * self.n
            else:
                # The variable-length legacy escape has a two-bit size tag
                # for each value, plus padding to avoid a legacy ambiguity.
                if len(wire) < 3 or wire[1] != 0xC1 or wire[2] != self.n:
                    raise ValueError("literal header")
                length = 2 + (self.n + 3) // 4
                if len(wire) < length + 1:
                    raise ValueError("short literal")
                length += sum(
                    (0, 1, 2, 4)[(wire[3 + j // 4] >> (2 * (j % 4))) & 3] for j in range(self.n)
                )
                if length == 22:
                    length += 1
            if len(wire) < 1 + length:
                raise ValueError("short literal")
            raw = wire[1 : 1 + length]
            f = decode_repr(raw)
            if len(f) != self.n or encode_repr(f, self.task) != raw:
                raise ValueError("bad literal")
            return raw, 1 + length
        v = [0] * self.n
        if self.common:
            for j, c in self.common:
                v[j] = c
            n = r.gamma()
            if n > len(self.common):
                raise ValueError("too many exceptions")
            prev = -1
            for _ in range(n):
                slot = r.get(self.slot)
                if not prev < slot < len(self.common):
                    raise ValueError("invalid exception")
                prev = slot
                j, c = self.common[slot]
                v[j] = c + unzz(r.gamma())
        for j, vals, w, c in self.fields:
            x = r.get(w)
            if vals:
                if x > len(vals):
                    raise ValueError("invalid category")
                v[j] = vals[x] if x < len(vals) else c + unzz(r.gamma())
            else:
                u = x if x < (1 << w) - 1 else x + r.gamma()
                v[j] = c + unzz(u)
        pad = r.n % 8
        if r.get(pad):
            raise ValueError("padding bits")
        n = len(wire) - r.n // 8
        if max(map(abs, v)) > (32760 if self.task in T else 2000000000):
            raise ValueError("coordinate range")
        return encode_repr(np.asarray(v, dtype=float) / self.scale, self.task), n

    def split(self, packet):
        """One externally delimited byte string, split without metadata."""
        _, n = self._prefix(packet)
        extra = packet[n:]
        step = (
            1 if self.task in ("handover_block", "shake_bottle", "shake_bottle_horizontally") else 3
        )
        if len(extra) % step or len(extra) > (1 if step == 1 else 6):
            raise ValueError("refinement size")
        return packet[:n], [extra[i : i + step].hex() for i in range(0, len(extra), step)]

    def packet(self, wire, codes):
        packet = wire + bytes.fromhex("".join(codes))
        if self.split(packet) != (wire, codes):
            raise ValueError("transport framing")
        return packet

    def decode_motion(self, m, packet, exclude=-1):
        wire, extra = self.split(packet)
        return self.replay_motion(m, wire, extra, exclude)

    def transmit(self, f):
        # Encoder-only height profile. It may generate a correction once
        # the coarse motion has identified an approach. The trajectory
        # decoder receives just the restored base and accepted side codes.
        scene = decode_repr(encode_repr(f, self.task))
        profile = None
        if self.task in ("shake_bottle", "shake_bottle_horizontally"):
            profile = scene[3:6].copy()
            scene[3:6] = 0.0
            scene[9] = 0.0
        raw = encode_repr(scene, self.task)
        wire = self.pack(raw)
        recv = self.unpack(wire)
        if recv != raw:
            raise ValueError("feature transport mismatch")
        return (
            decode_repr(recv),
            profile,
            dict(code=raw.hex(), payload=wire.hex(), literal=bool(wire[0] & 1)),
        )

    def replay_motion(self, model, wire, corrections, exclude=-1):
        """Verify the whole geometric path without any RGB-D available."""
        from .terminal import finish

        legacy = self.unpack(wire)
        f = decode_repr(legacy)
        if self.task == "handover_block":
            from .wristguard import replay

            y = replay(model, f, corrections, exclude=exclude)
        elif self.task in ("shake_bottle", "shake_bottle_horizontally"):
            y = model.replay(legacy, corrections, exclude)
        else:
            y, meta = model.plan(f, exclude)
            if corrections:
                from .residual import apply_updates

                y, accepted = apply_updates(y, corrections)
                if accepted != corrections:
                    raise ValueError("invalid refinement list")
        return finish(self.task, y, f)
