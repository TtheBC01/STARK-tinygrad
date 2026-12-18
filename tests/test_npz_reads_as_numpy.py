"""A file the verifier accepts is one numpy reads the same.

The verifier reads the public input and output from ``io.npz`` with its own
reader, and a person looks at the same file with numpy. An ``.npz`` is a zip
archive of ``.npy`` files, and both formats leave room for a file that two
readers read differently: two directories, a member twice, a name in an extra
field, a header key given twice, bytes in front that numpy takes for a pickle.
With such a file the verifier would check one output while the person is
shown another.

So the reader takes only the layout numpy writes. These tests hold it to
that from outside: they alter an honest file in the ways the formats allow,
at random from a fixed seed, and whenever the verifier still accepts the
proof, numpy must read from the file exactly the values that were proved.

Each test runs twice: on a model whose input is int8, and on one whose input
is token ids, an int32 array.

``STARK_TINYGRAD_NPZ_CASES`` sets how many files are tried. The audit of
December 2026 ran 750,000 against the reader as it is now and found none;
the same generator found 137 that numpy read differently in 30,000 against
the reader as it was before. See docs/SOUNDNESS_AUDIT.md.
"""

import collections
import io
import json
import os
import pickle
import random
import struct
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from tinygrad import Tensor

import stark_tinygrad as st

CASES = int(os.environ.get("STARK_TINYGRAD_NPZ_CASES", "4000"))
NUMBERS = [0, 1, 2, 8, 20, 45, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF, 0x10000,
           0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF]  # fmt: skip


VOCAB = 1000


@pytest.fixture(scope="module", params=["int8", "ids"])
def proved(request, prover_binary, tmp_path_factory):
    """A small model's commitment, its honest ``io.npz`` and a proof: a
    dense layer on int8, or an embedding of token ids and a dense layer."""
    root = tmp_path_factory.mktemp("npz")
    prover = st.Prover(prover_binary)
    rng = np.random.default_rng(7)
    layer = st.LinearParams(
        rng.integers(-128, 128, (10, 24), dtype=np.int8), np.zeros(10, dtype=np.int32), 7
    )
    if request.param == "int8":

        def model(x):
            return st.linear(x, layer)

        description = st.export(model, 24)
        x = Tensor(rng.integers(-128, 128, 24, dtype=np.int8))
    else:
        rows = rng.integers(-128, 128, (VOCAB, 4), dtype=np.int8)

        def model(ids):
            return st.linear(st.flatten(st.embedding(ids, rows)), layer)

        description = st.export(model, (6,), vocab=VOCAB)
        ids = rng.integers(0, VOCAB, 6).astype(np.int32)
        ids[:2] = [0, VOCAB - 1]
        x = Tensor(ids)
    commitment = st.setup(description, root / "model", prover=prover, parameters="insecure-test")
    _, witness = st.run(model, x, description)
    proof = st.prove(description, witness, root / "model", root / "run", prover=prover)
    said = json.loads(commitment.read_text())
    names = said["public_input"]["name"], said["public_output"]["name"]
    return Proved(prover, commitment, proof, root, (root / "run" / "io.npz").read_bytes(), names)


class Proved:
    def __init__(self, prover, commitment, proof, root, honest, names):
        self.prover, self.commitment, self.proof, self.root = prover, commitment, proof, root
        self.honest, self.names = honest, names
        with np.load(io.BytesIO(honest)) as arrays:
            self.good = {name: arrays[name] for name in names}

    def accepts(self, data, tag):
        path = self.root / f"io-{tag}.npz"
        path.write_bytes(data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", st.InsecureParametersWarning)
            result = self.prover.verify(self.commitment, path, self.proof)
        assert result.returncode in (0, 1), result.stderr
        return result.returncode == 0, path

    def numpy_reads(self, path, **how):
        """'same', or how what numpy shows differs from what was proved."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # An archive, or with pickles allowed whatever the pickle holds.
                arrays = np.load(path, **how)
                try:
                    got = {name: arrays[name] for name in self.names}
                    more = sorted(set(getattr(arrays, "files", arrays)) - set(self.names))
                finally:
                    getattr(arrays, "close", lambda: None)()
        except Exception as error:  # noqa: BLE001
            return f"fails: {type(error).__name__}: {error}"[:90]
        for name, value in got.items():
            want = self.good[name]
            if not isinstance(value, np.ndarray) or value.dtype != want.dtype:
                return f"other: {name} is not a {want.dtype} array"
            if value.shape != want.shape or not np.array_equal(value, want):
                return f"other: {name} is {value.tolist()[:4]}"
        return f"more keys: {more}" if more else "same"


# ------------------------------------------------------------ .npy members


def padded(text, width=2, align=64):
    return text + " " * ((align - (8 + width + len(text) + 1) % align) % align) + "\n"


def raw_npy(header, body, major=1, minor=0, width=None, length=None, magic=b"\x93NUMPY"):
    width = width or (2 if major == 1 else 4)
    n = (len(header) if length is None else length) % (1 << (8 * width))
    return magic + bytes([major, minor]) + n.to_bytes(width, "little") + header + body


def descr(a):
    """How numpy writes the array's type in a header: '|i1' or '<i4'."""
    return repr(a.dtype.str)


def honest_npy(a):
    text = "{'descr': %s, 'fortran_order': False, 'shape': (%d,), }" % (descr(a), len(a))
    return raw_npy(padded(text).encode(), a.tobytes())


DESCRS = {
    "'|i1'": ["'|u1'", "'<i1'", "'>i1'", "'=i1'", "'i1'", "'int8'", "'b'", "'B'", "'|b1'", "'<i2'",
              "'|S1'", "'|i1 '", '"|i1"', "b'|i1'", "'|i1' ''", "'\\x7ci1'", "('|i1')",
              "[('f','|i1')]", "'|i1', 'descr': '|u1'", "'|u1', 'descr': '|i1'", "'|I1'", "'|V1'",
              "'?'"],
    "'<i4'": ["'<u4'", "'>i4'", "'=i4'", "'i4'", "'int32'", "'i'", "'l'", "'<i8'", "'<i2'", "'<f4'",
              "'|i1'", "'|S4'", "'<i4 '", '"<i4"', "b'<i4'", "'<i4' ''", "'\\x3ci4'", "('<i4')",
              "[('f','<i4')]", "'<i4', 'descr': '<u4'", "'<u4', 'descr': '<i4'", "'<I4'", "'|V4'"],
}  # fmt: skip
ORDERS = ["True", "0", "1", "not True", "(False)", "False, 'fortran_order': True",
          "True, 'fortran_order': False", "None", "bool()"]  # fmt: skip


def shapes(n):
    return [f"({n})", f"{n}", f"({n},1)", f"(1,{n})", f"[{n}]", f"(0{n},)", f"(+{n},)", f"({n}L,)",
            f"(0x{n:x},)", "()", f"({n - 1},)", f"({n + 1},)", f"({n},)+()", f"({n // 2},2)",
            f"({n},), 'shape': ({n - 1},)", f"({n - 1},), 'shape': ({n},)", f"(({n}),)", f"({n}.0,)",
            f"({n}_0,)", f"(-{n},)", f"({n},1,1)", f"({n},)#", f"(\n{n},)"]  # fmt: skip


def altered_npy(rng, a, b):
    """A member not written the way numpy writes one, whose body may hold
    ``a`` (proved), ``b`` (not), or both."""
    n, size = len(a), a.nbytes
    parts = {"descr": descr(a), "fortran_order": "False", "shape": f"({n},)"}
    how = rng.randrange(8)
    if how == 0:
        parts["descr"] = rng.choice(DESCRS[descr(a)])
    elif how == 1:
        parts["fortran_order"] = rng.choice(ORDERS)
    elif how == 2:
        parts["shape"] = rng.choice(shapes(n))
    keys = list(parts)
    if rng.random() < 0.3:
        rng.shuffle(keys)
    quote = rng.choice(("'", "'", "'", '"'))
    comma, colon = rng.choice((", ", ", ", ",", " , ", ",\n")), rng.choice((": ", ": ", ":", " : "))
    text = "{" + comma.join(f"{quote}{k}{quote}{colon}{parts[k]}" for k in keys)
    text += rng.choice((", }", ", }", "}", ",}", ", } ", ", }#", ", } {}", ", 'x': 1, }", ", **{}}"))
    if how == 3:
        text = rng.choice(("dict(%s)", " %s", "(%s)", "%s\n", "%s\x00", "%s;", "%s or 1")) % text
    if how == 4:
        for _ in range(rng.randrange(1, 4)):
            i, c = rng.randrange(len(text) + 1), rng.choice("{}(),:'\" \t\n0123456789|<>=iubLTF\\#\x00\xff")
            text = text[:i] + rng.choice((c + text[i:], text[i + 1 :], c + text[i + 1 :]))
    major, minor = rng.choice(((1, 0),) * 6 + ((2, 0), (3, 0), (1, 1), (2, 1), (0, 0), (4, 0)))
    width = (2 if major == 1 else 4) if rng.random() < 0.9 else rng.choice((2, 4))
    header = rng.choice((padded(text, width), padded(text, width), padded(text, width, 16), text))
    header = header.encode("latin1", "replace")
    both = a.tobytes() + b.tobytes()
    body = rng.choice(
        (a.tobytes(),) * 3 + (b.tobytes(), both, both[size:] + both[:size], both[: size - 1])
    )
    length = None
    if how == 5:
        length = len(header) + rng.choice((-1, 1, len(body), -len(header), 64, n, -n))
    if how == 6:
        # A header whose stated length takes in a body and a second header.
        header += b.tobytes() + padded(header.decode("latin1").strip()).encode("latin1")
    magic = b"\x93NUMPY" if how != 7 else rng.choice((b"\x93NUMPy", b"NUMPY\x93", b"\x93numpy"))
    return raw_npy(header, body, major, minor, width, length, magic)


# ---------------------------------------------------------------- archives

LOCAL = ("ver", "flags", "method", "time", "date", "crc", "csize", "usize", "nlen", "xlen")
CENTRAL = ("made", "ver", "flags", "method", "time", "date", "crc", "csize", "usize", "nlen", "xlen",
           "clen", "disk", "iattr", "eattr", "off")  # fmt: skip
WIDTH = {"crc": 32, "csize": 32, "usize": 32, "eattr": 32, "off": 32}


class Member:
    """One member of an archive, and every way it departs from numpy's."""

    def __init__(self, name, data):
        self.name, self.data = name, data
        self.own_name = None  # the name in its own header, if another
        self.method, self.flags, self.stored = 0, 0, None
        self.own_extra, self.extra, self.comment, self.gap = b"", b"", b"", b""
        self.own_wide = True  # numpy writes the lengths in a zip64 field
        self.wide = ()  # what the directory gives in a zip64 field
        self.own_fields, self.fields = {}, {}
        self.descriptor = False
        self.listed = True
        self.points_at = None  # another member, whose place the directory gives
        self.second_place = None  # another member, in a second zip64 field

    def payload(self):
        if self.stored is not None:
            return self.stored
        if self.method == 8:
            squeeze = zlib.compressobj(6, zlib.DEFLATED, -15)
            return squeeze.compress(self.data) + squeeze.flush()
        return self.data


def files_part(members, front=b""):
    out, at = bytearray(front), {}
    for m in members:
        at[id(m)] = len(out)
        payload, name = m.payload(), m.name if m.own_name is None else m.own_name
        f = dict(ver=45, flags=m.flags, method=m.method, time=0, date=0x21, crc=zlib.crc32(m.data),
                 csize=len(payload), usize=len(m.data), nlen=len(name))  # fmt: skip
        extra = m.own_extra
        if m.own_wide:
            extra = struct.pack("<HHQQ", 1, 16, f["usize"], f["csize"]) + extra
            f["csize"] = f["usize"] = 0xFFFFFFFF
        if m.descriptor:
            f["crc"] = f["csize"] = f["usize"] = 0
        f["xlen"] = len(extra)
        f.update(m.own_fields)
        out += struct.pack("<4s5H3I2H", b"PK\3\4", *(f[k] % (1 << WIDTH.get(k, 16)) for k in LOCAL))
        out += name + extra + payload
        if m.descriptor:
            out += struct.pack("<4s3I", b"PK\7\x08", zlib.crc32(m.data), len(payload), len(m.data))
        out += m.gap
    return bytes(out), at


def directory_part(members, at, shift=0):
    out, count = bytearray(), 0
    for m in members:
        if not m.listed:
            continue
        count += 1
        payload, target = m.payload(), m if m.points_at is None else m.points_at
        f = dict(made=45 | 3 << 8, ver=45, flags=m.flags, method=m.method, time=0, date=0x21,
                 crc=zlib.crc32(m.data), csize=len(payload), usize=len(m.data), nlen=len(m.name),
                 clen=len(m.comment), disk=0, iattr=0, eattr=0o600 << 16, off=at[id(target)] + shift)  # fmt: skip
        numbers = b""
        for k in ("usize", "csize", "off"):
            if k in m.wide:
                numbers += struct.pack("<Q", f[k])
                f[k] = 0xFFFFFFFF
        extra = struct.pack("<HH", 1, len(numbers)) + numbers if m.wide else b""
        if m.second_place is not None:
            extra += struct.pack("<HHQ", 1, 8, at[id(m.second_place)] + shift)
        extra += m.extra
        f["xlen"] = len(extra)
        f.update(m.fields)
        out += struct.pack("<4s6H3I5H2I", b"PK\1\2", *(f[k] % (1 << WIDTH.get(k, 16)) for k in CENTRAL))
        out += m.name + extra + m.comment
    return bytes(out), count


def end_record(count, size, start, comment=b"", here=None, disk=0, first=0):
    here = count if here is None else here
    return struct.pack("<4s4H2LH", b"PK\5\6", disk, first, here & 0xFFFF, count & 0xFFFF,
                       size & 0xFFFFFFFF, start & 0xFFFFFFFF, len(comment)) + comment  # fmt: skip


def end64(count, size, start, at, disks=1):
    record = struct.pack("<4sQHHLLQQQQ", b"PK\6\6", 44, 45, 45, 0, 0, count, count, size, start)
    return record + struct.pack("<4sLQL", b"PK\6\7", 0, at, disks)


class Maker:
    """Altered copies of one honest archive."""

    def __init__(self, proved, seed):
        self.rng = random.Random(seed)
        self.honest, self.names, self.good = proved.honest, proved.names, proved.good

    def other(self, a):
        b = a.copy()
        for _ in range(self.rng.choice((1, 1, 2, len(b)))):
            b[self.rng.randrange(len(b))] ^= b.dtype.type(self.rng.randrange(1, 128))
        return b

    def name_for(self, key):
        k = key.encode()
        return self.rng.choice(
            (k + b".npy",) * 4
            + (k, k + b".NPY", k + b".npy.npy", k + b".npy\0", k + b"\0.npy", b"./" + k + b".npy")
            + (k.upper() + b".npy", k + b".npy/", b"/" + k + b".npy", b"x/../" + k + b".npy")
            + (k + b" .npy", k + b".npz", k + b"\\.npy", k + b".npy\xff", b"a/" + k + b".npy")
        )

    def extra_field(self, m, others):
        rng, kind = self.rng, self.rng.randrange(7)
        if kind == 0:
            return struct.pack("<HH", rng.choice((1, 0x5455, 0x7875, 0xFFFF, 0)), 0)
        if kind == 1:  # a field that gives the member another name
            name = rng.choice([o.name for o in others] + [n.encode() + b".npy" for n in self.names])
            return struct.pack("<HHBI", 0x7075, 5 + len(name), 1, zlib.crc32(m.name)) + name
        if kind == 2:
            return struct.pack("<HHQ", 1, 8, rng.choice(NUMBERS))
        if kind == 3:
            return struct.pack("<HHQQQ", 1, 24, len(m.data), len(m.data), rng.choice(NUMBERS))
        if kind == 4:
            return struct.pack("<HH", 1, rng.choice((1, 4, 7, 9, 0xFFFF))) + bytes(rng.randrange(12))
        if kind == 5:
            return bytes(rng.randrange(256) for _ in range(rng.randrange(1, 9)))
        return struct.pack("<HH", 0x5455, 5) + b"\1\0\0\0\0"

    def oddity(self, m, members):
        rng, k = self.rng, self.rng.randrange(16)
        others = [o for o in members if o is not m] or [m]
        if k == 0:
            m.method = 8
        elif k == 1:
            m.method, m.stored = rng.choice((8, 12, 93, 99, 1, 0xFFFF)), m.data
        elif k == 2:
            m.flags = rng.choice((1, 2, 8, 0x40, 0x800, 0x808, 0x2000, 0xFFFF))
        elif k == 3:
            m.own_wide = False
        elif k == 4:
            m.wide = rng.choice((("usize", "csize"), ("off",), ("usize", "csize", "off"), ("csize",)))
        elif k == 5:
            m.extra += self.extra_field(m, others)
        elif k == 6:
            m.own_extra += self.extra_field(m, others)
        elif k == 7:
            m.comment = rng.choice((b"x", b"PK\5\6" + bytes(18)))
        elif k == 8:
            m.own_name = rng.choice((rng.choice(others).name, self.name_for(rng.choice(self.names))))
        elif k == 9:
            m.fields[rng.choice(CENTRAL)] = rng.choice(NUMBERS)
        elif k == 10:
            m.own_fields[rng.choice(LOCAL)] = rng.choice(NUMBERS)
        elif k == 11:
            m.descriptor, m.flags = True, m.flags | 8
        elif k == 12:
            m.points_at = rng.choice(others)
        elif k == 13:
            m.listed = False
        elif k == 14:  # two zip64 fields that give one entry two places
            m.wide, m.second_place = ("off",), rng.choice(others)
        else:
            m.gap = bytes(rng.randrange(1, 40))

    def members(self, honest=True, plain=False):
        """The proved arrays, or others in their place, and often more
        members under names that could be taken for theirs."""
        rng = self.rng
        pairs = [(name, self.good[name], self.other(self.good[name])) for name in self.names]
        members = [
            Member(name.encode() + b".npy", honest_npy(good if honest or i == 0 else bad))
            for i, (name, good, bad) in enumerate(pairs)
        ]
        if plain:
            return members
        for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
            name, good, bad = rng.choice(pairs)
            data = (honest_npy(bad), honest_npy(bad), honest_npy(good), altered_npy(rng, good, bad))
            name = self.name_for(name) if rng.random() < 0.9 else b"zz.npy"
            members.append(Member(name, rng.choice(data)))
        if rng.random() < 0.2:
            i = rng.randrange(len(pairs))
            members[i].data = altered_npy(rng, pairs[i][1], pairs[i][2])
        for m in list(members):
            for _ in range(rng.choice((0,) * 6 + (1, 1, 2))):
                self.oddity(m, members)
        if rng.random() < 0.5:
            rng.shuffle(members)
        return members

    def ending(self, count, size, start):
        """What follows a directory that begins at ``start``."""
        rng, k, at = self.rng, self.rng.randrange(14), start + size
        whole, large = (count, size, start), (0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
        if k < 5:
            return end_record(*whole)
        if k == 5:
            return end_record(*whole, rng.choice((b"x", bytes(3), b"PK\5\6", bytes(22))))
        if k == 6:
            return end64(*whole, at) + end_record(*large)
        if k == 7:
            return end64(*whole, at) + end_record(*whole)
        if k == 8:
            marked = rng.choice(((0xFFFF, size, start), (count, 0xFFFFFFFF, start)))
            return end64(*whole, at) + end_record(*marked)
        if k == 9:
            return end64(*whole, at + rng.choice((-1, 1, 56)), rng.choice((0, 1, 2))) + end_record(*large)
        if k == 10:
            return end_record(count + rng.choice((-1, 1)), size, start)
        if k == 11:
            return end_record(count, size + rng.choice((-1, 1, 46)), start + rng.choice((0, -1, 1)))
        if k == 12:
            return end_record(*whole, here=rng.choice((0, count + 1)), disk=rng.choice((0, 1)))
        return bytes(rng.randrange(1, 8)) + end_record(*whole)

    def one_archive(self):
        rng, members = self.rng, self.members()
        files, at = files_part(members, bytes(rng.randrange(1, 30)) if rng.random() < 0.05 else b"")
        if rng.random() < 0.3:
            rng.shuffle(members)
        directory, count = directory_part(members, at)
        return files + directory + self.ending(count, len(directory), len(files))

    def two_directories(self):
        """Two archives in one file, the proved one and another, and end
        records that can name either."""
        rng = self.rng
        first_is_honest = rng.random() < 0.5
        plain = rng.random() < 0.6
        m1, m2 = self.members(first_is_honest, plain), self.members(not first_is_honest, plain)
        (f1, at1), (f2, at2) = files_part(m1), files_part(m2)
        layout = rng.randrange(6)
        if layout == 0:  # files, directory, files, directory
            d1, n1 = directory_part(m1, at1)
            d2, n2 = directory_part(m2, at2, len(f1) + len(d1))
            body, s1, s2 = f1 + d1 + f2 + d2, len(f1), len(f1) + len(d1) + len(f2)
        elif layout == 1:  # files, files, directory, directory
            d1, n1 = directory_part(m1, at1)
            d2, n2 = directory_part(m2, at2, len(f1))
            body, s1 = f1 + f2 + d1 + d2, len(f1) + len(f2)
            s2 = s1 + len(d1)
        elif layout == 2:  # one whole archive after another
            d1, n1 = directory_part(m1, at1)
            whole = f1 + d1 + end_record(n1, len(d1), len(f1))
            base = rng.choice((0, len(whole)))
            d2, n2 = directory_part(m2, at2, base)
            return whole + f2 + d2 + end_record(n2, len(d2), base + len(f2))
        else:
            listed = [m for m in m1 if m.listed]
            if not listed:
                return self.one_archive()
            d2, n2 = directory_part(m2, at2, len(f1))
            start = len(f1) + len(f2)
            if layout == 3:  # the second directory and its zip64 record in an extra field
                room = len(d2) + 76
                listed[-1].extra += struct.pack("<HH", rng.choice((1, 1, 0x5455)), room)
                d1, n1 = directory_part(m1, at1)
                at = start + len(d1)
                inside = d2 + end64(n2, len(d2), at, at + len(d2))
                return f1 + f2 + d1 + inside + end_record(n1, len(d1) + room, start)
            if layout == 4:  # only its zip64 record in the extra field
                listed[-1].extra += struct.pack("<HH", 1, 76)
                d1, n1 = directory_part(m1, at1)
                at = start + len(d2) + len(d1)
                inside = end64(n2, at - start, start, at)
                return f1 + f2 + d2 + d1 + inside + end_record(n1, len(d1) + 76, start + len(d2))
            # one end record in the comment of the other
            d1, n1 = directory_part(m1, at1)
            body, s1, s2 = f1 + f2 + d1 + d2, start, start + len(d1)
            ends = [end_record(n1, len(d1), s1), end_record(n2, len(d2), s2)]
            rng.shuffle(ends)
            tail = ends[1] + rng.choice((b"", b"x", bytes(4)))
            return body + ends[0][:20] + struct.pack("<H", len(tail)) + tail
        # Which directory each end structure names.
        e1, e2, at, k = (n1, len(d1), s1), (n2, len(d2), s2), len(body), rng.randrange(8)
        large = (0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
        return body + (
            end_record(*e2),
            end_record(*e1),
            end64(*e2, at) + end_record(*e1),
            end64(*e1, at) + end_record(*e2),
            end64(*e1, at) + end_record(*large),
            end64(*e2, at) + end_record(0xFFFF, e1[1], e1[2]),
            end_record(*e1, end_record(*e2)),
            end64(*e1, at) + end_record(e2[0], 0xFFFFFFFF, e2[2]),
        )[k]

    def bytes_altered(self, data):
        rng, data = self.rng, bytearray(data)
        for _ in range(rng.choice((1, 1, 1, 2, 3))):
            k = rng.randrange(10)
            if not data:
                break
            where = fields(bytes(data))
            if k < 4 and where:
                at, w = rng.choice(where)
                old = int.from_bytes(data[at : at + w], "little")
                bit = 1 << rng.randrange(8 * w)
                new = rng.choice([*NUMBERS, old + 1, old - 1, old ^ bit, len(data), old + 4, old + 22, old + 46])
                data[at : at + w] = (new % (1 << (8 * w))).to_bytes(w, "little")
            elif k == 4:
                data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
            elif k == 5:
                i = rng.randrange(len(data) + 1)
                data[i:i] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 5)))
            elif k == 6:
                i = rng.randrange(len(data))
                del data[i : i + rng.randrange(1, 5)]
            elif k == 7:
                i, j = sorted((rng.randrange(len(data)), rng.randrange(len(data))))
                data[j:j] = data[i:j][:200]
            elif k == 8:
                del data[rng.randrange(len(data)) :]
            else:
                data += rng.choice((bytes(rng.randrange(1, 30)), bytes(data[-22:]), self.honest))
        return bytes(data)

    def case(self):
        k = self.rng.randrange(10)
        if k < 4:
            return "one archive", self.one_archive()
        if k < 7:
            return "two directories", self.two_directories()
        if k == 7:
            return "honest, bytes altered", self.bytes_altered(self.honest)
        if k == 8:
            return "one archive, bytes altered", self.bytes_altered(self.one_archive())
        return "two directories, bytes altered", self.bytes_altered(self.two_directories())


SIGNATURES = {b"PK\3\4": [2, 2, 2, 2, 2, 4, 4, 4, 2, 2], b"PK\5\6": [2, 2, 2, 2, 4, 4, 2],
              b"PK\1\2": [2, 2, 2, 2, 2, 2, 4, 4, 4, 2, 2, 2, 2, 2, 4, 4],
              b"PK\6\6": [8, 2, 2, 4, 4, 8, 8, 8, 8], b"PK\6\7": [4, 8, 4]}  # fmt: skip


def fields(data):
    """Where the numbers of an archive's records are, and how wide."""
    found = []
    for signature, widths in SIGNATURES.items():
        i = data.find(signature)
        while i >= 0:
            at = i + 4
            for w in widths:
                if at + w <= len(data):
                    found.append((at, w))
                at += w
            i = data.find(signature, i + 1)
    return found


# ------------------------------------------------------------------- tests


def test_the_generator_writes_what_numpy_writes(proved):
    """The members and the archive the generator starts from are numpy's,
    byte for byte, so what it alters is the real thing."""
    for array in proved.good.values():
        written = io.BytesIO()
        np.lib.format.write_array(written, array)
        assert honest_npy(array) == written.getvalue()
    members = Maker(proved, 0).members(plain=True)
    files, at = files_part(members)
    directory, count = directory_part(members, at)
    assert files + directory + end_record(count, len(directory), len(files)) == proved.honest


def test_a_file_the_verifier_accepts_is_one_numpy_reads_the_same(proved):
    maker = Maker(proved, 20261217)
    cases = [(i, *maker.case()) for i in range(CASES)]

    def judge(case):
        i, kind, data = case
        accepted, path = proved.accepts(data, i)
        seen = proved.numpy_reads(path) if accepted else None
        path.unlink()
        return kind, data, accepted, seen

    tally, differ = collections.Counter(), []
    with ThreadPoolExecutor(8) as pool:
        for kind, data, accepted, seen in pool.map(judge, cases):
            tally[kind] += 1
            if accepted:
                tally["accepted"] += 1
                tally["accepted, and not the honest file"] += data != proved.honest
                if seen != "same":
                    differ.append((kind, seen, data.hex()))
    assert not differ, f"{len(differ)} files are read two ways; the first: {differ[0]}"
    if CASES < 1000:
        return
    # The files are worth something: every kind was tried, most are refused,
    # and some that differ from the honest file are still accepted.
    assert len(tally) == 7 and all(tally.values()), tally
    assert tally["accepted, and not the honest file"] > CASES // 200, tally
    assert tally["accepted"] < CASES // 5, tally


def test_bytes_in_front_of_the_archive_are_refused(proved):
    """A zip reader finds an archive from its end and skips what is in front.
    numpy looks at the front: a file that does not begin as an archive is a
    pickle to it, which it loads when asked to allow them."""
    shown = dict(proved.good)
    out = proved.names[1]
    shown[out] = shown[out] ^ 1
    front = pickle.dumps(shown, protocol=2)
    members = Maker(proved, 0).members(plain=True)
    files, at = files_part(members, front)
    directory, count = directory_part(members, at)
    data = files + directory + end_record(count, len(directory), len(files))
    accepted, path = proved.accepts(data, "front")
    assert proved.numpy_reads(path).startswith("fails: ValueError")
    assert proved.numpy_reads(path, allow_pickle=True).startswith(f"other: {out}")
    assert not accepted
    # With nothing in front, the same bytes are the honest file.
    assert files[len(front) :] + directory_part(members, files_part(members)[1])[0] == proved.honest[:-22]
