"""Seismic Unix (SU) and SEG-Y files, written and read with numpy only.

SU: SEG-Y trace headers (240 bytes) each followed by float32 samples, with no file header.
SEG-Y (rev 1): a 3200-byte EBCDIC textual header and a 400-byte binary header, then the
same traces, big-endian, with samples as IEEE floats (format code 5).

The header layout is SU's ``segy.h``: the standard SEG-Y trace header words plus the SU
words ``d1``, ``f1``, ``d2``, ``f2``, ``ungpow``, ``unscale``, ``ntr`` and ``mark``.
SU files are in the byte order of the machine that wrote them; ``write_su`` writes
little-endian by default (Linux and macOS on Intel/ARM) and big-endian on request.
"""
from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np

# (name, numpy type) in file order; offsets in the comments are 0-based bytes
_FIELDS = [
    ("tracl", "i4"),    # 0   trace sequence number within line
    ("tracr", "i4"),    # 4   trace sequence number within reel
    ("fldr", "i4"),     # 8   field record number
    ("tracf", "i4"),    # 12  trace number within field record
    ("ep", "i4"),       # 16  energy source point number
    ("cdp", "i4"),      # 20  ensemble number
    ("cdpt", "i4"),     # 24  trace number within the ensemble
    ("trid", "i2"),     # 28  trace identification code (1 = seismic data)
    ("nvs", "i2"),      # 30
    ("nhs", "i2"),      # 32
    ("duse", "i2"),     # 34  data use (1 = production)
    ("offset", "i4"),   # 36  source-receiver offset
    ("gelev", "i4"),    # 40  receiver elevation
    ("selev", "i4"),    # 44  source elevation
    ("sdepth", "i4"),   # 48  source depth below surface
    ("gdel", "i4"),     # 52
    ("sdel", "i4"),     # 56
    ("swdep", "i4"),    # 60
    ("gwdep", "i4"),    # 64
    ("scalel", "i2"),   # 68  scalar for elevations and depths
    ("scalco", "i2"),   # 70  scalar for coordinates
    ("sx", "i4"),       # 72  source x (longitude)
    ("sy", "i4"),       # 76  source y (latitude)
    ("gx", "i4"),       # 80  receiver x (longitude)
    ("gy", "i4"),       # 84  receiver y (latitude)
    ("counit", "i2"),   # 88  coordinate units (1 length, 2 seconds of arc, 3 degrees)
    ("wevel", "i2"),    # 90
    ("swevel", "i2"),   # 92
    ("sut", "i2"),      # 94
    ("gut", "i2"),      # 96
    ("sstat", "i2"),    # 98
    ("gstat", "i2"),    # 100
    ("tstat", "i2"),    # 102
    ("laga", "i2"),     # 104
    ("lagb", "i2"),     # 106
    ("delrt", "i2"),    # 108 delay recording time (ms)
    ("muts", "i2"),     # 110
    ("mute", "i2"),     # 112
    ("ns", "u2"),       # 114 number of samples
    ("dt", "u2"),       # 116 sample interval (microseconds)
    ("gain", "i2"),     # 118
    ("igc", "i2"),      # 120
    ("igi", "i2"),      # 122
    ("corr", "i2"),     # 124
    ("sfs", "i2"),      # 126
    ("sfe", "i2"),      # 128
    ("slen", "i2"),     # 130
    ("styp", "i2"),     # 132
    ("stas", "i2"),     # 134
    ("stae", "i2"),     # 136
    ("tatyp", "i2"),    # 138
    ("afilf", "i2"),    # 140
    ("afils", "i2"),    # 142
    ("nofilf", "i2"),   # 144
    ("nofils", "i2"),   # 146
    ("lcf", "i2"),      # 148
    ("hcf", "i2"),      # 150
    ("lcs", "i2"),      # 152
    ("hcs", "i2"),      # 154
    ("year", "i2"),     # 156
    ("day", "i2"),      # 158 day of year
    ("hour", "i2"),     # 160
    ("minute", "i2"),   # 162
    ("sec", "i2"),      # 164
    ("timbas", "i2"),   # 166 time basis (1 local, 2 GMT, 3 other, 4 UTC)
    ("trwf", "i2"),     # 168
    ("grnors", "i2"),   # 170
    ("grnofr", "i2"),   # 172
    ("grnlof", "i2"),   # 174
    ("gaps", "i2"),     # 176
    ("otrav", "i2"),    # 178
    ("d1", "f4"),       # 180 SU: sample spacing along axis 1 (time, s)
    ("f1", "f4"),       # 184 SU: first sample along axis 1
    ("d2", "f4"),       # 188 SU: trace spacing along axis 2
    ("f2", "f4"),       # 192 SU: first trace along axis 2
    ("ungpow", "f4"),   # 196
    ("unscale", "f4"),  # 200
    ("ntr", "i4"),      # 204 SU: number of traces
    ("mark", "i2"),     # 208
    ("shortpad", "i2"),  # 210
    ("unass", "i2", (14,)),  # 212..239
]
HEADER_BYTES = 240

#: Limits of the 16-bit header words
MAX_SAMPLES = np.iinfo(np.uint16).max          # ns
MAX_DT_US = np.iinfo(np.uint16).max            # dt, microseconds


def header_dtype(byte_order: str = "<") -> np.dtype:
    """The 240-byte SU trace header as a numpy structured dtype (``"<"`` or ``">"``)."""
    if byte_order not in ("<", ">"):
        raise ValueError("byte_order must be '<' (little-endian) or '>' (big-endian)")
    fields = [(f[0], byte_order + f[1]) + tuple(f[2:]) for f in _FIELDS]
    dtype = np.dtype(fields)
    assert dtype.itemsize == HEADER_BYTES
    return dtype


# Words of the SU header that are not SEG-Y: bytes 180-239 hold other words in SEG-Y rev 1
# (CDP X/Y, inline, crossline, ...), so they are written as 0 in a SEG-Y file.
SU_ONLY_WORDS = ("d1", "f1", "d2", "f2", "ungpow", "unscale", "ntr", "mark", "shortpad", "unass")

TEXT_HEADER_BYTES = 3200
BINARY_HEADER_BYTES = 400
SEGY_IEEE_FLOAT = 5

# SEG-Y rev 1 binary header: (name, numpy type, 0-based offset within the 400 bytes)
_BINARY_FIELDS = [
    ("jobid", "i4", 0),        # job identification number
    ("lino", "i4", 4),         # line number
    ("reno", "i4", 8),         # reel number
    ("ntrpr", "i2", 12),       # data traces per ensemble
    ("nart", "i2", 14),        # auxiliary traces per ensemble
    ("hdt", "u2", 16),         # sample interval (microseconds)
    ("dto", "u2", 18),         # original sample interval
    ("hns", "u2", 20),         # samples per trace
    ("nso", "u2", 22),         # original samples per trace
    ("format", "i2", 24),      # data sample format (5 = IEEE float)
    ("fold", "i2", 26),        # ensemble fold
    ("tsort", "i2", 28),       # trace sorting (1 = as recorded)
    ("mfeet", "i2", 54),       # measurement system (1 = metres)
    ("rev", "u2", 300),        # SEG-Y revision (0x0100 = rev 1)
    ("fixed", "i2", 302),      # fixed-length trace flag
    ("next", "i2", 304),       # number of extended textual headers
]


def binary_header_dtype() -> np.dtype:
    """The 400-byte SEG-Y rev 1 binary header (big-endian) as a numpy structured dtype."""
    return np.dtype({"names": [f[0] for f in _BINARY_FIELDS],
                     "formats": [">" + f[1] for f in _BINARY_FIELDS],
                     "offsets": [f[2] for f in _BINARY_FIELDS],
                     "itemsize": BINARY_HEADER_BYTES})


def _trace_records(data, headers, byte_order, kind="SU"):
    """Header + samples of every trace as one structured array."""
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data must be 2-D: (samples, traces)")
    n_samples, n_traces = data.shape
    if n_samples > MAX_SAMPLES:
        raise ValueError(f"{n_samples} samples per trace: {kind} allows at most {MAX_SAMPLES} "
                         "(the ns header word is 16 bits). Cut a shorter window or decimate.")

    dtype = header_dtype(byte_order)
    hdr = np.zeros(n_traces, dtype=dtype)
    for name, value in headers.items():
        if name not in dtype.names:
            raise ValueError(f"unknown SU header word {name!r}")
        if kind == "SEG-Y" and name in SU_ONLY_WORDS:
            continue
        hdr[name] = value
    hdr["ns"] = n_samples

    record = np.dtype([("header", dtype), ("data", byte_order + "f4", (n_samples,))])
    out = np.empty(n_traces, dtype=record)
    out["header"] = hdr
    out["data"] = data.T.astype(np.float32)
    return out


def _make_folder(path):
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)


def text_header(lines=()) -> bytes:
    """The 3200-byte EBCDIC textual header: 40 card images of 80 characters, ``C 1``
    to ``C40``. ``lines`` fill cards 1-38 (longer text is cut); cards 39 and 40 read
    ``SEG Y REV1`` and ``END TEXTUAL HEADER``."""
    lines = list(lines)[:38]
    cards = [f"C{i + 1:2d} {lines[i] if i < len(lines) else ''}" for i in range(38)]
    cards += ["C39 SEG Y REV1", "C40 END TEXTUAL HEADER"]
    text = "".join(card[:80].ljust(80) for card in cards)
    return text.encode("cp037", errors="replace")


def write_segy(path, data: np.ndarray, headers: Mapping[str, object], text=(),
               dt_us: int | None = None) -> str:
    """Write traces to a SEG-Y rev 1 file (big-endian, IEEE float samples).

    Args:
        path: Output file; its folder is created if needed.
        data: Samples, shape (n_samples, n_traces).
        headers: Trace header words, as for ``write_su``. The SU-only words
                 (``SU_ONLY_WORDS``: ``d1``, ``f2``, ``ntr``, ...) are left out, because
                 SEG-Y uses those bytes for other words.
        text: Lines for the textual header (cards 1-38, up to 76 characters each).
        dt_us: Sample interval for the binary header in microseconds (default: the
               ``dt`` trace header word).

    Returns the path written. Raises ValueError for more than 65535 samples per trace.
    """
    traces = _trace_records(data, headers, ">", kind="SEG-Y")
    n_samples, n_traces = np.asarray(data).shape
    if dt_us is None:
        dt_us = int(traces["header"]["dt"][0]) if n_traces else 0

    binary = np.zeros(1, dtype=binary_header_dtype())
    binary["jobid"] = binary["lino"] = binary["reno"] = 1
    binary["ntrpr"] = min(n_traces, np.iinfo(np.int16).max)
    binary["hdt"] = binary["dto"] = dt_us
    binary["hns"] = binary["nso"] = n_samples
    binary["format"] = SEGY_IEEE_FLOAT
    binary["fold"] = binary["tsort"] = binary["mfeet"] = 1
    binary["rev"] = 0x0100
    binary["fixed"] = 1

    _make_folder(path)
    with open(path, "wb") as f:
        f.write(text_header(text))
        f.write(binary.tobytes())
        f.write(traces.tobytes())
    return os.fspath(path)


def read_segy(path) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Read a SEG-Y file written by ``write_segy`` (fixed-length IEEE float traces, no
    extended textual headers). Returns (text, binary header, trace headers, data with
    shape (n_samples, n_traces)). The SU-only header words read as 0."""
    raw = np.fromfile(path, dtype=np.uint8)
    start = TEXT_HEADER_BYTES + BINARY_HEADER_BYTES
    if raw.size < start:
        raise ValueError(f"{path}: too short for SEG-Y file headers")
    text = raw[:TEXT_HEADER_BYTES].tobytes().decode("cp037")
    binary = raw[TEXT_HEADER_BYTES:start].view(binary_header_dtype())[0].copy()
    if int(binary["format"]) != SEGY_IEEE_FLOAT:
        raise ValueError(f"{path}: sample format {int(binary['format'])}, only IEEE float (5) is read")
    ns = int(binary["hns"])
    record = np.dtype([("header", header_dtype(">")), ("data", ">f4", (ns,))])
    body = raw[start:]
    if body.size % record.itemsize:
        raise ValueError(f"{path}: size is not a whole number of {ns}-sample traces")
    traces = body.view(record)
    return text, binary, traces["header"].copy(), traces["data"].T.astype(np.float32)


def write_su(path, data: np.ndarray, headers: Mapping[str, object], byte_order: str = "<") -> str:
    """Write traces to an SU file.

    Args:
        path: Output file; its folder is created if needed.
        data: Samples, shape (n_samples, n_traces) (one column per trace, as in dfdas).
        headers: Header word -> one value for all traces, or one value per trace.
                 ``ns`` is set from ``data``; words not given are 0.
        byte_order: ``"<"`` little-endian (default) or ``">"`` big-endian.

    Returns the path written. Raises ValueError for more than 65535 samples per trace
    (the ``ns`` header word is 16 bits) or an unknown header word.
    """
    out = _trace_records(data, headers, byte_order)
    _make_folder(path)
    out.tofile(path)
    return os.fspath(path)


def read_su(path, byte_order: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Read an SU file written with fixed ``ns``. Returns (headers, data): a structured
    array of trace headers and the samples with shape (n_samples, n_traces).

    The byte order is detected from the first header (the one that gives a plausible
    ``ns``) unless given.
    """
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size < HEADER_BYTES:
        raise ValueError(f"{path}: too short for an SU trace header")
    if byte_order is None:
        candidates = []
        for order in ("<", ">"):
            ns = int(np.frombuffer(raw[114:116].tobytes(), dtype=order + "u2")[0])
            if ns > 0 and raw.size % (HEADER_BYTES + 4 * ns) == 0:
                candidates.append(order)
        if not candidates:
            raise ValueError(f"{path}: not an SU file with a fixed number of samples")
        byte_order = candidates[0]
    dtype = header_dtype(byte_order)
    ns = int(np.frombuffer(raw[114:116].tobytes(), dtype=byte_order + "u2")[0])
    record = np.dtype([("header", dtype), ("data", byte_order + "f4", (ns,))])
    traces = raw.view(record) if raw.size % record.itemsize == 0 else None
    if traces is None:
        raise ValueError(f"{path}: size is not a whole number of {ns}-sample traces")
    return traces["header"].copy(), traces["data"].T.astype(np.float32)
