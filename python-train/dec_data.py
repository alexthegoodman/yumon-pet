"""Data for the PyTorch port of the Yumon decoder (`YumonDecBrain`).

Reads the Rust sample cache (`cache_samples --dataset`, objective PromptReply) and
builds the same batches as `build_moe_batch` + `trim_batch` in src/brain/train.rs:
[prompt][separator][reply] in one causal row, loss on the separator and reply only,
right padded, then cropped to the batch's longest row.

The held-out split groups samples by `pair.0` like `validation_files` in
code_corpus.rs (seeded shuffle of the sorted groups, ceil(n * fraction) of them).
The shuffle uses NumPy, not Rust's StdRng, so the held-out set is a different draw
of the same size.
"""
import hashlib
import json
import math
import struct
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import zstandard

MAGIC = b"YUMONSMP"
PAD, BOS, EOS = 0, 1, 2
# samples.rs LANGUAGE_SEPARATOR (non-Yumon-Talk tokenizers).
LANGUAGE_SEPARATOR = "\nYumon: "


@dataclass
class Cache:
    meta: dict
    ids: np.ndarray        # all input and target ids, uint32
    in_off: np.ndarray     # per sample: start of input_ids in `ids`
    in_len: np.ndarray
    tg_off: np.ndarray     # per sample: start of target_labels in `ids`
    tg_len: np.ndarray
    group: np.ndarray      # per sample: 64-bit hash of pair.0 (held-out grouping)

    def __len__(self) -> int:
        return len(self.in_off)

    def input(self, i: int) -> np.ndarray:
        return self.ids[self.in_off[i]:self.in_off[i] + self.in_len[i]]

    def target(self, i: int) -> np.ndarray:
        return self.ids[self.tg_off[i]:self.tg_off[i] + self.tg_len[i]]


def load_cache(path: str, max_seq_len: int, limit: Optional[int] = None) -> Cache:
    """Parse samples.bin (bincode StoredSample records after a JSON header, zstd).
    Samples longer than `max_seq_len` are skipped, as in `StoredSample::into_sample`."""
    start = time.time()
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path} is not a Yumon sample cache")
        meta = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        if meta.get("objective") != "PromptReply":
            raise ValueError(f"expected a PromptReply cache, got {meta.get('objective')}")
        if meta.get("max_seq_len") != max_seq_len:
            raise ValueError(f"cache context {meta.get('max_seq_len')} != config max_seq_len {max_seq_len}")
        buf = zstandard.ZstdDecompressor().stream_reader(f).read()
    total = meta["samples"] if limit is None else min(limit, meta["samples"])
    mv = memoryview(buf)
    q, u8 = struct.Struct("<Q").unpack_from, buf.__getitem__
    in_pos, in_len, tg_pos, tg_len, groups = [], [], [], [], []
    pos = 0
    for _ in range(total):
        n_in = q(mv, pos)[0]; p_in = pos + 8; pos = p_in + 4 * n_in
        n_tg = q(mv, pos)[0]; p_tg = pos + 8; pos = p_tg + 4 * n_tg
        pos += 8  # action, motion_dir (u32 enums)
        for _ in range(3):  # world: Option<(dir u32, dist f32)>
            pos += 9 if u8(pos) else 1
        pos += 8 + q(mv, pos)[0]  # target_json
        n_p0 = q(mv, pos)[0]
        p0 = bytes(mv[pos + 8:pos + 8 + n_p0])
        pos += 8 + n_p0
        pos += 8 + q(mv, pos)[0]  # pair.1
        if n_in > max_seq_len or n_tg > max_seq_len:
            continue
        in_pos.append(p_in); in_len.append(n_in); tg_pos.append(p_tg); tg_len.append(n_tg)
        groups.append(int.from_bytes(hashlib.blake2b(p0, digest_size=8).digest(), "little"))

    in_len_a, tg_len_a = np.array(in_len, np.int64), np.array(tg_len, np.int64)
    n = len(in_len_a)
    lengths = np.empty(2 * n, np.int64); lengths[0::2] = in_len_a; lengths[1::2] = tg_len_a
    offsets = np.zeros(2 * n + 1, np.int64); np.cumsum(lengths, out=offsets[1:])
    ids = np.empty(offsets[-1], np.uint32)
    for k, (a, b) in enumerate(zip(in_pos, tg_pos)):
        ids[offsets[2 * k]:offsets[2 * k + 1]] = np.frombuffer(buf, "<u4", in_len[k], a)
        ids[offsets[2 * k + 1]:offsets[2 * k + 2]] = np.frombuffer(buf, "<u4", tg_len[k], b)
    del buf, mv
    cache = Cache(meta, ids, offsets[0:-1:2], in_len_a, offsets[1::2], tg_len_a, np.array(groups, np.uint64))
    print(f"[cache] {n:,} samples ({total - n:,} over {max_seq_len} skipped), "
          f"{len(ids):,} ids, {time.time() - start:.1f}s")
    return cache


def split(cache: Cache, fraction: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """(train, validation) sample indices; whole pair.0 groups are held out."""
    groups = np.unique(cache.group)
    if len(groups) < 2:
        raise ValueError("held-out validation needs at least two distinct prompts")
    order = np.random.default_rng(seed).permutation(len(groups))
    count = min(max(math.ceil(len(groups) * fraction), 1), len(groups) - 1)
    held = np.isin(cache.group, groups[order[:count]])
    return np.flatnonzero(~held), np.flatnonzero(held)


def _used(ids: np.ndarray) -> int:
    """Length up to the first PAD (`position(PAD)` in Rust)."""
    pad = np.flatnonzero(ids == PAD)
    return int(pad[0]) if len(pad) else len(ids)


def build_batch(cache: Cache, idx: Sequence[int], sep: List[int], max_seq_len: int,
                trim: bool = True) -> Tuple[np.ndarray, np.ndarray, int]:
    """`build_moe_batch` (optionally with `trim_batch`): (ids [rows, seq], targets [rows, seq], supervised)."""
    rows = len(idx)
    seq = np.zeros((rows, max_seq_len), np.int64)
    tgt = np.zeros((rows, max_seq_len), np.int64)
    for r, i in enumerate(idx):
        inp, out = cache.input(i), cache.target(i)
        # is_plain_text: no second input token (or it is PAD) -> no separator.
        s = [] if len(inp) < 2 or inp[1] == PAD else sep
        input_len = min(_used(inp), max_seq_len - len(s) - 1)
        reply = min(_used(out), max_seq_len - (input_len + len(s)))
        full = np.concatenate([inp[:input_len], np.asarray(s, np.uint32), out[:reply]]).astype(np.int64)
        seq[r, :len(full)] = full
        begin = max(input_len - 1, 0)
        end = min(max(input_len + len(s) + reply - 1, 0), max_seq_len - 1)
        if end > begin:
            tgt[r, begin:end] = seq[r, begin + 1:end + 1]
    supervised = int((tgt != PAD).sum())
    if not trim:
        return seq, tgt, supervised
    used = lambda a: np.where((a != PAD).any(0))[0]
    cols = np.concatenate([used(seq), used(tgt)])
    keep = max(int(cols.max()) + 1 if len(cols) else 0, 1)
    return seq[:, :keep], tgt[:, :keep], supervised
