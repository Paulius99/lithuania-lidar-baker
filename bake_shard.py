"""Standalone conflict-free Lithuania 0.5m LiDAR -> TLI1 shard baker for GitHub Actions.

Derived from official Lithuanian open data NŽT `Lidar_DR_LT` (2025, CC BY 4.0).
Streams each 1 km² `.laz` via single-GET HTTP Range ZIP streaming directly from Geoportal.lt
(0.1 GB disk usage), rasterizes into compact `TLI1` (~185 KB/km²), and batch-commits to
Hugging Face Datasets with zero Git conflicts across parallel runner shards.
"""
from __future__ import annotations

import argparse
import os
import sys

HAS_CUDA = False
METADATA_DELAY_S = float(os.environ.get("METADATA_DELAY_S", "2.5"))
POLITE_DELAY_S = float(os.environ.get("POLITE_DELAY_S", "1.0"))


#@title 3. TENAI Compact `TLI1` Encoder/Decoder + Single-Stream Geoportal Fetcher (v3 429-Proof!)
import io
import json
import lzma
import random
import re
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Callable

import httpx
import laspy
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

USER_AGENT = "LT-LiDAR-TLI1-Baker/4.0 (+CC-BY-4.0 NZT Lidar_DR_LT)"
GEOPORTAL_LIDAR_BASE = "https://www.geoportal.lt/download/lidar"

TLI_MAGIC = b"TLI1"
TLI_VERSION = 1
TLI_HEADER_FMT = "<4sBBHiifI8s"
TLI_HEADER_SIZE = struct.calcsize(TLI_HEADER_FMT)
CODEC_LZMA = 1
CODEC_ZLIB = 2
FLAG_HAS_BLD05 = 1 << 0
FLAG_HAS_VEG2 = 1 << 1
DTM_N = 500
BLD_N = 2000
VEG_N = 500
_DTM_NODATA = -32768

_429_BACKOFF_SCHEDULE_S = (35.0, 70.0, 140.0, 280.0, 480.0, 600.0)
_LAST_GEOPORTAL_REQ_TS = 0.0
_ON_RATE_LIMIT_FLUSH: Callable[[], None] | None = None


def _geoportal_pause(min_gap_s: float) -> None:
    """Enforce monotonic polite spacing before every Geoportal HTTP call."""
    global _LAST_GEOPORTAL_REQ_TS
    now = time.monotonic()
    wait = min_gap_s - (now - _LAST_GEOPORTAL_REQ_TS)
    if wait > 0:
        time.sleep(wait)
    _LAST_GEOPORTAL_REQ_TS = time.monotonic()


def _cooldown_on_429(cli: httpx.Client, attempt: int, context: str = "") -> None:
    """Flush pending HF commits, clear Geoportal route cookies, and wait out nginx 429 cooldown."""
    global _LAST_GEOPORTAL_REQ_TS
    if _ON_RATE_LIMIT_FLUSH is not None:
        try:
            _ON_RATE_LIMIT_FLUSH()
        except Exception:
            pass
    try:
        cli.cookies.clear()
    except Exception:
        pass
    base = _429_BACKOFF_SCHEDULE_S[min(attempt, len(_429_BACKOFF_SCHEDULE_S) - 1)]
    wait = base + random.uniform(2.0, 12.0)
    print(f"  [Geoportal 429 cooldown {attempt + 1}/{len(_429_BACKOFF_SCHEDULE_S)}: sleeping {wait:.0f}s{' — ' + context if context else ''}]", flush=True)
    time.sleep(wait)
    _LAST_GEOPORTAL_REQ_TS = time.monotonic()


def lks94_km_to_sheet(kx: int, ky: int) -> tuple[str, int]:
    """Exact closed-form LKS-94 1:10,000 sheet mapping (1 km tile -> 5 km sheet zip & sub_idx 1..25)."""
    sheet_col = (kx // 5) - 40
    sheet_row = (ky // 5) - 1180
    sub_c = kx % 5
    sub_r = 4 - (ky % 5)
    return f"{sheet_col}_{sheet_row}", sub_r * 5 + sub_c + 1


def encode_tli_tile(
    kx: int,
    ky: int,
    dtm_2m: np.ndarray,
    bld_top_05m: np.ndarray | None,
    veg_top_2m: np.ndarray | None,
    *,
    total_pts: int = 0,
    codec: str = "lzma",
    lzma_preset: int = 3,
) -> bytes:
    """1:1 bit-identical encoder to `tenai.data_sources.lidar_compact.encode_tli_tile`."""
    dtm = np.asarray(dtm_2m, dtype=np.float32)
    fin_dtm = np.isfinite(dtm)
    z_off = float(np.nanmedian(dtm)) if np.any(fin_dtm) else 0.0

    q_dtm = np.full((DTM_N, DTM_N), _DTM_NODATA, dtype=np.int16)
    q_dtm[fin_dtm] = np.clip(np.round((dtm[fin_dtm] - z_off) * 10.0), -32767, 32767).astype(np.int16)
    r_dtm = np.empty_like(q_dtm)
    r_dtm[:, 0] = q_dtm[:, 0]
    r_dtm[:, 1:] = (q_dtm[:, 1:].astype(np.int32) - q_dtm[:, :-1].astype(np.int32)).astype(np.int16)
    d2_dtm = np.empty_like(r_dtm)
    d2_dtm[0, :] = r_dtm[0, :]
    d2_dtm[1:, :] = (r_dtm[1:, :].astype(np.int32) - r_dtm[:-1, :].astype(np.int32)).astype(np.int16)

    dtm_ref = np.where(q_dtm != _DTM_NODATA, z_off + q_dtm.astype(np.float32) * 0.1, np.nan)
    flags = 0
    chunks = [d2_dtm.tobytes()]

    if bld_top_05m is not None:
        bld = np.asarray(bld_top_05m, dtype=np.float32)
        dtm_05 = np.repeat(np.repeat(dtm_ref, 4, axis=0), 4, axis=1)
        bh = bld - dtm_05
        valid_b = np.isfinite(bh) & (bh >= 1.2)
        if np.any(valid_b):
            flags |= FLAG_HAS_BLD05
            q_bh = np.zeros((BLD_N, BLD_N), dtype=np.uint16)
            q_bh[valid_b] = np.clip(np.round(bh[valid_b] * 10.0), 1, 65535).astype(np.uint16)
            d_bh = np.empty_like(q_bh)
            d_bh[:, 0] = q_bh[:, 0]
            d_bh[:, 1:] = (q_bh[:, 1:].astype(np.int32) - q_bh[:, :-1].astype(np.int32)).astype(np.uint16)
            chunks.append(d_bh.tobytes())

    if veg_top_2m is not None:
        veg = np.asarray(veg_top_2m, dtype=np.float32)
        vh = veg - dtm_ref
        valid_v = np.isfinite(vh) & (vh >= 1.0)
        if np.any(valid_v):
            flags |= FLAG_HAS_VEG2
            q_vh = np.zeros((VEG_N, VEG_N), dtype=np.uint8)
            q_vh[valid_v] = np.clip(np.round(vh[valid_v] * 2.0), 1, 255).astype(np.uint8)
            chunks.append(q_vh.tobytes())

    raw_payload = b"".join(chunks)
    if codec == "zlib":
        codec_id = CODEC_ZLIB
        comp = zlib.compress(raw_payload, level=9)
    else:
        codec_id = CODEC_LZMA
        comp = lzma.compress(raw_payload, preset=lzma_preset)

    header = struct.pack(
        TLI_HEADER_FMT,
        TLI_MAGIC, TLI_VERSION, codec_id, flags,
        int(kx), int(ky), float(z_off),
        int(min(max(0, total_pts), 0xFFFFFFFF)),
        b"\x00" * 8,
    )
    return header + comp


def decode_tli_tile(data: bytes) -> dict[str, Any]:
    magic, ver, codec_id, flags, kx, ky, z_off, total_pts, _ = struct.unpack_from(TLI_HEADER_FMT, data, 0)
    assert magic == TLI_MAGIC and ver == TLI_VERSION
    raw = lzma.decompress(memoryview(data)[TLI_HEADER_SIZE:]) if codec_id == CODEC_LZMA else zlib.decompress(memoryview(data)[TLI_HEADER_SIZE:])
    off = 0
    d2_dtm = np.frombuffer(raw, dtype=np.int16, count=DTM_N * DTM_N, offset=off).reshape((DTM_N, DTM_N))
    off += DTM_N * DTM_N * 2
    r_dtm = np.cumsum(d2_dtm.astype(np.int64), axis=0).astype(np.int16)
    q_dtm = np.cumsum(r_dtm.astype(np.int64), axis=1).astype(np.int16)
    dtm_2m = np.where(q_dtm != _DTM_NODATA, np.float32(z_off) + q_dtm.astype(np.float32) * np.float32(0.1), np.nan)
    if flags & FLAG_HAS_BLD05:
        d_bh = np.frombuffer(raw, dtype=np.uint16, count=BLD_N * BLD_N, offset=off).reshape((BLD_N, BLD_N))
        off += BLD_N * BLD_N * 2
        q_bh = np.cumsum(d_bh.astype(np.uint64), axis=1).astype(np.uint16)
        dtm_05 = np.repeat(np.repeat(dtm_2m, 4, axis=0), 4, axis=1)
        bld_05 = np.where(q_bh > 0, dtm_05 + q_bh.astype(np.float32) * np.float32(0.1), np.nan)
    else:
        bld_05 = np.full((BLD_N, BLD_N), np.nan, dtype=np.float32)
    if flags & FLAG_HAS_VEG2:
        q_vh = np.frombuffer(raw, dtype=np.uint8, count=VEG_N * VEG_N, offset=off).reshape((VEG_N, VEG_N))
        veg_2m = np.where(q_vh > 0, dtm_2m + q_vh.astype(np.float32) * np.float32(0.5), np.nan)
    else:
        veg_2m = np.full((VEG_N, VEG_N), np.nan, dtype=np.float32)
    return {"kx": kx, "ky": ky, "z_off_m": z_off, "total_pts": total_pts, "dtm_2m": dtm_2m, "bld_05m": bld_05, "veg_2m": veg_2m}


def _slope_aware_ground_outlier_mask(dtm: np.ndarray) -> np.ndarray:
    """Reject isolated Class-2 ground misclassifications without eroding real riverbanks/cliffs."""
    valid = np.isfinite(dtm)
    if int(valid.sum()) < 25:
        return np.zeros_like(valid, dtype=bool)
    med = float(np.nanmedian(dtm))
    filled = np.where(valid, dtm, med).astype(np.float32)
    med5 = ndi.median_filter(filled, size=5)
    resid = np.abs(filled - med5)
    gy, gx = np.gradient(med5)
    local_grad = np.hypot(gx, gy)
    thr = np.maximum(3.5, 2.2 * local_grad + 2.0)
    return valid & (resid > thr)


class _HttpZipMemberStream(io.RawIOBase):
    """Streaming deflate/stored ZIP member reader -> zero temp .laz disk space!"""
    def __init__(self, byte_iter, comp_method: int, deadline: float):
        self._it = iter(byte_iter)
        self._decomp = zlib.decompressobj(-zlib.MAX_WBITS) if comp_method == 8 else None
        self._buf = bytearray()
        self._eof = False
        self._deadline = deadline

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        n = len(b)
        while len(self._buf) < n and not self._eof:
            if time.monotonic() > self._deadline:
                raise TimeoutError("LiDAR stream timeout")
            try:
                chunk = next(self._it)
            except StopIteration:
                if self._decomp is not None:
                    tail = self._decomp.flush()
                    if tail:
                        self._buf.extend(tail)
                self._eof = True
                break
            if not chunk:
                continue
            out = self._decomp.decompress(chunk) if self._decomp is not None else chunk
            if out:
                self._buf.extend(out)
        take = min(n, len(self._buf))
        if take > 0:
            b[:take] = self._buf[:take]
            del self._buf[:take]
        return take


def _iter_zip_payload_after_local_header(byte_iter, comp_size: int):
    """Consume a ZIP Local File Header (`PK\\x03\\x04` + filename + extra) and yield exact `comp_size` payload bytes."""
    it = iter(byte_iter)
    hdr_buf = bytearray()
    while len(hdr_buf) < 30:
        chunk = next(it, b"")
        if not chunk:
            raise ValueError("EOF before ZIP local file header")
        hdr_buf.extend(chunk)
    if hdr_buf[:4] != b"PK\x03\x04":
        raise ValueError(f"Bad ZIP local file header magic: {bytes(hdr_buf[:4])!r}")
    lfn, lex = struct.unpack_from("<HH", hdr_buf, 26)
    hdr_total = 30 + lfn + lex
    while len(hdr_buf) < hdr_total:
        chunk = next(it, b"")
        if not chunk:
            raise ValueError("EOF inside ZIP local file header")
        hdr_buf.extend(chunk)

    remaining = int(comp_size)
    if len(hdr_buf) > hdr_total and remaining > 0:
        first = bytes(hdr_buf[hdr_total : hdr_total + remaining])
        remaining -= len(first)
        if first:
            yield first
    del hdr_buf

    while remaining > 0:
        chunk = next(it, b"")
        if not chunk:
            break
        if len(chunk) > remaining:
            yield chunk[:remaining]
            remaining = 0
            break
        remaining -= len(chunk)
        yield chunk


def _http_range_get(cli: httpx.Client, url: str, start: int, end: int, retries: int = 6) -> tuple[str, bytes | None]:
    """Rate-limit-safe HTTP Range GET. Returns ('OK', bytes), ('NOT_FOUND', None), or ('RETRY_LATER', None)."""
    expect_max = max(4096, (end - start + 1) * 2)
    rl_attempts = 0
    for attempt in range(retries):
        _geoportal_pause(METADATA_DELAY_S)
        try:
            with cli.stream(
                "GET",
                url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=httpx.Timeout(connect=12.0, read=25.0, write=12.0, pool=12.0),
            ) as r:
                status = r.status_code
                if status == 206:
                    return "OK", r.read()
                if status == 200:
                    cl = int(r.headers.get("content-length") or 0)
                    if 0 < cl <= expect_max:
                        return "OK", r.read()
                    return "RETRY_LATER", None
            if status == 429:
                _cooldown_on_429(cli, rl_attempts, context=f"Range {start}-{end}")
                rl_attempts += 1
                continue
            if status in (404, 410):
                return "NOT_FOUND", None
            if status in (500, 502, 503, 504):
                time.sleep(min(60.0, 5.0 * (attempt + 1)))
                continue
            return "RETRY_LATER", None
        except Exception:
            time.sleep(min(30.0, 3.0 * (attempt + 1)))
    return "RETRY_LATER", None


def _parse_zip_cd(cd_bytes: bytes) -> list[dict[str, Any]]:
    entries = []
    pos = 0
    ln = len(cd_bytes)
    while pos + 46 <= ln:
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        _, _, _, cm, _, _, _, csz, usz, fnl, exl, cml, _, _, _, lhoff = struct.unpack_from("<HHHHHHIIIHHHHHII", cd_bytes, pos + 4)
        name = cd_bytes[pos + 46 : pos + 46 + fnl].decode("utf-8", errors="replace")
        ex = cd_bytes[pos + 46 + fnl : pos + 46 + fnl + exl]
        ep = 0
        while ep + 4 <= len(ex):
            hid, hsz = struct.unpack_from("<HH", ex, ep)
            ep += 4
            if hid == 0x0001:
                zp = ep
                if usz == 0xFFFFFFFF and zp + 8 <= ep + hsz:
                    usz = struct.unpack_from("<Q", ex, zp)[0]; zp += 8
                if csz == 0xFFFFFFFF and zp + 8 <= ep + hsz:
                    csz = struct.unpack_from("<Q", ex, zp)[0]; zp += 8
                if lhoff == 0xFFFFFFFF and zp + 8 <= ep + hsz:
                    lhoff = struct.unpack_from("<Q", ex, zp)[0]; zp += 8
                break
            ep += hsz
        pos += 46 + fnl + exl + cml
        if name.lower().endswith(".laz"):
            entries.append({"name": name, "comp_method": cm, "comp_size": csz, "uncomp_size": usz, "lh_offset": lhoff})
    return entries


_SHEET_CD_MEM: dict[str, Any] = {}


def read_sheet_directory(cli: httpx.Client, sheet: str) -> tuple[str, dict[str, Any] | None]:
    """Read Geoportal ZIP/Zip64 Central Directory.

    Returns:
      ('OK', info)           - Sheet exists and directory parsed.
      ('NOT_FOUND', None)    - CONFIRMED HTTP 404 (outside Lithuania / Baltic Sea).
      ('RETRY_LATER', None)  - Transient 429/5xx/network error; NEVER blacklisted as missing!
    """
    cached = _SHEET_CD_MEM.get(sheet)
    if cached == "NOT_FOUND":
        return "NOT_FOUND", None
    if isinstance(cached, dict):
        return "OK", cached

    url = f"{GEOPORTAL_LIDAR_BASE}/{sheet}.zip"
    total = 0
    rl_attempts = 0
    for attempt in range(len(_429_BACKOFF_SCHEDULE_S)):
        _geoportal_pause(METADATA_DELAY_S)
        try:
            rh = cli.head(url, timeout=15.0)
            if rh.status_code == 200:
                if rh.headers.get("accept-ranges", "").lower() != "bytes":
                    return "RETRY_LATER", None
                total = int(rh.headers.get("content-length") or 0)
                if total >= 64:
                    break
                return "RETRY_LATER", None
            if rh.status_code in (404, 410):
                _SHEET_CD_MEM[sheet] = "NOT_FOUND"
                return "NOT_FOUND", None
            if rh.status_code == 429:
                _cooldown_on_429(cli, rl_attempts, context=f"HEAD {sheet}.zip")
                rl_attempts += 1
                continue
            if rh.status_code in (500, 502, 503, 504):
                time.sleep(min(60.0, 5.0 * (attempt + 1)))
                continue
            return "RETRY_LATER", None
        except Exception:
            time.sleep(min(30.0, 3.0 * (attempt + 1)))

    if total < 64:
        return "RETRY_LATER", None

    tail_len = min(65536, total)
    st, tail = _http_range_get(cli, url, total - tail_len, total - 1)
    if st != "OK" or not tail:
        return ("NOT_FOUND", None) if st == "NOT_FOUND" else ("RETRY_LATER", None)

    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        return "RETRY_LATER", None
    cd_sz, cd_off = struct.unpack_from("<II", tail, eocd + 12)
    z64loc = tail.rfind(b"PK\x06\x07", 0, eocd)
    if z64loc >= 0 and (cd_sz == 0xFFFFFFFF or cd_off == 0xFFFFFFFF):
        z64_off = struct.unpack_from("<Q", tail, z64loc + 8)[0]
        st64, z64_rec = _http_range_get(cli, url, z64_off, z64_off + 55)
        if st64 != "OK" or not z64_rec or z64_rec[:4] != b"PK\x06\x06":
            return "RETRY_LATER", None
        cd_sz, cd_off = struct.unpack_from("<QQ", z64_rec, 40)

    st_cd, cd_bytes = _http_range_get(cli, url, cd_off, cd_off + cd_sz - 1)
    if st_cd != "OK" or not cd_bytes:
        return "RETRY_LATER", None

    entries = _parse_zip_cd(cd_bytes)
    pat = re.compile(rf"(?:^|/){re.escape(sheet)}[-_](\d\d)\.laz$", re.IGNORECASE)
    sub_map: dict[int, dict[str, Any]] = {}
    for e in entries:
        m = pat.search(e["name"])
        if m:
            sub_map[int(m.group(1))] = e
    info = {
        "sheet": sheet,
        "url": url,
        "total_bytes": total,
        "entries": entries,
        "sub_map": sub_map,
        "all_standard_names": bool(entries) and (len(sub_map) == len(entries)),
    }
    _SHEET_CD_MEM[sheet] = info
    return "OK", info


def peek_las_bbox(cli: httpx.Client, url: str, ent: dict[str, Any]) -> tuple[float, float, float, float] | None:
    lh_off = int(ent["lh_offset"])
    cm = int(ent["comp_method"])
    st, raw = _http_range_get(cli, url, lh_off, lh_off + 4095)
    if st != "OK" or not raw or len(raw) < 30 or raw[:4] != b"PK\x03\x04":
        return None
    lfn, lex = struct.unpack_from("<HH", raw, 26)
    payload = raw[30 + lfn + lex :]
    if cm == 8:
        try:
            hdr = zlib.decompressobj(-zlib.MAX_WBITS).decompress(payload, 512)
        except Exception:
            return None
    else:
        hdr = payload[:512]
    if len(hdr) < 227 or hdr[:4] != b"LASF":
        return None
    maxx, minx, maxy, miny, _, _ = struct.unpack_from("<dddddd", hdr, 179)
    return (float(minx), float(miny), float(maxx), float(maxy))


def find_tile_entry(cli: httpx.Client, sinfo: dict[str, Any], kx: int, ky: int, sub_idx: int) -> dict[str, Any] | None:
    """O(1) zero-HTTP lookup for standard `{sheet}[-_]{sub_idx:02d}.laz` sheets; bbox fallback only for exotic sheets."""
    sub_map = sinfo.get("sub_map") or {}
    if sinfo.get("all_standard_names"):
        return sub_map.get(sub_idx)

    # Exotic fallback (never triggered on standard NŽT Lidar_DR_LT sheets)
    if sub_idx in sub_map:
        return sub_map[sub_idx]
    entries = sinfo["entries"]
    url = sinfo["url"]
    cx_m, cy_m = kx * 1000.0 + 500.0, ky * 1000.0 + 500.0
    for e in entries:
        bb = e.get("bbox")
        if bb and bb[0] <= cx_m <= bb[2] and bb[1] <= cy_m <= bb[3]:
            return e
    for e in entries:
        if e.get("bbox") is None:
            bb_t = peek_las_bbox(cli, url, e)
            if bb_t is not None:
                e["bbox"] = list(bb_t)
                if bb_t[0] <= cx_m <= bb_t[2] and bb_t[1] <= cy_m <= bb_t[3]:
                    return e
    return None


def stream_rasterize_tile_to_tli(
    cli: httpx.Client,
    sinfo: dict[str, Any],
    entry: dict[str, Any],
    kx: int,
    ky: int,
    *,
    codec: str = "lzma",
    use_gpu: bool = True,
) -> tuple[bytes | None, dict[str, Any]]:
    """Single-HTTP-GET stream of 1 km `.laz` -> GPU/CPU rasterize -> compact `.tli` bytes!"""
    t0 = time.perf_counter()
    url = sinfo["url"]
    total_zip_bytes = int(sinfo.get("total_bytes") or 0)
    lh_off = int(entry["lh_offset"])
    comp_sz = int(entry["comp_size"])
    cm = int(entry["comp_method"])

    # Request local header + exact compressed payload in ONE HTTP GET (0 extra metadata requests!)
    req_end = lh_off + 4096 + comp_sz - 1
    if total_zip_bytes > 0:
        req_end = min(total_zip_bytes - 1, req_end)

    # Dynamic stream timeout: allows down to ~0.55 MB/s even on 650 MB dense forest tiles
    max_stream_s = max(360.0, (comp_sz / 1_000_000.0) * 1.8)
    tx0, ty0 = kx * 1000.0, ky * 1000.0
    use_cuda = bool(use_gpu and HAS_CUDA)

    g2_sums = g2_cnts = b05_max = v2_max = None
    total_pts = 0
    ground_pts = 0
    bin_ms = 0.0
    last_err = "unknown"
    rl_attempts = 0
    succeeded = False

    for attempt in range(4):
        # Always reset accumulators cleanly on every attempt (never double-count on retry!)
        if use_cuda:
            import torch
            dev = torch.device("cuda")
            g2_sums = torch.zeros(DTM_N * DTM_N, dtype=torch.float64, device=dev)
            g2_cnts = torch.zeros(DTM_N * DTM_N, dtype=torch.int32, device=dev)
            b05_max = torch.full((BLD_N * BLD_N,), float("-inf"), dtype=torch.float32, device=dev)
            v2_max = torch.full((VEG_N * VEG_N,), float("-inf"), dtype=torch.float32, device=dev)
        else:
            g2_sums = np.zeros(DTM_N * DTM_N, dtype=np.float64)
            g2_cnts = np.zeros(DTM_N * DTM_N, dtype=np.int32)
            b05_max = np.full(BLD_N * BLD_N, -np.inf, dtype=np.float32)
            v2_max = np.full(VEG_N * VEG_N, -np.inf, dtype=np.float32)

        total_pts = 0
        ground_pts = 0
        bin_ms = 0.0

        try:
            _geoportal_pause(POLITE_DELAY_S)
            deadline = time.monotonic() + max_stream_s
            with cli.stream(
                "GET",
                url,
                headers={"Range": f"bytes={lh_off}-{req_end}"},
                timeout=httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0),
            ) as resp:
                if resp.status_code == 429:
                    last_err = "http_429"
                    _cooldown_on_429(cli, rl_attempts, context=f"tile {kx}_{ky}")
                    rl_attempts += 1
                    continue
                if resp.status_code not in (200, 206):
                    last_err = f"http_{resp.status_code}"
                    if resp.status_code in (500, 502, 503, 504):
                        time.sleep(min(60.0, 8.0 * (attempt + 1)))
                        continue
                    return None, {"error": last_err, "transient": False}

                payload_iter = _iter_zip_payload_after_local_header(resp.iter_bytes(chunk_size=524288), comp_sz)
                raw_stream = _HttpZipMemberStream(payload_iter, cm, deadline)
                buf_stream = io.BufferedReader(raw_stream, buffer_size=4 * 1024 * 1024)
                with laspy.open(buf_stream, laz_backend=laspy.LazBackend.Lazrs) as reader:
                    # Free zero-HTTP bbox sanity check right from LAS header
                    hmin, hmax = reader.header.mins, reader.header.maxs
                    if hmax[0] < tx0 - 50.0 or hmin[0] > tx0 + 1050.0 or hmax[1] < ty0 - 50.0 or hmin[1] > ty0 + 1050.0:
                        return None, {"error": f"las_bbox_mismatch:{hmin[0]:.0f},{hmin[1]:.0f}", "transient": False}

                    for ch in reader.chunk_iterator(2_500_000):
                        tb = time.perf_counter()
                        cc = np.asarray(ch.classification)
                        keep = (cc != 7) & (cc != 18)
                        if not np.any(keep):
                            continue
                        x = np.asarray(ch.x)[keep] - tx0
                        y = np.asarray(ch.y)[keep] - ty0
                        z = np.asarray(ch.z)[keep].astype(np.float32)
                        cc = cc[keep]
                        inb = (x >= 0.0) & (x < 1000.0) & (y >= 0.0) & (y < 1000.0)
                        if not np.any(inb):
                            continue
                        x, y, z, cc = x[inb], y[inb], z[inb], cc[inb]
                        total_pts += int(z.size)

                        if use_cuda:
                            xt = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
                            yt = torch.from_numpy(np.ascontiguousarray(y)).to(dev)
                            zt = torch.from_numpy(np.ascontiguousarray(z)).to(dev)
                            ct = torch.from_numpy(np.ascontiguousarray(cc)).to(dev)
                            f2 = (torch.floor(yt * 0.5).to(torch.int64) * DTM_N + torch.floor(xt * 0.5).to(torch.int64))
                            gm = ct == 2
                            if gm.any():
                                gf = f2[gm]
                                g2_sums.scatter_add_(0, gf, zt[gm].to(torch.float64))
                                g2_cnts.scatter_add_(0, gf, torch.ones_like(gf, dtype=torch.int32))
                                ground_pts += int(gf.numel())
                            bm = ct == 6
                            if bm.any():
                                f05 = (torch.floor(yt[bm] * 2.0).to(torch.int64) * BLD_N + torch.floor(xt[bm] * 2.0).to(torch.int64))
                                b05_max.scatter_reduce_(0, f05, zt[bm], reduce="amax", include_self=True)
                            vm = (ct == 3) | (ct == 4) | (ct == 5)
                            if vm.any():
                                v2_max.scatter_reduce_(0, f2[vm], zt[vm], reduce="amax", include_self=True)
                        else:
                            f2 = (np.floor(y * 0.5).astype(np.int32) * DTM_N + np.floor(x * 0.5).astype(np.int32))
                            gm = cc == 2
                            if np.any(gm):
                                gf = f2[gm]
                                g2_sums += np.bincount(gf, weights=z[gm].astype(np.float64), minlength=DTM_N * DTM_N)
                                g2_cnts += np.bincount(gf, minlength=DTM_N * DTM_N).astype(np.int32)
                                ground_pts += int(gf.size)
                            bm = cc == 6
                            if np.any(bm):
                                f05 = (np.floor(y[bm] * 2.0).astype(np.int32) * BLD_N + np.floor(x[bm] * 2.0).astype(np.int32))
                                np.maximum.at(b05_max, f05, z[bm])
                            vm = (cc == 3) | (cc == 4) | (cc == 5)
                            if np.any(vm):
                                np.maximum.at(v2_max, f2[vm], z[vm])
                        bin_ms += (time.perf_counter() - tb) * 1000.0
            succeeded = True
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(45.0, 5.0 * (attempt + 1)))

    if not succeeded:
        return None, {"error": last_err, "transient": True}

    if ground_pts < 200:
        return None, {"error": "insufficient_ground_pts", "ground_pts": ground_pts, "transient": False}

    if use_cuda:
        g2_sums_np = g2_sums.cpu().numpy()
        g2_cnts_np = g2_cnts.cpu().numpy()
        b05_np = b05_max.cpu().numpy()
        v2_np = v2_max.cpu().numpy()
    else:
        g2_sums_np, g2_cnts_np, b05_np, v2_np = g2_sums, g2_cnts, b05_max, v2_max

    # Interpolate bare-earth 2.0 m DTM voids cleanly (buildings/water)
    dtm2 = np.where(g2_cnts_np > 0, g2_sums_np / np.maximum(g2_cnts_np, 1), np.nan).reshape(DTM_N, DTM_N).astype(np.float32)
    outlier = _slope_aware_ground_outlier_mask(dtm2)
    if np.any(outlier):
        dtm2[outlier] = np.nan
    valid = np.isfinite(dtm2)
    if not valid.all() and int(valid.sum()) >= 4:
        rr, cc_i = np.nonzero(valid)
        pts = np.column_stack([cc_i.astype(np.float64), rr.astype(np.float64)])
        vals = dtm2[rr, cc_i].astype(np.float64)
        mr, mc = np.nonzero(~valid)
        qpts = np.column_stack([mc.astype(np.float64), mr.astype(np.float64)])
        lin = LinearNDInterpolator(pts, vals)(qpts)
        still = ~np.isfinite(lin)
        if np.any(still):
            lin[still] = NearestNDInterpolator(pts, vals)(qpts[still])
        dtm2[mr, mc] = lin.astype(np.float32)

    bld05 = np.where(np.isfinite(b05_np), b05_np, np.nan).reshape(BLD_N, BLD_N).astype(np.float32)
    veg2 = np.where(np.isfinite(v2_np), v2_np, np.nan).reshape(VEG_N, VEG_N).astype(np.float32)

    tli_bytes = encode_tli_tile(kx, ky, dtm2, bld05, veg2, total_pts=total_pts, codec=codec)
    dt = time.perf_counter() - t0
    return tli_bytes, {
        "kb": round(len(tli_bytes) / 1024.0, 1),
        "raw_mb": round(comp_sz / 1e6, 1),
        "pts": total_pts,
        "seconds": round(dt, 1),
        "bin_ms": round(bin_ms, 0),
        "gpu": use_cuda,
    }


#@title 4. Build Sheet-Grouped, Sheet-Sharded Priority Tile Queue (Zero Overlap!)
TIER1_HUBS = [
    ("Vilnius", 582, 6062, 13),
    ("Kaunas", 494, 6085, 11),
    ("Klaipėda", 319, 6178, 9),
    ("Šiauliai", 456, 6200, 7),
    ("Panevėžys", 522, 6178, 7),
    ("Palanga", 317, 6202, 5),
    ("Nida / Curonian Spit", 310, 6135, 6),
    ("Juodkrantė / Smiltynė", 315, 6160, 6),
    ("Trakai", 560, 6057, 5),
    ("Druskininkai", 498, 5987, 5),
    ("Birštonas", 502, 6051, 4),
    ("Alytus", 503, 6029, 6),
    ("Marijampolė", 458, 6047, 5),
    ("Kernavė", 554, 6084, 3),
]

TIER2_HUBS = [
    ("Utena", 600, 6152, 4), ("Telšiai", 390, 6208, 4), ("Tauragė", 390, 6125, 4),
    ("Ukmergė", 549, 6125, 4), ("Visaginas", 652, 6164, 4), ("Plungė", 365, 6199, 4),
    ("Kretinga", 329, 6198, 4), ("Šilutė", 339, 6136, 4), ("Radviliškis", 471, 6186, 4),
    ("Gargždai", 336, 6178, 4), ("Jonava", 518, 6105, 4), ("Kėdainiai", 498, 6128, 4),
    ("Mažeikiai", 399, 6243, 4), ("Elektrėnai", 542, 6072, 4), ("Jurbarkas", 422, 6105, 4),
    ("Rokiškis", 599, 6204, 4), ("Biržai", 547, 6230, 4), ("Anykščiai", 569, 6155, 4),
    ("Molėtai", 591, 6122, 4), ("Ignalina", 638, 6135, 4), ("Zarasai", 640, 6179, 4),
    ("Varėna", 536, 6008, 4), ("Švenčionys", 638, 6112, 4), ("Prienai", 497, 6056, 3),
    ("Vilkaviškis", 438, 6057, 3), ("Šakiai", 440, 6091, 3), ("Raseiniai", 444, 6138, 3),
    ("Kelmė", 432, 6167, 3), ("Skuodas", 349, 6240, 3), ("Šalčininkai", 589, 6020, 3),
    ("Širvintos", 561, 6101, 3), ("Kaišiadorys", 529, 6081, 3), ("Pasvalys", 524, 6213, 3),
    ("Kupiškis", 560, 6190, 3), ("Pakruojis", 491, 6204, 3), ("Joniškis", 476, 6233, 3),
    ("Akmenė", 422, 6235, 3), ("Šilalė", 386, 6152, 3), ("Rietavas", 369, 6178, 3),
    ("Pagėgiai", 366, 6113, 3), ("Lazdijai", 469, 6011, 3), ("Kalvarija", 451, 6031, 3),
    ("Kazlų Rūda", 468, 6068, 3), ("Šventoji", 319, 6213, 3), ("Ventė / Rusnė", 324, 6135, 5),
]


def sheet_belongs_to_shard(sheet: str, shard_idx: int, total_shards: int) -> bool:
    if total_shards <= 1:
        return True
    return (zlib.crc32(sheet.encode("ascii")) % total_shards) == shard_idx


def _tiles_from_hubs(hubs: list[tuple[str, int, int, int]]) -> list[tuple[int, int]]:
    out = []
    seen = set()
    for _, cx, cy, r in hubs:
        ring = []
        for kx in range(cx - r, cx + r + 1):
            for ky in range(cy - r, cy + r + 1):
                d2 = (kx - cx) ** 2 + (ky - cy) ** 2
                if d2 <= r * r and (kx, ky) not in seen:
                    ring.append((d2, kx, ky))
        ring.sort()
        for _, kx, ky in ring:
            seen.add((kx, ky))
            out.append((kx, ky))
    return out


def build_tile_queue(tier: str, shard_idx: int = 0, total_shards: int = 1) -> tuple[list[tuple[int, int]], int]:
    t1 = _tiles_from_hubs(TIER1_HUBS)
    if tier == "tier1_major_cities":
        full = t1
    else:
        seen = set(t1)
        t2 = [k for k in _tiles_from_hubs(TIER2_HUBS) if k not in seen]
        seen.update(t2)
        if tier == "tier2_all_towns_and_parks":
            full = t1 + t2
        else:
            t3 = []
            for sh_x in range(305, 690, 5):
                for sh_y in range(5975, 6270, 5):
                    for dx in range(5):
                        for dy in range(5):
                            k = (sh_x + dx, sh_y + dy)
                            if k not in seen:
                                seen.add(k)
                                t3.append(k)
            full = t1 + t2 + t3

    # Deterministic sheet-level sharding: no two shards touch the same tile OR the same Geoportal .zip sheet!
    mine = [k for k in full if sheet_belongs_to_shard(lks94_km_to_sheet(k[0], k[1])[0], shard_idx, total_shards)]

    # Group tiles contiguously by 5 km sheet while preserving strict city hub priority order!
    # -> Only 1 HEAD + ZIP directory fetch every ~20-25 minutes instead of jumping between sheets.
    sheet_first_rank: dict[str, int] = {}
    for rank, (kx, ky) in enumerate(mine):
        sh = lks94_km_to_sheet(kx, ky)[0]
        if sh not in sheet_first_rank:
            sheet_first_rank[sh] = rank
    mine.sort(key=lambda k: (sheet_first_rank[lks94_km_to_sheet(k[0], k[1])[0]], k[0], k[1]))
    return mine, len(full)

def _run_shard(args: argparse.Namespace) -> int:
    global METADATA_DELAY_S, POLITE_DELAY_S, _ON_RATE_LIMIT_FLUSH
    METADATA_DELAY_S = float(args.metadata_delay)
    POLITE_DELAY_S = float(args.polite_delay)

    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token and not args.dry_run:
        print("ERROR: HF_TOKEN environment variable is required (unless --dry-run).", file=sys.stderr)
        return 1

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    hf_repo_id = args.repo_id.strip()
    hf_prefix = args.prefix.strip().strip("/")
    shard_index = int(args.shard_index)
    total_shards = int(args.total_shards)
    assert total_shards >= 1 and 0 <= shard_index < total_shards, f"Invalid shard {shard_index}/{total_shards}"

    queue, full_count = build_tile_queue(args.tier, shard_index, total_shards)
    n_sheets = len({lks94_km_to_sheet(kx, ky)[0] for kx, ky in queue})
    print(
        f"[GH Shard {shard_index}/{total_shards}] Tier `{args.tier}` total={full_count:,} | "
        f"this shard={len(queue):,} tiles across {n_sheets:,} sheets | max_run={args.max_run_minutes:.0f}m",
        flush=True,
    )

    api = None
    existing_keys: set[str] = set()
    known_global_bytes = 0
    confirmed_404_sheets: set[str] = set()
    shard_state_path = f"{hf_prefix}/_shards_gh/shard_{shard_index}_of_{total_shards}.json"

    if not args.dry_run:
        api = HfApi(token=hf_token)
        print(f"Scanning existing tiles & exact sizes in hf://datasets/{hf_repo_id}/{hf_prefix}/ ...", flush=True)
        shard_json_files: list[str] = []
        for item in api.list_repo_tree(repo_id=hf_repo_id, path_in_repo=hf_prefix, recursive=True, repo_type="dataset"):
            rf = getattr(item, "path", "")
            sz = int(getattr(item, "size", 0) or 0)
            if rf.endswith(".tli"):
                existing_keys.add(rf.rsplit("/", 1)[-1][:-4])
                known_global_bytes += sz
            elif ("/_shards_v3/" in rf or "/_shards_gh/" in rf) and rf.endswith(".json"):
                shard_json_files.append(rf)

        # Merge confirmed 404 sea/border sheets from ALL Colab v3 & GitHub Actions shards (read-only!)
        for rf in shard_json_files:
            try:
                sp = hf_hub_download(repo_id=hf_repo_id, filename=rf, repo_type="dataset", token=hf_token)
                sd = json.loads(Path(sp).read_text(encoding="utf-8"))
                confirmed_404_sheets.update(sd.get("confirmed_404_sheets", []))
            except Exception:
                pass
        print(
            f"Repo already has {len(existing_keys):,} tiles ({known_global_bytes / 1e9:.3f} GB exact) | "
            f"Confirmed 404 sea/border sheets: {len(confirmed_404_sheets)}",
            flush=True,
        )
    else:
        out_dir = Path(args.dry_run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in out_dir.rglob("*.tli"):
            existing_keys.add(p.stem)
            known_global_bytes += p.stat().st_size
        print(f"DRY-RUN dir `{out_dir}`: {len(existing_keys):,} existing tiles", flush=True)

    todo = [k for k in queue if f"{k[0]}_{k[1]}" not in existing_keys]
    if args.max_tiles > 0:
        todo = todo[: args.max_tiles]
    print(f"[GH Shard {shard_index}/{total_shards}] Remaining tiles to process: {len(todo):,}", flush=True)

    if not todo:
        print(f"[GH Shard {shard_index}/{total_shards}] DONE — 0 tiles remaining!", flush=True)
        return 0

    max_bytes = int(args.max_storage_gb * 1e9)
    if known_global_bytes >= max_bytes:
        print(f"Repo already at MAX_STORAGE_GB cap ({known_global_bytes / 1e9:.3f} / {args.max_storage_gb:.2f} GB) — exiting cleanly!", flush=True)
        return 0

    pending_ops: list = []
    pending_names: list[str] = []
    baked_this_run = 0
    failed_this_run = 0
    bytes_this_run = 0
    t_run0 = time.perf_counter()
    last_commit_ts = t_run0
    run_deadline = t_run0 + max(1.0, args.max_run_minutes) * 60.0
    dirty_404 = False

    def _flush(force: bool = False) -> None:
        nonlocal pending_ops, pending_names, last_commit_ts, dirty_404
        if args.dry_run:
            return
        if not pending_ops and not (force and dirty_404):
            return
        age_min = (time.perf_counter() - last_commit_ts) / 60.0
        if not force and len(pending_ops) < max(1, args.commit_batch_size) and age_min < max(1.0, args.commit_max_minutes):
            return

        ops = list(pending_ops)
        shard_state = {
            "baker_version": 4,
            "runner": "github-actions",
            "shard_index": shard_index,
            "total_shards": total_shards,
            "tier": args.tier,
            "codec": args.codec,
            "baked_this_run": baked_this_run,
            "bytes_this_run": bytes_this_run,
            "confirmed_404_sheets": sorted(confirmed_404_sheets),
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        ops.append(CommitOperationAdd(
            path_in_repo=shard_state_path,
            path_or_fileobj=json.dumps(shard_state, indent=2).encode("utf-8"),
        ))
        n_up = len(pending_names)
        msg = (
            f"[gh shard {shard_index}/{total_shards}] Add {n_up} LiDAR TLI1 tiles ({pending_names[0]}..{pending_names[-1]})"
            if n_up > 0
            else f"[gh shard {shard_index}/{total_shards}] Update confirmed 404 border sheets ({len(confirmed_404_sheets)})"
        )
        t_up = time.perf_counter()
        for att in range(8):
            try:
                api.create_commit(repo_id=hf_repo_id, repo_type="dataset", operations=ops, commit_message=msg)
                print(
                    f"  >>> [GH S{shard_index}/{total_shards}] Committed {n_up} tiles in {time.perf_counter()-t_up:.1f}s! "
                    f"(Run: {baked_this_run} tiles, {bytes_this_run/1e6:.1f} MB | Repo: {(known_global_bytes + bytes_this_run)/1e9:.3f} GB)",
                    flush=True,
                )
                pending_ops = []
                pending_names = []
                dirty_404 = False
                last_commit_ts = time.perf_counter()
                return
            except Exception as exc:
                wait_s = random.uniform(4.0, 12.0) * (att + 1)
                print(f"  [HF commit retry {att+1}/8 in {wait_s:.1f}s]: {exc}", flush=True)
                time.sleep(wait_s)

    _ON_RATE_LIMIT_FLUSH = lambda: _flush(force=True)

    def _process_list(cli: httpx.Client, tiles: list[tuple[int, int]], label: str) -> list[tuple[int, int]]:
        nonlocal baked_this_run, failed_this_run, bytes_this_run, dirty_404
        retry_later: list[tuple[int, int]] = []
        temp_failed_sheets: set[str] = set()

        for idx, (kx, ky) in enumerate(tiles, 1):
            if time.perf_counter() >= run_deadline:
                print(f"[GH S{shard_index}] Reached graceful MAX_RUN_MINUTES={args.max_run_minutes:.0f}m — flushing & exiting cleanly!", flush=True)
                break
            if f"{kx}_{ky}" in existing_keys:
                continue
            if (known_global_bytes + bytes_this_run) >= max_bytes:
                print(f"[GH S{shard_index}] Reached MAX_STORAGE_GB cap ({args.max_storage_gb:.2f} GB) — stopping cleanly!", flush=True)
                break

            sheet, sub_idx = lks94_km_to_sheet(kx, ky)
            if sheet in confirmed_404_sheets:
                continue
            if sheet in temp_failed_sheets:
                retry_later.append((kx, ky))
                continue

            dir_status, sinfo = read_sheet_directory(cli, sheet)
            if dir_status == "NOT_FOUND":
                confirmed_404_sheets.add(sheet)
                dirty_404 = True
                print(f"[{label} GH-S{shard_index} {idx}/{len(tiles)}] 404 sheet {sheet}.zip", flush=True)
                continue
            if dir_status != "OK" or sinfo is None:
                temp_failed_sheets.add(sheet)
                retry_later.append((kx, ky))
                print(f"[{label} GH-S{shard_index} {idx}/{len(tiles)}] DEFER sheet {sheet}.zip ({dir_status})", flush=True)
                continue

            ent = find_tile_entry(cli, sinfo, kx, ky, sub_idx)
            if ent is None:
                continue

            tli_bytes, st = stream_rasterize_tile_to_tli(cli, sinfo, ent, kx, ky, codec=args.codec, use_gpu=False)
            if tli_bytes is None:
                if st.get("transient"):
                    retry_later.append((kx, ky))
                    print(f"[{label} GH-S{shard_index} {idx}/{len(tiles)}] DEFER {kx}_{ky} ({sheet}): {st}", flush=True)
                else:
                    failed_this_run += 1
                    print(f"[{label} GH-S{shard_index} {idx}/{len(tiles)}] SKIP {kx}_{ky} ({sheet}): {st}", flush=True)
                continue

            rel_path = f"{hf_prefix}/{kx}/{kx}_{ky}.tli"
            if not args.dry_run:
                pending_ops.append(CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=tli_bytes))
                pending_names.append(f"{kx}_{ky}")
            else:
                out_p = Path(args.dry_run_dir) / str(kx) / f"{kx}_{ky}.tli"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(tli_bytes)

            baked_this_run += 1
            bytes_this_run += len(tli_bytes)
            existing_keys.add(f"{kx}_{ky}")

            avg_kb = (bytes_this_run / max(1, baked_this_run)) / 1024.0
            elapsed_m = (time.perf_counter() - t_run0) / 60.0
            print(
                f"[{label} GH-S{shard_index} {idx}/{len(tiles)}] OK {kx}_{ky}.tli ({sheet}) | "
                f"{st['kb']:5.1f} KB (from {st['raw_mb']:5.1f} MB LAZ) | {st['seconds']:4.1f}s | "
                f"avg {avg_kb:.0f} KB/tile, {elapsed_m:.1f}m",
                flush=True,
            )
            _flush(force=False)

        return retry_later

    with httpx.Client(
        timeout=httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0),
        follow_redirects=True,
        http2=False,
        headers={"User-Agent": USER_AGENT},
    ) as cli:
        try:
            deferred = _process_list(cli, todo, "P1")
            if deferred and time.perf_counter() < (run_deadline - 180.0) and (known_global_bytes + bytes_this_run) < max_bytes:
                _flush(force=True)
                print(f"--- Recovery Pass (P2): retrying {len(deferred)} deferred tiles after 60s ---", flush=True)
                time.sleep(60.0)
                cli.cookies.clear()
                _process_list(cli, deferred, "P2")
        finally:
            _flush(force=True)
            _ON_RATE_LIMIT_FLUSH = None

    print(
        f"\nDONE [GH Shard {shard_index}/{total_shards}]! "
        f"Baked {baked_this_run} new tiles ({bytes_this_run/1e6:.1f} MB) | Skips: {failed_this_run}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Lithuania 0.5m LiDAR -> TLI1 shard baker")
    ap.add_argument("--repo-id", default="JonassSp/tenai-lithuania-lidar")
    ap.add_argument("--prefix", default="tli_v1")
    ap.add_argument("--shard-index", type=int, default=int(os.environ.get("SHARD_INDEX", "0")))
    ap.add_argument("--total-shards", type=int, default=int(os.environ.get("TOTAL_SHARDS", "8")))
    ap.add_argument("--tier", default="tier3_all_lithuania", choices=["tier1_major_cities", "tier2_all_towns_and_parks", "tier3_all_lithuania"])
    ap.add_argument("--codec", default="lzma", choices=["lzma", "zlib"])
    ap.add_argument("--max-storage-gb", type=float, default=20.0)
    ap.add_argument("--commit-batch-size", type=int, default=15)
    ap.add_argument("--commit-max-minutes", type=float, default=15.0)
    ap.add_argument("--metadata-delay", type=float, default=2.5)
    ap.add_argument("--polite-delay", type=float, default=1.0)
    ap.add_argument("--max-run-minutes", type=float, default=310.0)
    ap.add_argument("--max-tiles", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-dir", default="tli_local_out")
    return _run_shard(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
