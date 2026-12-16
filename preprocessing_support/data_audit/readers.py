"""Bounded, read-only file inspection primitives."""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import math
import re
import tarfile
import zipfile
from io import BytesIO
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd


MAX_NPY_HEADER_BYTES = 10_000


def file_format(path: Path) -> str:
    if path.name.lower().endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        return "tar"
    return path.suffix.lower().lstrip(".") or "text"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path: Path, limit: int):
    if path.stat().st_size > limit:
        raise ValueError(f"JSON exceeds the configured {limit}-byte inspection budget")
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def npy_header(handle) -> dict:
    npy_format = np.lib.format
    version = npy_format.read_magic(handle)
    if version not in {(1, 0), (2, 0), (3, 0)}:
        raise ValueError(f"Unsupported NPY format version: {version}")
    # Bound the stream read before handing an untrusted length to a reader.
    length_bytes = 2 if version == (1, 0) else 4
    encoded_length = handle.read(length_bytes)
    if len(encoded_length) != length_bytes:
        raise ValueError("Truncated NPY header length")
    header_length = int.from_bytes(encoded_length, "little")
    if header_length > MAX_NPY_HEADER_BYTES:
        raise ValueError(f"NPY header exceeds the {MAX_NPY_HEADER_BYTES}-byte limit")
    raw_header = handle.read(header_length)
    if len(raw_header) != header_length:
        raise ValueError("Truncated NPY header")

    if version == (3, 0):
        # The public header readers cover v1 and v2. v3 uses UTF-8 for field names.
        try:
            header = ast.literal_eval(raw_header.decode("utf-8").strip())
        except SyntaxError as exc:
            raise ValueError("Invalid NPY v3 header syntax") from exc
        if not isinstance(header, dict) or set(header) != {"shape", "fortran_order", "descr"}:
            raise ValueError("Invalid NPY v3 header fields")
        shape, fortran_order = header["shape"], header["fortran_order"]
        if (
            not isinstance(shape, tuple)
            or any(type(size) is not int or size < 0 for size in shape)
            or not isinstance(fortran_order, bool)
        ):
            raise ValueError("Invalid NPY v3 shape or memory order")
        try:
            dtype = npy_format.descr_to_dtype(header["descr"])
        except TypeError as exc:
            raise ValueError("Invalid NPY v3 dtype descriptor") from exc
    else:
        reader = npy_format.read_array_header_1_0 if version == (1, 0) else npy_format.read_array_header_2_0
        shape, fortran_order, dtype = reader(
            BytesIO(encoded_length + raw_header), max_header_size=MAX_NPY_HEADER_BYTES,
        )
    return {
        "shape": list(shape), "dtype": str(dtype), "fortran_order": bool(fortran_order),
        "object_dtype": bool(dtype.hasobject), "nbytes": math.prod(shape) * dtype.itemsize,
        "data_offset": handle.tell(),
    }


def numpy_headers(path: Path) -> dict:
    if path.suffix.lower() == ".npy":
        with path.open("rb") as handle:
            header = npy_header(handle)
        if not header["object_dtype"] and path.stat().st_size < header["data_offset"] + header["nbytes"]:
            raise ValueError("truncated NPY array")
        return {path.stem: header}
    result = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if not member.filename.endswith(".npy"):
                continue
            key = member.filename[:-4]
            if key in result:
                raise ValueError(f"duplicate NPZ array name: {key}")
            with archive.open(member) as handle:
                header = npy_header(handle)
            if not header["object_dtype"] and member.file_size < header["data_offset"] + header["nbytes"]:
                raise ValueError(f"truncated NPZ member: {key}")
            result[key] = header
    if not result:
        raise ValueError("NPZ contains no NPY arrays")
    return result


def safe_npz_array(path: Path, key: str, header: dict, budget: int) -> np.ndarray | None:
    if header["object_dtype"] or header["data_offset"] + header["nbytes"] > budget:
        return None
    with np.load(path, allow_pickle=False) as archive:
        return archive[key]


def numeric_npz_prefix(path: Path, key: str, items: int, byte_limit: int) -> np.ndarray | None:
    """Read a bounded flattened prefix in storage order, without unpickling."""
    with zipfile.ZipFile(path) as archive, archive.open(f"{key}.npy") as handle:
        header = npy_header(handle)
        dtype = np.dtype(header["dtype"]) if not header["object_dtype"] else None
        if dtype is None or dtype.kind not in "biuf" or not dtype.itemsize:
            return None
        count = min(items, byte_limit // dtype.itemsize, math.prod(header["shape"]))
        raw = handle.read(count * dtype.itemsize)
        if len(raw) != count * dtype.itemsize:
            raise ValueError(f"Truncated numerical array prefix: {key}")
        return np.frombuffer(raw, dtype=dtype)


def table_profile(path: Path, rows: int) -> dict:
    open_file = gzip.open if path.suffix.lower() == ".gz" else open
    with open_file(path, "rb") as handle:
        prefix = handle.read(256 * 1024)
    encoding = "utf-8-sig" if prefix.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        text = prefix.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1252"
        text = prefix.decode(encoding, errors="replace")
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not lines:
        return {"encoding": encoding, "scope": "bounded sample", "sample_rows": 0}
    delimiter = {"csv": ",", "tsv": "\t", "rdb": "\t"}.get(file_format(path))
    if path.name.lower().endswith(".csv.gz"):
        delimiter = ","
    if delimiter is None:
        delimiter = csv.Sniffer().sniff(lines[0], delimiters=";,\t|").delimiter
    reader = csv.reader(lines, delimiter=delimiter)
    columns = [item.strip() for item in next(reader)]
    if file_format(path) == "rdb":
        next(reader, None)
    records = [row for row in islice(reader, rows) if len(row) == len(columns)]
    kinds = {}
    for index, key in enumerate(columns):
        values = [row[index].strip() for row in records if row[index].strip()]
        try:
            for value in values:
                float(value.replace(",", ".") if delimiter != "," else value)
            kinds[key] = "numeric-like" if values else "empty in sample"
        except ValueError:
            kinds[key] = "text"
    time_keys = [key for key in columns if key == "" or re.search("time|date", key, re.I)]
    node_keys = [key for key in columns if re.search(r"site_no|station|sensor|lclid|household|location_id|node_id", key, re.I)]
    mask_keys = [key for key in columns if re.search(r"mask|qualif|approv|quality|observed|available|_cd$", key, re.I)]
    values = [key for key, kind in kinds.items() if kind == "numeric-like" and key not in time_keys + node_keys + mask_keys]
    return {
        "encoding": encoding, "delimiter": delimiter, "columns": columns, "sample_dtypes": kinds,
        "sample_records": records, "sample_rows": len(records), "scope": "bounded prefix sample",
        "time_candidates": time_keys, "node_id_candidates": node_keys, "observation_candidates": values,
        "quality_candidates": mask_keys, "orientation": "long candidate" if node_keys else "wide candidate",
    }


def gdb_catalog_hint(path: Path) -> list[str]:
    names = {"NHDFlowline", "NHDPlusFlow", "NHDPlusFlowlineVAA", "NHDPlusCatchment", "WBDHU4", "WBDHU8", "WBDHU12"}
    found = set()
    # FileGDB system catalog. This is a byte-string hint, independent of GDAL.
    catalog = path / "a00000001.gdbtable"
    if catalog.is_file():
        with catalog.open("rb") as handle:
            content = handle.read(1024 * 1024)
        for name in names:
            pattern = rf"(?<![\w]){name}(?![\w])"
            if any(re.search(pattern, content.decode(encoding, errors="ignore")) for encoding in ("latin1", "utf-16le")):
                found.add(name)
            elif name.encode("utf-16le") in content:
                found.add(name)
    return sorted(found)


def gis_profile(path: Path, enabled: bool) -> dict:
    hint = gdb_catalog_hint(path) if path.suffix.lower() == ".gdb" else []
    if not enabled:
        return {"status": "UNVERIFIED", "reason": "GIS inspection disabled", "catalog_hints": hint}
    try:
        import pyogrio
    except ImportError:
        return {"status": "DEPENDENCY_MISSING", "reason": "Optional pyogrio/GDAL is unavailable", "catalog_hints": hint}
    layers = []
    for name, geometry in pyogrio.list_layers(path):
        try:
            info = pyogrio.read_info(path, layer=name, force_feature_count=False)
            fields = list(info["fields"])
            layers.append({
                "name": name, "geometry_type": geometry, "crs": info["crs"],
                "feature_count": int(info["features"]) if info["features"] >= 0 else None,
                "fields": fields,
                "reach_and_connectivity_fields": [
                    field for field in fields if re.search(r"nhdp|comid|reach|flowdir|hydroseq|vpuid", field, re.I)
                ],
            })
        except Exception as exc:
            layers.append({"name": name, "geometry_type": geometry, "error": str(exc)})
    result = {"status": "PARTIAL" if any("error" in layer for layer in layers) else "PRESENT",
              "layers": layers, "catalog_hints": hint}
    huc = next((layer for layer in layers if layer["name"] == "WBDHU4" and "HUC4" in layer.get("fields", [])), None)
    if huc and huc["feature_count"] is not None and huc["feature_count"] <= 1000:
        codes = pyogrio.read_dataframe(path, layer="WBDHU4", columns=["HUC4"], read_geometry=False)
        result["wbd_huc4_values"] = sorted(set(codes["HUC4"].dropna().astype(str)))
    return result


def container_profile(path: Path, kind: str, deep: bool, gis: bool) -> dict:
    if kind in {"npy", "npz"}:
        result = {"arrays": numpy_headers(path), "scope": "NumPy headers only"}
        if kind == "npz" and deep:
            with zipfile.ZipFile(path) as archive:
                if bad := archive.testzip():
                    raise ValueError(f"ZIP CRC failure in {bad}")
            result["scope"] = "NumPy headers and ZIP CRC"
        return result
    if kind in {"zip", "xlsx"}:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if deep and (bad := archive.testzip()):
                raise ValueError(f"ZIP CRC failure in {bad}")
            return {
                "member_count": len(members), "member_examples": [m.filename for m in members[:12]],
                "uncompressed_bytes": sum(m.file_size for m in members),
                "scope": "directory and member CRCs" if deep else "ZIP central directory only",
            }
    if kind in {"gz", "gzip"}:
        with gzip.open(path, "rb") as handle:
            handle.read(4096)
            if deep:
                while handle.read(1024 * 1024):
                    pass
        return {"scope": "complete gzip stream and CRC" if deep else "gzip prefix only"}
    if kind == "tar":
        with tarfile.open(path, "r:*") as archive:
            first = archive.next()
            return {"first_member": first.name if first else None, "scope": "first TAR header"}
    if kind in {"gdb", "gpkg", "shp"}:
        return gis_profile(path, gis)
    if kind == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            return {"status": "DEPENDENCY_MISSING", "reason": "Optional pyarrow is unavailable"}
        file = pq.ParquetFile(path)
        try:
            return {"columns": file.schema.names, "row_count": file.metadata.num_rows, "scope": "Parquet footer"}
        finally:
            file.close()
    return {}
