"""
I/O utilities for reading and writing MATLAB (.mat) and NumPy (.npz) files.
Performs no unit conversions or physical scaling.
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Union

import numpy as np
import scipy.io as sio

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False


PathLike = Union[str, Path]


# MATLAB (.mat) Readers & Writers

def load_mat(
    filepath: PathLike,
    keys: Iterable[str] | None = None,
    squeeze: bool = True,
) -> dict[str, Any]:
    """
    Load variables from a MATLAB .mat file (v5/v7 or v7.3 HDF5) as raw NumPy arrays.
    Performs no unit conversions or physical scaling.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"MATLAB file not found: {path}")

    requested_keys = set(keys) if keys is not None else None

    try:
        raw = sio.loadmat(path, squeeze_me=squeeze, struct_as_record=False)
        data = {
            k: v
            for k, v in raw.items()
            if not k.startswith("__") and (requested_keys is None or k in requested_keys)
        }
    except NotImplementedError:
        if not HAS_H5PY:
            raise ImportError(
                f"'{path.name}' is a MATLAB v7.3 (HDF5) file. Install 'h5py' to read it."
            )
        data = _load_mat_v73(path, requested_keys=requested_keys, squeeze=squeeze)

    if requested_keys is not None:
        missing = requested_keys - set(data.keys())
        if missing:
            raise KeyError(
                f"Keys {sorted(missing)} not found in '{path.name}'. Available: {sorted(data.keys())}"
            )

    return data


def _load_mat_v73(
    filepath: Path,
    requested_keys: set | None = None,
    squeeze: bool = True,
) -> dict[str, Any]:
    """Internal reader for MATLAB v7.3 (HDF5) files with axis-order restoration."""
    data: dict[str, Any] = {}
    with h5py.File(filepath, "r") as f:
        for k in f:
            if k.startswith("#") or (requested_keys is not None and k not in requested_keys):
                continue
            item = f[k]
            if isinstance(item, h5py.Dataset):
                arr = np.array(item)
                # Handle HDF5 compound complex numbers if stored as {'real', 'imag'}
                if arr.dtype.names and {"real", "imag"}.issubset(arr.dtype.names):
                    arr = arr["real"] + 1j * arr["imag"]
                arr = arr.T
                if squeeze:
                    arr = np.squeeze(arr)
                data[k] = arr
    return data


def load_mat_variable(
    filepath: PathLike,
    key: str,
    squeeze: bool = True,
) -> Any:
    """Convenience wrapper to extract a single named variable from a .mat file."""
    return load_mat(filepath, keys=[key], squeeze=squeeze)[key]


def save_mat(
    filepath: PathLike,
    data: dict[str, Any],
    do_compression: bool = True,
) -> None:
    """
    Save a dictionary of arrays/scalars to a MATLAB v5/v7 .mat file.
    Filters out None values since scipy.io.savemat does not support None.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_data = {k: v for k, v in data.items() if v is not None}
    sio.savemat(path, clean_data, do_compression=do_compression)


# NumPy (.npz) Readers & Writers

def save_npz(
    filepath: PathLike,
    data: dict[str, Any],
    compressed: bool = True,
) -> None:
    """
    Save a dictionary of arrays/scalars to a NumPy .npz archive.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_data = {k: v for k, v in data.items() if v is not None}

    if compressed:
        np.savez_compressed(path, **clean_data)
    else:
        np.savez(path, **clean_data)


def load_npz(
    filepath: PathLike,
    keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    """
    Load variables from a NumPy .npz archive.
    Automatically unwraps 0-D scalar arrays back into native Python scalars.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"NPZ file not found: {path}")

    requested_keys = set(keys) if keys is not None else None
    data: dict[str, Any] = {}

    with np.load(path, allow_pickle=False) as archive:
        if requested_keys is not None:
            missing = requested_keys - set(archive.files)
            if missing:
                raise KeyError(
                    f"Keys {sorted(missing)} not found in '{path.name}'. Available: {sorted(archive.files)}"
                )

        for k in archive.files:
            if requested_keys is not None and k not in requested_keys:
                continue
            val = archive[k]
            # Unwrap 0D arrays (e.g., dt, f0, metadata json string) to Python scalars
            if val.ndim == 0:
                val = val.item()
            data[k] = val

    return data


# For reading data obtained using https://github.com/wiselabaep/gmmnlse-solver-final
# WiseLabAEP Fiber Loader (Raw Units)

def load_wiselab_fiber_raw(
    fiber_dir: PathLike,
    num_modes: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Load raw fiber arrays from a WiseLabAEP GMMNLSE-Solver fiber directory
    (e.g., 'betas.mat' and 'S_tensors_<N>modes.mat') without unit conversions.
    """
    directory = Path(fiber_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"Fiber directory not found: {directory}")

    result: dict[str, np.ndarray] = {}

    betas_file = directory / "betas.mat"
    if betas_file.exists():
        result.update(load_mat(betas_file, squeeze=False))

    if num_modes is not None:
        s_file = directory / f"S_tensors_{num_modes}modes.mat"
        if not s_file.exists():
            candidates = sorted(directory.glob("S_tensors_*.mat"))
            raise FileNotFoundError(
                f"Expected '{s_file.name}' not found. Available tensor files: {[c.name for c in candidates]}"
            )
    else:
        candidates = sorted(directory.glob("S_tensors_*.mat"))
        if not candidates:
            raise FileNotFoundError(f"No 'S_tensors_*.mat' file found in {directory}")
        s_file = candidates[0]

    result.update(load_mat(s_file, squeeze=False))
    return result


# Unified Simulation Output I/O (.npz and .mat)

def save_simulation(
    filepath: PathLike,
    prop_output: dict[str, Any],
    extra_data: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    compressed: bool = True,
) -> None:
    """
    Save MMGNLSE simulation output to either .npz or .mat based on file suffix.

    Parameters
    ----------
    filepath : str or Path
        Output file path ending in '.npz' or '.mat'.
    prop_output : dict
        Dictionary returned by `MMGNLSE(...).run()` (e.g., {'fields': ..., 'dt': ...}).
    extra_data : dict, optional
        Additional arrays to store alongside output (e.g., {'t': t, 'f': f, 'z': z}).
    metadata : dict, optional
        JSON-serializable dictionary of simulation config/notes (stored as '__metadata_json__').
    compressed : bool, default True
        Whether to compress the output archive.
    """
    path = Path(filepath)
    suffix = path.suffix.lower()

    payload: dict[str, Any] = dict(prop_output)
    if extra_data:
        payload.update(extra_data)
    if metadata is not None:
        payload["__metadata_json__"] = json.dumps(metadata, default=str)

    if suffix == ".npz":
        save_npz(path, payload, compressed=compressed)
    elif suffix == ".mat":
        save_mat(path, payload, do_compression=compressed)
    else:
        raise ValueError(f"Unsupported file extension '{suffix}'. Use '.npz' or '.mat'.")


def load_simulation(
    filepath: PathLike,
    keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    """
    Load MMGNLSE simulation output from either .npz or .mat based on file suffix.
    Automatically parses '__metadata_json__' back into a 'metadata' dictionary if present.
    """
    path = Path(filepath)
    suffix = path.suffix.lower()

    # If user requested specific keys, ensure metadata isn't missed if they asked for 'metadata'
    fetch_keys = None
    if keys is not None:
        fetch_keys = set(keys)
        if "metadata" in fetch_keys:
            fetch_keys.remove("metadata")
            fetch_keys.add("__metadata_json__")

    if suffix == ".npz":
        data = load_npz(path, keys=fetch_keys)
    elif suffix == ".mat":
        data = load_mat(path, keys=fetch_keys, squeeze=True)
    else:
        raise ValueError(f"Unsupported file extension '{suffix}'. Use '.npz' or '.mat'.")

    if "__metadata_json__" in data:
        raw_meta = data.pop("__metadata_json__")
        if isinstance(raw_meta, np.ndarray):
            raw_meta = raw_meta.item()
        data["metadata"] = json.loads(str(raw_meta))

    return data
