"""
Parse a raw NIDAS file (niwot_%Y%m%d_%H%M%S.dat) into pandas DataFrames

Library
-------
    from pyprep import prep
    dfs, units = prep(Path("/data/projects/NIWOT/raw_data/niwot_20261119_200000.dat"))
    dfs["10Hz"]      # DataFrame of all 10 Hz variables, indexed by TIMESTAMP
    units["10Hz"]    # {column: unit}

CLI
---
    pyprep FILE [FILE ...] --outdir /tmp/out    # writes {start}_{rate}.parquet
"""

import argparse
import io
import json
import os
import re
import shlex
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

try:
    from ..nidas.constants import *
except ImportError:
    from processing.ingest.nidas.constants import *


def _filename_start(filename: Path | str) -> datetime:
    """
    Get the start time encoded in a raw file name.

    Parameters
    ----------
    filename : Path | str
        Raw file named niwot_%Y%m%d_%H%M%S.dat or niwot_urquell_%Y%m%d_%H%M%S.dat.

    Returns
    -------
    datetime
        Start time of the file.
    """
    match = RAW_FILENAME.match(Path(filename).name)
    if match is None:
        raise ValueError(f"Not a raw NIDAS file name: {filename}")
    return datetime.strptime(match["date"] + match["time"], r"%Y%m%d%H%M%S")

def prep(
    data_files: Path | list[Path],
    variables: str | list[str],
    rate: str | None = None,
    rate_alignment: Literal["integer", "middle"] = "integer",
    begin: datetime | None = None,
    end: datetime | None = None,
    filter: bool | dict[str, str] = False,
) -> pd.DataFrame:
    """
    Run the NIDAS `prep` tool with the given parameters and return its binary output.

    Parameters
    ----------
    data_files : Path | list[Path]
        One or more raw NIDAS data files to process
    variables : str | list[str]
        One or more variable names to output at the current rate
    rate : str | None, optional
        Set the resample rate, in Hz or s for all variables specified. Input as a string, specifying Hz or s: e.g. "10Hz" or "1s".
        If None (default), the rate will be determined automatically based on the timestamps of the first input variable.
    rate_alignment : Literal["integer", "middle"], optional
        How to align the rate. 
        Select "integer" (default) to align timestamps to integer Δt boundaries.
        Select "middle" to align timestamps to the middle of the Δt interval.
    begin : datetime | None, optional
        Start reading data at this time. If None, read from the beginning of the file.
    end : datetime | None, optional
        Stop reading data at this time. If None, read to the end of the file.
    filter : dict[str, str] | None, optional
        Whether to apply filtering. Defaults to False.
        If a bool and False, filtering is disabled.
        If a bool and True, filtering is enabled using default range filters: 
        - sample type must be valid
        - sample length must be greater than 0
        - 0 < dsmid <= 1024
        - timetag must be within the last 20 years of tomorrow

        If a dict, specify key-value pairs for custom filter parameters:

        - skipnidasheader: bool, whether to skip the NIDAS header
        - raw: bool, whether to accept only char sample types. Samples will always be rejected if the length is not a multiple of the size of the sample type.
        - maxdsm: any integer between 1 and 1024
        - mindsm: any integer between 1 and 1024
        - maxtime: any integer representing the maximum allowed timestamp. Can be an ISO time like 2026-11-24T04:00:00.5 or epoch seconds.
        - mintime: any integer representing the minimum allowed timestamp. Can be an ISO time like 2026-11-24T04:00:00.5 or epoch seconds.
        - maxlen: any integer between 1 and 2**15
        - minlen: any integer between 1 and 2**15
    
    Returns
    -------
    pd.DataFrame
        The output of the `prep` tool as a pandas DataFrame, with timestamps as the index and variables as columns.
    """

    #### parse command line arguments ####
    args: list[str] = [
        "prep",
        "-C",  # binary output unless ASCII is requested
        "-H",  # Suppress the 2-line ASCII header
    ]

    if isinstance(variables, str):
        variables = [variables]
    args += ["-D", ",".join(variables)]

    if rate is None or rate == UNKNOWN_RATE:
        rate_hz = None
    elif rate.endswith("Hz"):
        rate_hz = f"{float(rate[:-2]):.7g}"
    elif rate.endswith("s"):
        rate_hz = f"{1 / float(rate[:-1]):.7g}"
    else:
        raise ValueError(f"Unknown rate format: {rate}")
    if rate_hz is not None:
        args += ["-R" if rate_alignment == "integer" else "-r", rate_hz]

    if begin is not None:
        args += ["-B", begin.strftime(r"%Y %m %d %H:%M:%S")]

    if end is not None:
        args += ["-E", end.strftime(r"%Y %m %d %H:%M:%S")]

    if isinstance(filter, dict):
        filter_args = []
        for key, value in filter.items():
            match key:
                case "skipnidasheader":
                    if not isinstance(value, bool): raise TypeError("skipnidasheader must be a boolean")
                    filter_args += [f"{key}={['off', 'on'][value]}"]
                case "raw":
                    if not isinstance(value, bool): raise TypeError("raw must be a boolean")
                    if value:
                        filter_args += [f"{key}"]
                case "maxdsm":
                    if not isinstance(value, int) or not (1 <= value <= 1024):
                        raise ValueError("maxdsm must be an integer between 1 and 1024")
                    filter_args += [f"{key}={value}"]
                case "mindsm":
                    if not isinstance(value, int) or not (1 <= value <= 1024):
                        raise ValueError("mindsm must be an integer between 1 and 1024")
                    filter_args += [f"{key}={value}"]
                case "maxlen":
                    if not isinstance(value, int) or not (1 <= value <= 2**15):
                        raise ValueError("maxlen must be an integer between 1 and 2**15")
                    filter_args += [f"{key}={value}"]
                case "minlen":
                    if not isinstance(value, int) or not (1 <= value <= 2**15):
                        raise ValueError("minlen must be an integer between 1 and 2**15")
                    filter_args += [f"{key}={value}"]
                case "maxtime":
                    filter_args += [f"{key}={value}"]
                case "mintime":
                    filter_args += [f"{key}={value}"]
                case _:
                    raise ValueError(f"Unknown filter key: {key}")
        args += ["--filter", ",".join(filter_args)]

    elif isinstance(filter, bool) and filter == True:
        args += ["-f"]

    if isinstance(data_files, (Path, str)):
        data_files = [str(data_files)]
    elif isinstance(data_files, list):
        if not all(isinstance(f, (Path, str)) for f in data_files):
            raise TypeError("All elements of data_files must be Path objects")
        data_files = [str(f) for f in data_files]
    args += data_files

    #### run prep and capture output ####
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        err_msg: str = result.stderr.decode("utf-8", errors="replace")
        missing = re.search(r"cannot find variable: (\S+)", err_msg)
        if missing is not None:
            raise MissingVariableError(missing.group(1))
        raise RuntimeError(f"prep failed with error: {err_msg}")

    #### parse into pandas dataframe ####
    # LE 8 byte timestamp + 4 byte float values array
    record_dtype = np.dtype([("epoch_sec", "<f8"), ("values", "<f4", (len(variables),),)])
    records = np.frombuffer(result.stdout, dtype=record_dtype)
    timestamps = pd.to_datetime((records["epoch_sec"] * 1e9).astype("int64"), unit="ns")
    values = records["values"].copy()
    # Mask NIDAS float fill value (1.0e37) with NaN
    values[values > 1e36] = np.nan
    df = pd.DataFrame(
        values,
        index=pd.DatetimeIndex(timestamps, name="TIMESTAMP"),
        columns=variables,
    )

    return df

def _process_rate(
    rate: str,
    variables: list[str],
    filename: Path,
    part_start: datetime,
    part_end: datetime,
    has_multiple_configs: bool,
) -> tuple[str, pd.DataFrame, dict[str, str]] | None:
    df = prep(
        filename,
        variables=variables,
        rate=rate,
        rate_alignment="integer",
        begin=part_start,
        end=part_end if has_multiple_configs else None,
        filter={"mintime": "0", "maxtime": "4294967295"},
    )

    # 6. Clip boundary for split configs
    if has_multiple_configs:
        df = df[df.index < part_end]

    # Optional: Units dictionary placeholder (or from config metadata)
    units: dict[str, str] = {var: "" for var in variables}

    return rate or UNKNOWN_RATE, df, units

def read_nidas_dat(
    filename: Path,
    rate_map_file: Path = RATE_MAP_FILE,
    variable_names: list[str] | None = None,
    rates: str | list[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, str]]]:
    """
    Read a raw NIDAS .dat file with the prep tool.

    Parameters
    ----------
    filename : Path
        Raw file named niwot_%Y%m%d_%H%M%S.dat (or niwot_urquell_%Y%m%d_%H%M%S.dat).
    rate_map_file : Path, optional
        JSON file written by parse_nidas_configs.py.
    variable_names : list[str] | None, optional
        Only read these variables. If None, read every variable listed in the rate map for the file's config.
    rates : str | None, optional
        Only read these rates. If None, read every rate listed in the rate map for the file's config.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary of dataframes (mapping sample rate, such as "10Hz" or "5s", -> pd.DataFrame), each holding the variables with that
        sampling rate, indexed by time. Variables whose rate could not be measured are grouped under "ukn".
        If the file spans a config change, variables that only exist in one of the configs are NaN in the other part.
    dict[str, dict[str, str]]
        Dictionary mapping each sample rate to a dictionary of column name -> unit.
    """
    filename = Path(filename)
    start = _filename_start(filename)

    # the config in effect at the start of the file gives the length of the file
    configs = sorted(json.loads(Path(rate_map_file).read_text())["configs"], key=lambda c: c["begin"])
    start_config = next(
        (c for c in configs if datetime.fromisoformat(c["begin"]) <= start < datetime.fromisoformat(c["end"])), None
    )
    if start_config is None:
        raise ValueError(f"No config in the rate map covers {start}.")

    # the configs that cover any part of the file, oldest first
    file_length = start_config.get("file_length")
    if file_length is None:
        warnings.warn(f"Config {start_config['name']} has no file length, so only that config is used for {filename.name}.")
        file_end = None
        file_configs = [start_config]
    else:
        file_end = start + timedelta(seconds=file_length)
        file_configs = [
            c
            for c in configs
            if datetime.fromisoformat(c["begin"]) < file_end and datetime.fromisoformat(c["end"]) > start
        ]
    if len(file_configs) > 1:
        warnings.warn(
            f"{filename.name} spans a config change, so it is read in {len(file_configs)} parts, one per config "
            f"({', '.join(c['name'] for c in file_configs)}), and concatenated."
        )

    # each .dat file can contain variables sampled at multiple rates. Group into dataframes by rate.
    part_dfs: dict[str, list[pd.DataFrame]] = {}
    part_units: dict[str, list[dict[str, str]]] = {}

    # identify which variables belong to which sample rate for each config iteration
    for config in file_configs:
        if config["rates"] is None:
            raise ValueError(
                f"Config {config['name']} has no sampling rates: there was no raw file to measure them with."
            )
        # the part of the file that this config applies to
        part_start = max(start, datetime.fromisoformat(config["begin"]))
        part_end = min(file_end, datetime.fromisoformat(config["end"])) if file_end is not None else None
        # group the variables by sampling rate, keeping only the requested ones
        sample_rate_map = {}

        if rates is not None:
            if isinstance(rates, str):
                rates = [rates]
            for r in rates:
                if r not in config["rates"]:
                    warnings.warn(f"Requested rate {r} not found in config {config['name']}.")
                    continue
                config["rates"] = {r: config["rates"][r]}
        for rate, rate_variables in config["rates"].items():
            sample_rate_map[rate] = [v for v in rate_variables if variable_names is None or v in variable_names]
        # variables that are not in the rate map are read together, with an unknown rate
        if variable_names is not None:
            all_known = [v for rate_variables in config["rates"].values() for v in rate_variables]
            not_in_map = [v for v in variable_names if v not in all_known]
            if not_in_map:
                warnings.warn(f"Not in the {config['name']} rate map, read with unknown rate: {not_in_map}")
                sample_rate_map.setdefault(UNKNOWN_RATE, []).extend(not_in_map)

        # Cap workers at 5 because we don't expect more rates than that
        # at most, we'd have something like 60, 20, 10, 2, 1Hz, then maybe 5s, 8s, 10s, which are much faster to parse.
        
        with ThreadPoolExecutor(max_workers=max(1, min(os.cpu_count() - 2, len(sample_rate_map)))) as executor:
            futures = [
                executor.submit(
                    _process_rate,
                    rate if rate != UNKNOWN_RATE else None,
                    vars_,
                    filename,
                    part_start,
                    part_end,
                    len(file_configs) > 1,
                )
                for rate, vars_ in sample_rate_map.items()
                if vars_
            ]
            for fut in futures:
                res = fut.result()
                if res is not None:
                    rate, df, units_dict = res
                    part_dfs.setdefault(rate, []).append(df)
                    part_units.setdefault(rate, []).append(units_dict)

    # join the parts of the file together for each rate
    dfs: dict[str, pd.DataFrame] = {}
    units: dict[str, dict[str, str]] = {}
    for rate, rate_dfs in part_dfs.items():
        dfs[rate] = pd.concat(rate_dfs)
        units[rate] = {}
        for rate_units in part_units[rate]:
            units[rate].update(rate_units)

    return dfs, units

def main() -> None:
    """Convert raw NIDAS files to one parquet file per sampling rate."""
    parser = argparse.ArgumentParser(description="Convert raw NIDAS files to one parquet file per sampling rate.")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--rate-map", type=Path, default=RATE_MAP_FILE)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    for file in args.files:
        dfs, _ = read_nidas_dat(file, args.rate_map)

        # keep urquell and regular files with the same start time apart
        tag = "_urquell" if "urquell" in file.name else ""
        for rate, df in dfs.items():
            out = args.outdir / f"{_filename_start(file):%Y%m%d-%H%M}{tag}_{rate}.parquet"
            df.to_parquet(out)
            print(out, f"({len(df)} rows, {df.shape[1]} columns)", file=sys.stderr)


if __name__ == "__main__":
    # main()

    fn = '/data/data_alex/20261119_20000000/niwot_20261119_200000.dat'
    # df, _ = read_nidas_dat(fn)
    print(prep(fn, ["u.csi.5.7m", "h2o.li7200"], rate="10Hz", filter=False))




__all__ = ["read_nidas_dat", "main", "prep"]
