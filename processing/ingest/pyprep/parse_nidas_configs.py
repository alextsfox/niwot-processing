"""
Usage
-----
    python -m pyprep.parse_nidas_configs                      # writes nidas_config_rates.json in the package
    python -m pyprep.parse_nidas_configs --configs ops121 niwot --workers 12
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ..nidas.constants import *
from .pyprep import _filename_start, prep

DEVICENAME_MAP = {
    # System / Diagnostic sensors
    "/var/log/chrony/tracking.log": "CHRONY",
    "/dev/gps_pty0": "GPS",
    "/tmp/cpu_temp.txt": "CPU_TEMP",
    # DSM 1 (niwot tower) serial loggers & instruments
    "/dev/ttyS1": "FAST",  # Fast EC logger (24m/EOL sonics, krypton, LI-7500A/7200)
    "/dev/ttyS5": "UCB",  # UCB soil sensors & in-canopy radiation (CR23X / chan 202)
    "/dev/ttyS6": "PROF",  # Profile met & leaf wetness logger (CR23X / chan 203)
    "/dev/ttyS7": "MET",  # Tower meteorology & wind logger (CR23X / chan 204)
    "/dev/ttyS8": "UC",  # Under-canopy turbulence & LI-7500A (5.7m & 2.5m / chan 200)
    "/dev/ttyS9": "CNR",  # Radiation balance & 4-component CNR4 (CR23X / chan 205)
    "/dev/ttyS10": "NCTC",  # NCAR thermocouple profile array (CR23X / chan 207)
    "/dev/ttyS11": "KZ",  # KZ radiation & CSAT thermocouple logger
    "/dev/ttyS12": "AP200",  # AP200 CO2/H2O gas analyzer test logger
    # DSM 2 (niwot_dreamplug / lab DSM)
    # Note: On DSM 2, /dev/ttyS1 is the lab CR23X test bench
    "/dev/ttyS1_lab": "LAB_TEST",
}

def _file_length(root: ElementTree.Element) -> int | None:
    """
    Get the length in seconds of the raw files that a config writes, from the `length` attribute of its raw file <fileset>.

    Only filesets whose file name (with ${DSM} filled in) matches the niwot raw file pattern are considered, which skips
    other DSMs, compressed copies and netcdf outputs. Regular files are preferred over urquell files.
    """
    lengths: dict[bool, list[int]] = {False: [], True: []}  # urquell -> lengths found

    def walk(element: ElementTree.Element, dsm_name: str) -> None:
        tag = element.tag.split("}")[-1]
        if tag == "dsm":
            dsm_name = element.get("name", "")
        if tag == "fileset" and element.get("length"):
            file_name = re.sub(
                r"%Y",
                "0000",
                re.sub(
                    r"%[mdHMS]",
                    "00",
                    re.sub(r"\$\{?DSM\}?", dsm_name, element.get("file", "")),
                ),
            )
            match = RAW_FILENAME.match(file_name)
            if match and not file_name.endswith(".bz2"):
                lengths[match["urquell"] is not None].append(
                    int(element.get("length"))
                )
        for child in element:
            walk(child, dsm_name)

    walk(root, "")
    found = lengths[False] or lengths[True]
    if len(set(found)) > 1:
        print(
            f"WARNING: raw file filesets have different lengths {sorted(set(found))}. Using {found[0]}.",
            file=sys.stderr,
        )
    return found[0] if found else None


def _extract_sensor_variables_and_devices(
    root: ElementTree.Element,
) -> tuple[list[str], dict[str, list[str]]]:
    """
    Extract all variable names and build a mapping of devicename -> [variable_names].
    """
    ns = "{*}"  # wildcard to match any XML namespace
    catalog = {
        s.get("ID"): s
        for s in root.findall(f".//{ns}sensorcatalog/*")
        if s.get("ID")
    }

    variable_names: list[str] = []
    device_map: dict[str, list[str]] = {}

    for dsm in root.findall(f".//{ns}dsm"):
        dsm_name = dsm.get("name", "")
        for sensor in dsm:
            if not sensor.tag.lower().endswith("sensor"):
                continue

            # Resolve template if IDREF is used
            idref = sensor.get("IDREF")
            template = catalog.get(idref, sensor) if idref else sensor

            # Determine devicename (sensor instance overrides template)
            devicename = (
                sensor.get("devicename")
                or template.get("devicename")
                or sensor.get("ID")
                or idref
                or sensor.get("class")
                or "unknown"
            )

            # Substitute $DSM in devicename or suffix
            devicename = devicename.replace("$DSM", dsm_name).replace(
                "${DSM}", dsm_name
            )
            suffix = (sensor.get("suffix") or "").replace("$DSM", dsm_name).replace(
                "${DSM}", dsm_name
            )

            sensor_vars: list[str] = []
            for variable in template.findall(f".//{ns}variable"):
                v_name = variable.get("name")
                if v_name:
                    full_name = v_name + suffix
                    sensor_vars.append(full_name)
                    variable_names.append(full_name)

            if sensor_vars:
                # Deduplicate preserving order
                unique_sensor_vars = list(dict.fromkeys(sensor_vars))
                device_map.setdefault(devicename, []).extend(unique_sensor_vars)

    # Clean up and deduplicate entries per device
    for dev in device_map:
        device_map[dev] = list(dict.fromkeys(device_map[dev]))

    unique_variables = list(dict.fromkeys(variable_names))
    return unique_variables, device_map


def main() -> None:
    """Build the rate and device map for all configs and write it to a JSON file."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=Path, default=RATE_MAP_FILE)
    parser.add_argument(
        "--window-minutes",
        type=float,
        default=30,
        help="minutes of data used to measure each rate",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="number of prep processes to run in parallel",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        help="only process these config names (e.g. ops121 niwot)",
    )
    args = parser.parse_args()
    window = timedelta(minutes=args.window_minutes)

    # Read every config's name, xml file and date range from configs.xml
    configs = []
    for config_element in ElementTree.parse(CONFIGS_XML).getroot().iter("config"):
        configs.append(
            {
                "name": config_element.get("name"),
                "xml": Path(os.path.expandvars(config_element.get("xml"))),
                "begin": datetime.strptime(
                    " ".join(config_element.get("begin").split()), "%Y %b %d %H:%M"
                ),
                "end": datetime.strptime(
                    " ".join(config_element.get("end").split()), "%Y %b %d %H:%M"
                ),
            }
        )
    configs.sort(key=lambda config: config["begin"])
    if args.configs:
        configs = [config for config in configs if config["name"] in args.configs]

    # List all raw files with the start time from their name, oldest first
    found: dict[tuple[bool, datetime], dict] = {}
    for raw_dir in RAW_DATA_DIRS:
        if not raw_dir.is_dir():
            continue
        for path in raw_dir.iterdir():
            match = RAW_FILENAME.match(path.name)
            if match:
                urquell = match["urquell"] is not None
                start = _filename_start(path)
                if (urquell, start) not in found or (
                    path.suffix == ".dat"
                    and found[(urquell, start)]["path"].suffix != ".dat"
                ):
                    found[(urquell, start)] = {
                        "path": path,
                        "start": start,
                        "urquell": urquell,
                    }
    raw_files = list(found.values())
    raw_files.sort(key=lambda raw_file: raw_file["start"])

    entries = []
    for config in configs:
        entry = {
            "name": config["name"],
            "begin": config["begin"].isoformat(),
            "end": config["end"].isoformat(),
            "xml": str(config["xml"]),
            "file_length": None,
            "reference_file": None,
            "device": None,
            "rates": None,
            "missing": None,
        }
        entries.append(entry)

        if not config["xml"].exists():
            print(
                f"WARNING: {config['name']}: {config['xml']} does not exist. Rates and devices left as null.",
                file=sys.stderr,
            )
            continue

        root = ElementTree.parse(config["xml"]).getroot()
        entry["file_length"] = _file_length(root)

        # Collect variable names and map them to their devicename
        variable_names, device_map = _extract_sensor_variables_and_devices(root)
        entry["device"] = device_map

        # Find raw files inside this config's date range
        candidates = [
            f for f in raw_files if config["begin"] < f["start"] < config["end"]
        ]
        if not candidates:
            print(
                f"WARNING: {config['name']}: no raw file in {config['begin']} to {config['end']}. Rates left as null.",
                file=sys.stderr,
            )
            continue

        preferred = [f for f in candidates if not f["urquell"]]
        if preferred:
            candidates = preferred

        preferred = [
            f for f in candidates if f["start"] + window <= config["end"]
        ]
        if preferred:
            candidates = preferred

        raw_file = candidates[len(candidates) // 2]
        entry["reference_file"] = str(raw_file["path"])
        print(
            f"{config['name']}: measuring rates with {raw_file['path'].name} ...",
            flush=True,
        )

        # Run prep for each variable concurrently to measure sample rates
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                variable: pool.submit(
                    prep,
                    data_files=raw_file["path"],
                    variables=variable,
                    begin=raw_file["start"],
                    end=raw_file["start"] + window,
                    filter=False,
                )
                for variable in variable_names
            }

        rates: dict[str, list[str]] = {}
        nominal_periods: dict[str, float] = {}
        missing: list[str] = []

        for variable, future in futures.items():
            try:
                df = future.result()
            except MissingVariableError:
                missing.append(variable)
                continue

            time_steps = np.diff(df.index.to_numpy()) / np.timedelta64(1, "s")
            time_steps = time_steps[time_steps > 0]

            if time_steps.size == 0:
                rate_key = UNKNOWN_RATE
            else:
                period = float(np.median(time_steps))
                if round(period) > 1:
                    rate_key = f"{round(period)}s"
                    nominal_periods[rate_key] = round(period)
                else:
                    rate_key = f"{round(1 / period)}Hz"
                    nominal_periods[rate_key] = 1 / round(1 / period)
            rates.setdefault(rate_key, []).append(variable)

        known_keys = sorted(
            (key for key in rates if key != UNKNOWN_RATE),
            key=lambda key: nominal_periods[key],
        )
        ordered_keys = known_keys + (
            [UNKNOWN_RATE] if UNKNOWN_RATE in rates else []
        )
        entry["rates"] = {key: rates[key] for key in ordered_keys}
        entry["missing"] = missing

        if UNKNOWN_RATE in rates:
            print(f"WARNING: Unknown rate for variables: {rates[UNKNOWN_RATE]}")

    # Write output JSON
    rate_map = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "window_minutes": args.window_minutes,
        "configs": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rate_map, indent=2) + "\n")
    print(
        f"Wrote {args.output} ({sum(e['rates'] is not None for e in entries)}/{len(entries)} configs measured)"
    )


if __name__ == "__main__":
    main()