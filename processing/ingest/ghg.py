"""Parse LI-COR .ghg files"""

import configparser
from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import zipfile

import pandas as pd

_COL_KEY: re.Pattern[str] = re.compile(r"^col_(\d+)_(.+)$")


@dataclass
class GHGMetadata:
    """Dataclass holding unpacked .data header variables and .metadata INI config.
    
    Attributes:
        model: Instrument model.
        sn: Serial number.
        instrument: Instrument type.
        file_type: Type of the .data file.
        software_version: Software version used to generate the file.
        timestamp: Timestamp of the measurement.
        timezone: Timezone of the measurement.
        config_metadata: Full .metadata config sections.
        columns: Grouped column metadata.    
    """

    # Unloaded .data header fields
    model: Optional[str] = None
    sn: Optional[str] = None
    instrument: Optional[str] = None
    file_type: Optional[str] = None
    software_version: Optional[str] = None
    timestamp: Optional[str] = None
    timezone: Optional[str] = None

    # Full .metadata config sections
    config_metadata: dict[str, dict[str, str]] = field(default_factory=dict)
    columns: dict[str, list[str | None]] = field(default_factory=dict)

    @classmethod
    def from_raw(
        cls,
        header_dict: Dict[str, str],
        config_dict: Dict[str, Dict[str, str]],
    ) -> "GHGMetadata":
        """Normalize keys and map extracted header dict to dataclass attributes."""
        # Normalize keys (lowercase, strip colons, replace spaces with underscores)
        norm_map = {
            k.strip().rstrip(":").lower().replace(" ", "_"): v
            for k, v in header_dict.items()
        }

        return cls(
            model=norm_map.get("model"),
            sn=norm_map.get("sn"),
            instrument=norm_map.get("instrument"),
            file_type=norm_map.get("file_type"),
            software_version=norm_map.get("software_version"),
            timestamp=norm_map.get("timestamp"),
            timezone=norm_map.get("timezone"),
            config_metadata=config_dict,
            columns=group_column_metadata(config_dict),
        )

def parse_data_header(header_lines: List[str]) -> Dict[str, str]:
    """Parse the first 7 key-value rows of the .data file."""
    metadata: Dict[str, str] = {}
    for line in header_lines:
        line_str = line.strip()
        if not line_str:
            continue
        parts = line_str.split("\t", maxsplit=1)
        if len(parts) == 2:
            key, val = parts[0].rstrip(":"), parts[1].strip()
            metadata[key] = val
        elif len(parts) == 1 and ":" in parts[0]:
            key, val = parts[0].split(":", maxsplit=1)
            metadata[key.strip()] = val.strip()
    return metadata

def group_column_metadata(
    config_dict: dict[str, dict[str, str]],
) -> dict[str, list[str | None]]:
    """Group col_<N>_<descr> entries into {descr: [values ordered by N]}.

    List position i corresponds to col_(i + 1). Any gaps in the column
    numbering are filled with None so every list has the same length.
    """
    by_col: dict[int, dict[str, str]] = defaultdict(dict)

    for section in config_dict.values():
        for key, value in section.items():
            value = value.strip()
            try: 
                value = float(value)
            except ValueError:
                pass
            m: re.Match[str] | None = _COL_KEY.match(key)
            if m is not None:
                by_col[int(m.group(1))][m.group(2)] = value

    if not by_col:
        return {}

    n_cols: int = max(by_col)
    descrs: list[str] = sorted({d for fields in by_col.values() for d in fields})

    return {
        descr: [by_col.get(n, {}).get(descr) for n in range(1, n_cols + 1)]
        for descr in descrs
    }


def read_licor_ghg(ghg_path: str | Path) -> Tuple[pd.DataFrame, GHGMetadata]:
    """
    Parse a LI-COR .ghg zip archive in memory.

    Returns:
        Tuple of (pd.DataFrame, GHGMetadata).
    """
    ghg_path = Path(ghg_path)

    with zipfile.ZipFile(ghg_path, mode="r") as zf:
        namelist = zf.namelist()

        # Locate target files within zip
        data_filename = next(
            (name for name in namelist if name.endswith((".data", ".dat"))),
            None,
        )
        metadata_filename = next(
            (name for name in namelist if name.endswith(".metadata")),
            None,
        )

        if not data_filename:
            raise FileNotFoundError(f"No .data/.dat file found in {ghg_path.name}")

        # parse metadata and data from .data file into dataframe and header information
        with zf.open(data_filename) as raw:
            f = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            header_lines: list[str] = [f.readline() for _ in range(7)]
            header_dict: dict[str, str] = parse_data_header(header_lines)
            df = pd.read_csv(f, sep="\t", na_values=["-9999", "-9999.0", "-999", "-999.0", "NAN", "NaN"])
        df["TIMESTAMP_UTC"] = pd.to_datetime(
            df["Date"] + " " + df["Time"],
            format=r"%Y-%m-%d %H:%M:%S:%f",
        )
        df["TIMESTAMP"] = df["TIMESTAMP_UTC"] - pd.Timedelta(hours=7)
        df = df.set_index("TIMESTAMP")
        float_cols = df.select_dtypes("float").columns
        df[float_cols] = df[float_cols].astype("float32")

        # read .metadata file
        config_dict: Dict[str, Dict[str, str]] = {}
        if metadata_filename:
            with zf.open(metadata_filename) as f:
                meta_content = f.read().decode("utf-8", errors="replace")
                meta_lines = [
                    line
                    for line in meta_content.splitlines()
                    if not line.strip().startswith(";")
                ]
                clean_meta_content = "\n".join(meta_lines)

                parser = configparser.ConfigParser(allow_no_value=True)
                parser.read_string(clean_meta_content)
                config_dict = {
                    section: dict(parser.items(section))
                    for section in parser.sections()
                }

        # compile metadata
        metadata_obj = GHGMetadata.from_raw(
            header_dict=header_dict,
            config_dict=config_dict,
        )

        return df, metadata_obj

__all__ = ["read_licor_ghg"]

if __name__ == "__main__":
    from tqdm import tqdm
    files = list(Path("/data/data_li7200").glob("2026-12-01*.ghg"))

    dfs: list[pd.DataFrame] = []
    for file in tqdm(files):
        df, meta = read_licor_ghg(file)
        df = df.iloc[::10]
        df.index = df.index - pd.Timedelta(hours=7)
        dfs.append(df)
        df["fname"] = file
    df = pd.concat(dfs)
    df = df.sort_index()

    import matplotlib.pyplot as plt
    ax = df["Temperature Out (C)"].plot(label="MST")
    df.plot(x="TIMESTAMP_UTC", y="Temperature Out (C)", label="UTC", ax=ax)
    # plt.ylim()
    plt.legend()
    plt.show()