import os
from pathlib import Path
import re

# examples
# niwot_urquell_20260105_160000.dat
# niwot_urquell_20260105_160000.dat.bz2
# niwot_20260105_160000.dat.bz2
# niwot_20260105_160000.dat.bz2
RAW_FILENAME = re.compile(r"^niwot_(?P<urquell>urquell_)?(?P<date>\d{8})_(?P<time>\d{6})\.dat(?:\.bz2)?$")
PROJECT = os.environ["PROJECT"]
CONFIGS_XML = Path(os.environ["ISFF"]) / "projects" / PROJECT / "ISFF" / "config" / "configs.xml"
_DATAMNT = Path(os.environ["DATAMNT"])

# /data/projects/NIWOT/raw_data contains most recent .dat files
# /data/raw_data_%Y contains older .dat.bz2 files
RAW_DATA_DIRS = [_DATAMNT / "projects" / PROJECT / "raw_data", *sorted(_DATAMNT.glob("raw_data_[0-9][0-9][0-9][0-9]"))]
RATE_MAP_FILE = Path(__file__).parent / "nidas_config_rates.json"

UNKNOWN_RATE = "ukn"  # rate key for variables that returned too little data to measure a rate

class MissingVariableError(RuntimeError):
    """Raised when prep cannot find a variable in the XML config. The variable's name is in `variable`."""

    def __init__(self, variable: str):
        super().__init__(f"prep cannot find variable: {variable}")
        self.variable = variable

__all__ = ["RAW_FILENAME", "PROJECT", "CONFIGS_XML", "RAW_DATA_DIRS", "RATE_MAP_FILE", "UNKNOWN_RATE", "MissingVariableError"]