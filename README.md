## Niwot Pirocessing

Scripts and modules for processing Niwot Ridge flux data

### figs
place to stash figures. Figures not tracked by git.

### pyprep

Wrapper around the NIDAS `prep` utility to convert NIDAS .dat files into .parquet or pandas dataframes. Handles both `.dat` and `.dat.bz2` files.

* CLI usage: `pyprep FILE [FILE ...] --outdir OUTDIR` will write `<start>_<rate>.parquet` files
* Library usage: `from pyprep import read_nidas_dat` 

Also contains functions to parse NIDAS config files to auto-detect variables.

### ghg.py

Functions to parse LI-COR .ghg files

Usage: `from ghg import read_licor_ghg`

### ap200.py

Functions for processing raw data from the AP200 profiler. 

Handles raw data cleaning, calibration/offsets, and resampling data to a regular grid.

Usage

```
from pyprep import read_nidas_das
df, _ = read_nidas_dat(fn, rates="2Hz")
ap200, span, zero = process_raw_ap200_data(df)
```

### storage\_profiles.py

Functions for computing storage profiles
