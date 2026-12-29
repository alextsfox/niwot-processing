Wrapper around the NIDAS `prep` utility to convert NIDAS .dat files into .parquet or pandas dataframes.

* CLI usage: `pyprep FILE [FILE ...] --outdir OUTDIR` will write `<start>_<rate>.parquet` files
* Library usage: `from pyprep import read_nidas_dat` 
