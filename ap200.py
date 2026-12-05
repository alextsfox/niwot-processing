# s_co2_ap200(r,:)=s_co2_ap200_uncorrected(r,:)-525;
# s_h2o_ap200(r,:)=s_h2o_ap200_uncorrected(r,:)./2;

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from os import cpu_count

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from pyprep import read_nidas_dat

def process_raw_ap200_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Process raw AP200 data by correcting errors/offsets, averaging measurements for each valve position, interpolating to a regular time grid, and extracting zero and span information.

    Parameters
    ----------
    df : pd.DataFrame
        Raw AP200 data output by ``read_nidas_dat``.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        Processed AP200 data with averaged measurements for each valve position and interpolated to a regular time grid, span data, and zero data.
    """
    df = df.copy()  # don't mutate the caller's frame (the offsets below would stack across repeated calls)
    # Apparently there's just a permanent offset in the raw CO2 and H2O measurements that we need to fix in post
    df["ap200.co2"] = df["ap200.co2"] - 525
    df["ap200.h2o"] = df["ap200.h2o"] / 2

    meas_hz = 2
    min_valve_s = 12
    span_valve = 10
    zero_valve = 9
    cycle_time_s = 120
    df, span, zero = _interpolate_to_regular_grid(
        df=df,
        meas_hz=meas_hz,
        min_valve_s=min_valve_s,
        span_valve=span_valve,
        zero_valve=zero_valve,
        cycle_time_s=cycle_time_s,
    )
    return df, span, zero



def _interpolate_to_regular_grid(
    df: pd.DataFrame,
    meas_hz: int,
    min_valve_s: float,
    span_valve: int,
    zero_valve: int,
    cycle_time_s: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Interpolate AP200 data to a regular time grid after averaging measurements for each valve position.
    """
    
    # AP200 operation and how to parse the data:
    # The AP200 cycles through different sampling heights using a valve.
    # Each sample chamber takes ~10 seconds to equilibrate, but measures for 15s at 2Hz.
    # We only want to keep the last 5 seconds of measurements for each valve position:
    # 1. Find the timepoints when a valve change occurs
    # 2. Average the last 5 seconds
    # 3. Combine the averaged measurements into a new dataframe
    # 4. Realign the timestamps: interp to nearest 15s using nn or linterp
    # rows with a missing valve are dropped up front so they can't split one valve opening into two groups
    df = df.dropna(subset=["ap200.valve"])
    df["ap200.valve"] = df["ap200.valve"].astype(int)
    vlv_change = df["ap200.valve"].ne(df["ap200.valve"].shift()).cumsum().to_numpy()
    tails = (
        df
        .reset_index()
        .groupby(vlv_change)
        .tail(5 * meas_hz)
    )
    # a valve opening cut short by the start/end of the record or a data gap never finished equilibrating, so its tail isn't a valid measurement
    opening_rows = np.bincount(vlv_change)[vlv_change]
    tails = tails[opening_rows[tails.index] >= min_valve_s * meas_hz]
    aggs = {col: "mean" for col in tails.columns}
    aggs["ap200.diag"] = "max"  # max diagnostic is better than mean for filtering
    df = (
        tails.groupby(vlv_change[tails.index], sort=True)
        .agg(aggs)
        .set_index("TIMESTAMP")
    )
    df = df.dropna(how="all")


    df["ap200.valve"] = df["ap200.valve"].astype(int)

    # extract span and zero measurements based on valve positions
    span = df.loc[df["ap200.valve"] == span_valve]
    zero = df.loc[df["ap200.valve"] == zero_valve]

    span.index = span.index.round(f"1s")
    zero.index = zero.index.round(f"1s")
    df = df.loc[~df["ap200.valve"].isin([span_valve, zero_valve])]

    # long -> wide format
    df = df.reset_index()  # index values are different by row. we will need to combine these into a single timestamp after pivoting.
    df["cycle"] = (df["ap200.valve"] == 1).cumsum()
    df = df.pivot(columns="ap200.valve", index="cycle")
    
    # Estimate each cycle's start from every valve present (valve k opens (k-1) slots after valve 1), so a cycle
    # missing some valves still gets the same stamp as a complete one and can't collide with its neighbor.
    # Then snap to the cycle grid and stamp the cycle centre.
    ts = df["TIMESTAMP"]
    slot = pd.Series(pd.to_timedelta((ts.columns - 1) * cycle_time_s / ts.columns.max(), unit="s"), index=ts.columns)
    cycle_start = ts.sub(slot, axis=1).mean(axis=1)
    df = df.set_index(cycle_start.dt.round(f"{cycle_time_s}s") + pd.Timedelta(f"{cycle_time_s//2}s"))
    df = df.drop(columns="TIMESTAMP")

    df.columns = df.columns.map("{0[0]}_{0[1]}".format)

    # linterp to even measurement times
    grid = pd.date_range(start=df.index.min().floor(f"{cycle_time_s}s"), end=df.index.max().ceil(f"{cycle_time_s}s"), freq=f"{cycle_time_s}s", name="TIMESTAMP")
    union_idx = df.index.union(grid).drop_duplicates()
    print(df.loc[df.index.duplicated(keep=False)])
    df = (
        df.reindex(union_idx)
        .sort_index()
        .interpolate("time")
        .loc[grid]
    )

    return df, span, zero

if __name__ == "__main__":
    test_file = Path("/tmp/ap200/ap200.parquet")
    if not test_file.exists():
        print("Generating test file...", end="")
        fns = sorted(Path("/data/projects/NIWOT/raw_data").glob("niwot_202606*.dat"))[:30]

        with ThreadPoolExecutor(max_workers=cpu_count() - 2) as executor:
            futures = {executor.submit(read_nidas_dat, fn, rates="2Hz"): fn for fn in fns}
            dfs = []    
            for i, fut in enumerate(as_completed(futures)):
                print(f"Processing file {i+1:03d}/{len(futures)}", end="\r")
                fn = futures[fut]
                try:
                    res = fut.result()
                    if res is not None:
                        dfs.append(res[0]["2Hz"])
                except Exception as e:
                    print(f"Error processing {fn}: {e}")
            df = pd.concat(dfs).sort_index()

        if not test_file.parent.exists():
            test_file.parent.mkdir(parents=True)
        df.to_parquet(test_file)

    df_raw = pd.read_parquet(test_file)

    # problem: valve 1 datapoint appears 2 minutes after the measurements were taken, too close to the next measurement set
    # problem: 
    df, span, zero = process_raw_ap200_data(df_raw)

    print(span)
    plt.savefig("/home/alfo1009/processing/ap200/ap200_plot.png")

    