"""Figure S2: Brazilian Connectivity Index by state, 2024 (state boundaries downloaded with geobr)."""
import sys
from pathlib import Path

import geobr
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import save_figure, DATA, FIG_SUPP

cmap = LinearSegmentedColormap.from_list("ibc", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
ibc = pd.read_csv(DATA / "ibc_state_2024.csv")
gdf = geobr.read_state(year=2020).merge(ibc, left_on="abbrev_state", right_on="state", how="left")

fig, ax = plt.subplots(figsize=(16, 16), dpi=300)
gdf.plot(column="ibc", cmap=cmap, linewidth=1, ax=ax, edgecolor="#333333", legend=True,
         legend_kwds={"shrink": 0.5, "label": "Brazilian Connectivity Index (IBC, 0–100)"})
ax.axis("off")
save_figure(plt.gcf(), FIG_SUPP / "figS2_ibc_map.png", dpi=None)
