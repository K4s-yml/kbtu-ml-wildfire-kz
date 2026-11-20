"""Shared helpers. The cell grid is aligned to multiples of STEP degrees, so a
cell_id can be computed from any coordinate in the same way in every script."""
import numpy as np

STEP = 0.5  # degrees; ~55 km N-S, ~35-40 km E-W at Kazakhstan's latitudes


def cell_id(lat, lon, step=STEP):
    i = np.floor(np.atleast_1d(lat) / step).astype(int)
    j = np.floor(np.atleast_1d(lon) / step).astype(int)
    return np.char.add(np.char.add(i.astype(str), "_"), j.astype(str))
