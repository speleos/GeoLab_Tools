"""Event location map drawn with cartopy (replaces the ``plot_GMTmap.sh`` GMT script).

The map shows the bathymetry/topography from a grid file (GEBCO or a GMT ``.grd``,
optional), the coastline, the DAS cable, stations and the epicentre labelled with
magnitude and depth. cartopy is an optional dependency (``pip install
"das-processor[maps]"``) and is imported only when a map is drawn.
"""
from __future__ import annotations

# --- Standard library --------------------------------------------------------
import logging
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# --- Third party -------------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

logger = logging.getLogger(__name__)

# Variable names tried, in order, when reading a grid
ELEVATION_NAMES = ("elevation", "z", "topo", "Band1")
LAT_NAMES = ("lat", "latitude", "y")
LON_NAMES = ("lon", "longitude", "x")

# Colour range of the elevation (m), as in the GMT script's colour table
ELEVATION_RANGE = (-5000.0, 2200.0)


def map_extent(
    lons: Iterable[float], lats: Iterable[float], margin: float = 0.25, min_span: float = 1.0,
    aspect: float = 1.25,
) -> list[float]:
    """[lon_min, lon_max, lat_min, lat_max] around the points.

    ``margin`` (fraction of the span) is added on every side and each side is at least
    ``min_span`` degrees of latitude long. The narrower side is then widened so the map
    is ``aspect`` times wider than tall, measured in km, which keeps a map of a
    north-south cable from turning into a thin strip.
    """
    lons, lats = np.asarray(list(lons), float), np.asarray(list(lats), float)
    if lons.size == 0:
        raise ValueError("map_extent needs at least one point")
    lon_mid = (lons.min() + lons.max()) / 2
    lat_mid = (lats.min() + lats.max()) / 2
    km_per_lon = max(math.cos(math.radians(lat_mid)), 0.05)      # km per degree, relative to latitude
    width = (lons.max() - lons.min()) * km_per_lon * (1 + 2 * margin)
    height = (lats.max() - lats.min()) * (1 + 2 * margin)
    height = max(height, min_span, width / aspect)
    width = max(width, height * aspect)
    half_lon, half_lat = width / km_per_lon / 2, height / 2
    return [float(lon_mid - half_lon), float(lon_mid + half_lon),
            float(max(lat_mid - half_lat, -85.0)), float(min(lat_mid + half_lat, 85.0))]  # Mercator limits


def _open_grid(path: str):
    """The grid's variables as a dict of array-likes (sliceable without reading it all)
    and a close function. netCDF4/HDF5 grids (GEBCO, recent GMT) are read with h5py,
    classic netCDF-3 grids with scipy; the file's signature decides which."""
    with open(path, "rb") as f:
        signature = f.read(8)
    if signature == b"\x89HDF\r\n\x1a\n":
        import h5py
        f = h5py.File(path, "r")
        return {k: f[k] for k in f.keys()}, f.close
    if signature[:3] == b"CDF":
        from scipy.io import netcdf_file
        f = netcdf_file(path, "r", mmap=False)
        return dict(f.variables), f.close
    raise ValueError(f"{path} is not a netCDF grid")


def _first(variables: Mapping[str, Any], names: Sequence[str], path: str):
    for name in names:
        if name in variables:
            return variables[name]
    raise KeyError(f"{path}: none of the variables {', '.join(names)} found "
                   f"(the grid has {', '.join(variables)})")


def _fill_value(variable) -> float | None:
    """The variable's _FillValue (h5py keeps it in ``attrs``, scipy as an attribute)."""
    attrs = getattr(variable, "attrs", None)
    fill = attrs.get("_FillValue") if attrs is not None else getattr(variable, "_FillValue", None)
    return None if fill is None else float(np.asarray(fill).ravel()[0])


def _index_range(axis: np.ndarray, lo: float, hi: float) -> slice:
    inside = np.nonzero((axis >= lo) & (axis <= hi))[0]
    if inside.size == 0:
        raise ValueError(f"the grid does not cover {lo}..{hi}")
    return slice(int(inside.min()), int(inside.max()) + 1)


def read_grid(path: str, extent: Sequence[float], max_size: int = 1500):
    """Read the part of a grid inside ``extent`` ([lon_min, lon_max, lat_min, lat_max]).

    Returns (lon, lat, elevation) with elevation of shape (lat, lon). The grid is
    decimated so neither side exceeds ``max_size`` cells. Grids with longitudes in
    0..360 are accepted.
    """
    variables, close = _open_grid(path)
    try:
        lon = np.asarray(_first(variables, LON_NAMES, path)[:], float)
        lat = np.asarray(_first(variables, LAT_NAMES, path)[:], float)
        z = _first(variables, ELEVATION_NAMES, path)

        lon_min, lon_max, lat_min, lat_max = extent
        shift = 360.0 if lon.max() > 180.0 and lon_min < 0 else 0.0
        cols = _index_range(lon, lon_min + shift, lon_max + shift)
        rows = _index_range(lat, lat_min, lat_max)
        col_step = max(1, math.ceil((cols.stop - cols.start) / max_size))
        row_step = max(1, math.ceil((rows.stop - rows.start) / max_size))
        cols = slice(cols.start, cols.stop, col_step)
        rows = slice(rows.start, rows.stop, row_step)

        data = np.asarray(z[rows, cols], float)
        fill = _fill_value(z)
        if fill is not None:
            data[data == fill] = np.nan
        return lon[cols] - shift, lat[rows], data
    finally:
        close()


def elevation_cmap() -> LinearSegmentedColormap:
    """Blues below sea level, greens to browns above (close to GMT's ``mby``).

    Use with ``TwoSlopeNorm(vcenter=0)`` so the coastline sits at the colour change."""
    ocean = ["#0b1f4d", "#173f7a", "#2f6aa8", "#5f9ccf", "#a7cde8", "#d6ecf7"]
    land = ["#3d7a3a", "#8fb36a", "#e5d88f", "#c49a5c", "#8a6a4f", "#f2f2f2"]
    stops = [(0.499 * i / (len(ocean) - 1), c) for i, c in enumerate(ocean)]
    stops += [(0.5 + 0.5 * i / (len(land) - 1), c) for i, c in enumerate(land)]
    return LinearSegmentedColormap.from_list("elevation", stops)


def plot_event_map(
    filename: str,
    earthquake: Mapping[str, Any],
    *,
    stations: Mapping[str, Sequence[float]] | None = None,
    cable: tuple[Sequence[float], Sequence[float]] | None = None,
    extent: Sequence[float] | None = None,
    grid_path: str | None = None,
    title: str | None = None,
    formats: Sequence[str] = ("pdf", "png"),
    show: bool = True,
) -> list[str]:
    """Draw the location map of an earthquake and save it as ``<filename>.<format>``.

    Args:
        filename: Output path without extension; its folder is created if needed.
        earthquake: ``latitude``, ``longitude``, ``depth`` (km) and ``magnitude``.
        stations: ``{name: (latitude, longitude)}``, drawn as red diamonds.
        cable: (latitudes, longitudes) of the cable, drawn as a thick red line.
        extent: [lon_min, lon_max, lat_min, lat_max]. By default it covers the
                epicentre, the stations and the cable with a margin.
        grid_path: Elevation grid (netCDF, e.g. GEBCO or a GMT .grd), coloured with a
                   "Depth/Altitude (m)" colour bar. Without it, plain land and sea.
        title: Figure title (e.g. the event name).
        formats: File formats to write.
        show: Call ``plt.show()`` before closing the figure.

    Returns the list of files written. Raises ImportError when cartopy is missing.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.transforms import offset_copy

    stations = dict(stations or {})
    eq_lat, eq_lon = float(earthquake["latitude"]), float(earthquake["longitude"])
    if extent is None:
        lons, lats = [eq_lon], [eq_lat]
        for lat, lon in stations.values():
            lons.append(lon)
            lats.append(lat)
        if cable is not None and len(cable[0]):
            lats += list(cable[0])
            lons += list(cable[1])
        extent = map_extent(lons, lats)

    plate = ccrs.PlateCarree()
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
    ax.set_extent(list(extent), crs=plate)

    # Plain land and sea, under the grid where the grid does not reach
    ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#d6ecf7", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#e5d88f", zorder=0)
    if grid_path:
        try:
            lon, lat, z = read_grid(grid_path, extent)
        except ValueError as e:
            logger.warning(f"Elevation grid not used: {e}")
        else:
            vmin, vmax = ELEVATION_RANGE
            mesh = ax.pcolormesh(lon, lat, z, transform=plate, cmap=elevation_cmap(),
                                 norm=TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax),
                                 shading="auto", rasterized=True, zorder=1)
            fig.colorbar(mesh, ax=ax, shrink=0.6, pad=0.02, extend="both", label="Depth/Altitude (m)")
    ax.coastlines("10m", linewidth=0.6, zorder=2)

    gridlines = ax.gridlines(crs=plate, draw_labels=True, linewidth=0.3, color="grey",
                             alpha=0.6, linestyle=":")
    gridlines.top_labels = gridlines.right_labels = False

    if cable is not None and len(cable[0]):
        ax.plot(cable[1], cable[0], color="red", linewidth=2.5, transform=ccrs.Geodetic(),
                label="DAS cable", zorder=4)

    def label(lon, lat, text, dx=6, **kwargs):
        """Text ``dx`` points right of the point, kept inside the map."""
        shifted = offset_copy(plate._as_mpl_transform(ax), fig=fig, units="points", x=dx)
        ax.text(lon, lat, text, transform=shifted, clip_on=True, ha="left",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.6, linewidth=0),
                **kwargs)

    for name, (lat, lon) in stations.items():
        ax.plot(lon, lat, marker="D", markersize=6, color="red", markeredgecolor="black",
                linestyle="none", transform=plate, zorder=5)
        label(lon, lat, name, fontsize=8, va="center", zorder=5)

    magnitude = earthquake.get("magnitude")
    size = 10 + 4 * float(magnitude) if magnitude is not None else 14
    ax.plot(eq_lon, eq_lat, marker="*", markersize=size, color="gold", markeredgecolor="black",
            linestyle="none", transform=plate, zorder=6)
    label(eq_lon, eq_lat, f"M{magnitude}, {earthquake.get('depth')} km", dx=size / 2 + 2, fontsize=9,
          fontweight="bold", va="center", zorder=6)

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")

    folder = os.path.dirname(filename)
    if folder:
        os.makedirs(folder, exist_ok=True)
    written = []
    for fmt in formats:
        path = f"{filename}.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        written.append(path)
    logger.info(f"Event map saved to: {', '.join(written)}")
    if show:
        plt.show()
    plt.close(fig)
    return written
