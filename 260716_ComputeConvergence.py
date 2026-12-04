# Compute the Parallel Fraction and Convergence Location of Ice Flow in Each Basin
# In this script, we take the smoothed MEaSUREs velocity field and
# measure how much of the basin flows in parallel
# and where the flow converges into a stream.

# M. Ranganathan
# 2026-07

# ----------------------- #
# ---- Import Things ---- #
# ----------------------- #

import os
import sys
import time
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from scipy.ndimage import uniform_filter, gaussian_filter

# ----------------------- #
# ------ Functions ------ #
# ----------------------- #

# -- Process Data Functions -- #
def gsmooth(a, s):

    """
    NaN-aware Gaussian smoothing.

    Inputs:
    ----------
    a: 2-D array, NaN where there is no data
    s: Gaussian standard deviation in pixels (0 or None returns a unchanged)

    Outputs:
    ----------
    out: smoothed array, NaN where a was NaN
    """

    if not s:
        return a
    finite = np.isfinite(a)
    filled = np.where(finite, a, 0.0)
    num = gaussian_filter(filled, s)
    den = gaussian_filter(finite.astype(float), s)
    out = num / np.where(den > 0, den, np.nan)
    out[~finite] = np.nan

    return out


def wmean(a, size):

    """
    NaN-aware moving-window mean.

    Inputs:
    ----------
    a: 2-D array, NaN where there is no data
    size: window size in pixels

    Outputs:
    ----------
    the windowed mean of the finite values
    """

    finite = np.isfinite(a)
    filled = np.where(finite, a, 0.0)
    num = uniform_filter(filled, size)
    den = uniform_filter(finite.astype(float), size)

    return num / np.where(den > 0, den, np.nan)


def read_window(pts, sx, sy, pad_m, smooth_px):

    """
    Read and lightly smooth the velocity components in a padded window around a set of points.

    Inputs:
    ----------
    pts: (n, 2) array of x, y coordinates (m) that the window must contain
    sx, sy: open rasterio datasets of the x and y velocity
    pad_m: padding around the points (m)
    smooth_px: Gaussian pre-smoothing of the velocity (pixels)

    Outputs:
    ----------
    vx, vy: smoothed velocity components, NaN where there is no data
    wt: affine transform of the window
    """

    minx, miny = pts.min(0) - pad_m
    maxx, maxy = pts.max(0) + pad_m
    window = from_bounds(minx, miny, maxx, maxy, sx.transform)
    vx = sx.read(1, window=window).astype('float64')
    vy = sy.read(1, window=window).astype('float64')
    wt = sx.window_transform(window)
    for nodata in (sx.nodata, sy.nodata):
        if nodata is not None:
            vx[vx == nodata] = np.nan
            vy[vy == nodata] = np.nan
    bad = ~np.isfinite(vx) | ~np.isfinite(vy) | ((vx == 0) & (vy == 0))
    vx[bad] = np.nan
    vy[bad] = np.nan
    vx = gsmooth(vx, smooth_px)
    vy = gsmooth(vy, smooth_px)

    return vx, vy, wt

# -- Flowline Functions -- #
def orient(pts):

    """
    Order flowline vertices outlet first: the endpoint farther from the pole is the outlet.

    Inputs:
    ----------
    pts: (n, 2) array of flowline vertices

    Outputs:
    ----------
    the vertices, outlet first
    """

    return pts[::-1] if np.hypot(*pts[0]) < np.hypot(*pts[-1]) else pts


def coords(geo):

    """
    Vertices of a flowline geometry (the longest part of a MultiLineString).

    Inputs:
    ----------
    geo: LineString or MultiLineString

    Outputs:
    ----------
    (n, 2) array of vertices
    """

    return (np.array(geo.coords) if geo.geom_type == 'LineString'
            else np.array(max(geo.geoms, key=lambda part: part.length).coords))

# -- Parallelism Functions -- #
def compute_basin(pts, basin_polygon, sx, sy, window_px, parallel_threshold, pad_m, smooth_px):

    """
    Parallel fraction and convergence reach of one basin, from its non-parallelism field.

    Inputs:
    ----------
    pts: flowline vertices, outlet first
    basin_polygon: basin polygon, or None to use the whole read window
    sx, sy: open rasterio datasets of the x and y velocity
    window_px: window for the direction coherence (pixels)
    parallel_threshold: non-parallelism below this counts as parallel flow
    pad_m: padding of the read window (m)
    smooth_px: Gaussian pre-smoothing of the velocity (pixels)

    Outputs:
    ----------
    dictionary with the parallel fraction (par_frac), the convergence reach in km (reach), the number of
    valid pixels (n_valid) and whether a basin polygon was used (masked)
    """

    boundary_pts = (np.array((max(basin_polygon.geoms, key=lambda p: p.area) if basin_polygon.geom_type == 'MultiPolygon' else basin_polygon).exterior.coords)
                    if basin_polygon is not None else pts)
    vx, vy, wt = read_window(boundary_pts, sx, sy, pad_m, smooth_px)
    n_rows, n_cols = vx.shape
    speed = np.hypot(vx, vy)
    valid = np.isfinite(vx) & np.isfinite(vy) & (speed >= 1.0)
    unit_x = np.where(valid, vx / speed, np.nan)
    unit_y = np.where(valid, vy / speed, np.nan)
    non_parallelism = 1.0 - np.hypot(wmean(unit_x, window_px), wmean(unit_y, window_px))
    if basin_polygon is not None:
        inside = rasterize([(basin_polygon, 1)], out_shape=(n_rows, n_cols), transform=wt, fill=0, dtype='uint8').astype(bool)
    else:
        inside = np.ones((n_rows, n_cols), bool)
    use = inside & valid & np.isfinite(non_parallelism)
    x_centres = wt.c + (np.arange(n_cols) + 0.5) * wt.a
    y_centres = wt.f + (np.arange(n_rows) + 0.5) * wt.e
    grid_x, grid_y = np.meshgrid(x_centres, y_centres)
    par_frac = float(np.mean(non_parallelism[use] < parallel_threshold)) if use.any() else np.nan
    dist = np.hypot(grid_x - pts[0, 0], grid_y - pts[0, 1]) / 1000.0
    weight = np.clip(non_parallelism - parallel_threshold, 0, None)
    reach = np.nan
    if use.any():
        weight_used = weight[use]
        dist_used = dist[use]
        order = np.argsort(dist_used)
        cumulative_weight = np.cumsum(weight_used[order])
        if cumulative_weight[-1] > 0:
            reach = float(dist_used[order][np.searchsorted(cumulative_weight, 0.75 * cumulative_weight[-1])])

    return dict(par_frac=par_frac, reach=reach, n_valid=int(use.sum()), masked=(basin_polygon is not None))

# -- Load Data Functions -- #
def load_polys(basins_file, crs):

    """
    Load the basin polygons

    Inputs:
    ----------
    basins_file: path of the basin polygon shapefile
    crs: coordinate reference system to reproject to

    Outputs:
    ----------
    dictionary of basin name to polygon (empty if the file is missing)
    """

    if not os.path.exists(basins_file):
        print('basin polygon file not found (boundaries/masks skipped):', basins_file)
        return {}
    basins = gpd.read_file(basins_file).to_crs(crs)
    name_col = next((c for c in ['NAME', 'name', 'Subregion', 'BASIN', 'basin', 'Basin'] if c in basins.columns), None)

    return {str(row[name_col]).strip(): row.geometry for _, row in basins.iterrows()} if name_col else {}

# ----------------------- #
# ---- Main Function ---- #
# ----------------------- #

def main(Params):

    """
    Compute the parallel fraction and convergence reach of every basin

    Inputs:
    ----------
    Params: nested parameter dict (see the Run block) with 'inputParams'
            (velocity, flowline, metrics and basin files), 'parallelismParams'
            (window, threshold, padding, smoothing) and 'outputParams'
            (output folder and CSV)

    Outputs:
    ----------
    none (writes the CSV)
    """

    vx_file = Params['inputParams']['vx file']
    vy_file = Params['inputParams']['vy file']
    flowline_file = Params['inputParams']['flowline file']
    metrics_file = Params['inputParams']['metrics file']
    basins_file = Params['inputParams']['basin file']

    window_px = Params['parallelismParams']['window px']
    parallel_threshold = Params['parallelismParams']['parallel threshold']
    pad_m = Params['parallelismParams']['pad m']
    smooth_px = Params['parallelismParams']['smooth px']

    predictor_dir = Params['outputParams']['predictor dir']
    output_csv = Params['outputParams']['output csv']

    """ load the inputs """
    for path in (vx_file, vy_file, flowline_file):
        if not os.path.exists(path):
            sys.exit('missing input: ' + path)
    sx = rasterio.open(vx_file)
    sy = rasterio.open(vy_file)
    flowlines = gpd.read_file(flowline_file)
    name_col = next(c for c in ['basin_name', 'NAME', 'name'] if c in flowlines.columns)
    basin_polygons = load_polys(basins_file, sx.crs)
    metrics = pd.read_csv(metrics_file)[['basin_name', 'basin_length_mr_km']] if os.path.exists(metrics_file) else None

    """ every basin, one CSV row each """
    rows = []
    n_basins = len(flowlines)
    start_time = time.time()
    print(f'Full run: {n_basins} basins')
    for i, (_, row) in enumerate(flowlines.iterrows()):
        basin_name = str(row[name_col]).strip()
        try:
            pts = orient(coords(row.geometry))
        except Exception:
            print('  skip', basin_name, '(no geometry)')
            continue
        try:
            result = compute_basin(pts, basin_polygons.get(basin_name), sx, sy, window_px, parallel_threshold, pad_m, smooth_px)
        except Exception as e:
            print(f'  {basin_name}: ERROR {type(e).__name__}: {e}')
            continue
        basin_length_mr = np.nan
        if metrics is not None:
            match = metrics.loc[metrics.basin_name == basin_name, 'basin_length_mr_km']
            basin_length_mr = float(match.iloc[0]) if len(match) else np.nan
        rows.append(dict(basin_name=basin_name, parallel_fraction=result['par_frac'], convergence_reach_km=result['reach'],
                         convergence_reach_frac=(result['reach'] / basin_length_mr if (np.isfinite(result['reach']) and basin_length_mr == basin_length_mr and basin_length_mr) else np.nan),
                         basin_length_mr_km=basin_length_mr, n_valid_px=result['n_valid'], masked=result['masked']))
        if (i + 1) % 20 == 0:
            print(f'  [{i + 1}/{n_basins}] {basin_name}  ({time.time() - start_time:.0f}s)', flush=True)
    sx.close()
    sy.close()

    """ save the CSV """
    df = pd.DataFrame(rows)
    os.makedirs(predictor_dir, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f'\nwrote {len(df)} basins -> {output_csv}')
    print(df[['parallel_fraction', 'convergence_reach_km', 'convergence_reach_frac']].describe())

# ----------------------- #
# --------- Run --------- #
# ----------------------- #
if __name__ == '__main__':
    params_input_filename = {'vx file': '/path/to/data/velocity_smoothed_vx.tif', # velocity components (your own; ours are smoothed MEaSUREs velocities)
                             'vy file': '/path/to/data/velocity_smoothed_vy.tif',
                             'flowline file': '/path/to/Clean_Code/AIS_Flowlines/Antarctica_LongestFlowline_BasinGeometry_basins=MEaSUREs_resolution=450_minvelocity=30.shp',
                             'metrics file': '/path/to/Clean_Code/AIS_Flowlines/Antarctica_LongestFlowline_BasinGeometry_basins=MEaSUREs_resolution=450_minvelocity=30_metrics.csv',
                             'basin file': '/path/to/data/Measures_Boundaries/Basins_Antarctica_v02.shp'}

    params_parallelism = {'window px': 15, # ~7 km window for direction coherence
                          'parallel threshold': 0.10, # non-parallelism below this counts as parallel
                          'pad m': 25000.0, # raster read pad around the basin bounding box
                          'smooth px': 2} # light Gaussian pre-smoothing of the velocity

    params_output = {'predictor dir': '/path/to/Clean_Code/AIS_Flowlines',
                     'output csv': '/path/to/Clean_Code/AIS_Flowlines/antarctica_convergence_parallelism_per_basin.csv'}

    Params = {'inputParams': params_input_filename,
              'parallelismParams': params_parallelism,
              'outputParams': params_output}

    main(Params)
