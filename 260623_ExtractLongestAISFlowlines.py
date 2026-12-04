# Identify and Extract Flowlines in the Antarctic Ice Sheet
# In this script, we take MEaSUREs ice velocity data and
# MEaSUREs basins and identify the longest flowline in each
# basin. We then calculate the length along with basin
# geometry and export that into a CSV file. This also exports
# the longest flowlines as a shapefile.

# M. Ranganathan
# 2026-06

# ----------------------- #
# ---- Import Things ---- #
# ----------------------- #

import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.signal import savgol_filter
from shapely.geometry import shape, Point, LineString, MultiLineString
import pandas as pd
import geopandas as gpd
import time
from datetime import datetime, timedelta

# ----------------------- #
# ------ Functions ------ #
# ----------------------- #

# -- Top Level Functions -- #
def log_and_print(log_file,message):

    """
    This function writes output to a log file, if one is given.

    Inputs:
    ----------
    log_file: name of log file, or None to write nothing
    message: text to write

    Outputs:
    ----------
    none
    """

    if log_file is None:
        return
    with open(log_file, 'a') as f:
        f.write(message + '\n')

# -- Load Data Functions -- #
def load_velocity_data(log_file, vx_file, vy_file,
                       vx_fill_file, vy_fill_file):

    """
    Load velocity data.

    MEaSUREs 120m velocity data has a pole hole, but the 450m data
    does not. So here, we have the option to interpolate the 450m data
    onto a 120m grid and use that to fill in the pole hole in the
    120m velocity data to maximize spatial resolution.

    Inputs:
    ----------
    log_file: name of log file
    vx_file: file with x-direction velocity
    vy_file: file with y-direction velocity
    vx_fill_file, vy_fill_file: 450 m velocity files used to fill the pole hole, or None

    Outputs:
    ----------
    vx, vy: velocity fields
    transform, crs, bounds: info about the velocity data
    """

    """ Load MEaSUREs velocity data"""
    with rasterio.open(vx_file) as src:
        vx = src.read(1)
        transform = src.transform
        crs = src.crs
        bounds = src.bounds

    with rasterio.open(vy_file) as src:
        vy = src.read(1)


    """ fill areas with no data with NaN """
    vx = np.where(vx == -9999, np.nan, vx)
    vy = np.where(vy == -9999, np.nan, vy)
    vx = np.where(vx == -32767, np.nan, vx)
    vy = np.where(vy == -32767, np.nan, vy)

    """ if there is a file to fill the pole hole """
    if vx_fill_file is not None:

        """ load the fill data """
        with rasterio.open(vx_fill_file) as src:
            vx_fill = src.read(1)
            transform_fill = src.transform
            crs_fill = src.crs

        with rasterio.open(vy_fill_file) as src:
            vy_fill = src.read(1)

        """ resample the 450 m data onto 120 m """
        vx_fill_reproj = np.zeros_like(vx, dtype=vx_fill.dtype)
        reproject(
            source=vx_fill,
            destination=vx_fill_reproj,
            src_transform=transform_fill,
            src_crs=crs_fill,
            dst_transform=transform,
            dst_crs=crs,
            resampling=Resampling.nearest
        )

        vy_fill_reproj = np.zeros_like(vy, dtype=vy_fill.dtype)
        reproject(
            source=vy_fill,
            destination=vy_fill_reproj,
            src_transform=transform_fill,
            src_crs=crs_fill,
            dst_transform=transform,
            dst_crs=crs,
            resampling=Resampling.nearest
        )

        vx_mask_120 = np.isnan(vx)
        vy_mask_120 = np.isnan(vy)

        """ fill the original data with the fill data """
        vx[vx_mask_120] = vx_fill_reproj[vx_mask_120]
        vy[vy_mask_120] = vy_fill_reproj[vy_mask_120]

    return vx, vy, transform, crs, bounds


def load_basins(basin_file):

    """
    Load information about the basins. Can be either the
    NASA MEaSUREs basins or the IMBIE basins.

    Inputs:
    ----------
    basin_file: name of file with basin info

    Outputs:
    ----------
    basins: geodataframe with basin info
    """

    if basin_file.endswith('.shp'):
        basins = gpd.read_file(basin_file)
    else:
        with rasterio.open(basin_file) as src:
            basin_raster = src.read(1)
            transform = src.transform
            crs = src.crs

        mask = basin_raster != 0
        results = []
        for geom, value in shapes(basin_raster, mask=mask, transform=transform):
            results.append({'geometry': shape(geom), 'basin_id': int(value)})

        basins = gpd.GeoDataFrame(results, crs=crs)

    return basins


def load_grounding_line(grounding_line_file, target_crs):

    """
    Load grounding line.

    Inputs:
    ----------
    grounding_line_file: file with grounding line
    target_crs: CRS to project the grounding line onto

    Outputs:
    ----------
    grounding_line: grounding line GDF
    """

    grounding_line = gpd.read_file(grounding_line_file)

    if target_crs is not None and grounding_line.crs != target_crs:
        grounding_line = grounding_line.to_crs(target_crs)

    return grounding_line


# -- Process Data Functions -- #
def create_interpolators(vx, vy, transform):

    """
    Interpolate velocity data.

    Inputs:
    ----------
    vx,vy: velocities
    transform: velocity transform

    Outputs:
    ----------
    vx_interp, vy_interp: velocity interpolators
    """

    nrows, ncols = vx.shape

    """ create coordinate arrays """
    x = np.arange(ncols) * transform[0] + transform[2] # transform[0] is pixel width
    y = np.arange(nrows) * transform[4] + transform[5] # transform[4] is pixel height

    """ define interpolators with 'nearest' method """
    vx_interp = RegularGridInterpolator((y, x), vx,
                                         method='nearest',
                                         bounds_error=False, fill_value=np.nan)
    vy_interp = RegularGridInterpolator((y, x), vy,
                                         method='nearest',
                                         bounds_error=False, fill_value=np.nan)

    return vx_interp, vy_interp

def mask_ice_shelf(log_file, mask_file, crs, transform, vx, vy):

    """
    Mask out the ice shelves, only apply to grounded ice.

    Inputs:
    ----------
    log_file: file that outputs are logged to
    mask_file: file name for the ice shelf mask
    crs, transform: metadata for the velocity data
    vx, vy: velocity fields

    Outputs:
    ----------
    vx, vy: velocity fields with the mask applied
    """

    if mask_file:
        log_and_print(log_file,"  Loading BedMachine mask...")
        with rasterio.open(mask_file) as src:
            mask = src.read(1)
            mask_transform = src.transform
            mask_crs = src.crs

        """ reproject mask onto the velocity CRS """
        if mask_transform != transform or mask.shape != vx.shape:
            mask_reproj = np.zeros_like(vx, dtype=mask.dtype)
            reproject(
                source=mask,
                destination=mask_reproj,
                src_transform=mask_transform,
                src_crs=mask_crs,
                dst_transform=transform,
                dst_crs=crs,
                resampling=Resampling.nearest
            )
            mask = mask_reproj

        """ mask out ice shelves (2 is grounded ice in the BedMachine mask) """
        grounded_ice_mask = (mask == 2)
        vx = np.where(grounded_ice_mask, vx, np.nan)
        vy = np.where(grounded_ice_mask, vy, np.nan)
        log_and_print(log_file,f"  Masked to grounded ice only ({np.sum(grounded_ice_mask)} pixels)")

    return vx, vy

def fill_small_holes(vx, vy, max_hole_size):

    """
    Fill holes in the velocity data by interpolating.

    Inputs:
    ----------
    vx, vy : velocity component arrays
    max_hole_size : maximum hole radius to fill (in pixels)

    Outputs:
    ----------
    vx_filled, vy_filled : velocity arrays with small holes filled
    """

    """ find all holes and valid data """
    valid = ~np.isnan(vx) & ~np.isnan(vy)
    holes = ~valid

    """ fill small holes based on max_hole_size """
    distance_to_valid = distance_transform_edt(holes)
    small_holes = holes & (distance_to_valid <= max_hole_size)

    """ if there aren't small holes, return velocities """
    if not np.any(small_holes):
        return vx, vy

    """ find where the valid data and holes are """
    rows, cols = np.where(valid)
    valid_coords = np.column_stack([rows, cols])

    hole_rows, hole_cols = np.where(small_holes)
    hole_coords = np.column_stack([hole_rows, hole_cols])

    """ interpolate using nearest neighbors to fill holes """
    vx_filled = vx.copy()
    vy_filled = vy.copy()

    vx_at_valid = vx[valid]
    vy_at_valid = vy[valid]

    vx_interpolated = griddata(valid_coords, vx_at_valid, hole_coords,
                               method='nearest', fill_value=np.nan)
    vy_interpolated = griddata(valid_coords, vy_at_valid, hole_coords,
                               method='nearest', fill_value=np.nan)

    vx_filled[small_holes] = vx_interpolated
    vy_filled[small_holes] = vy_interpolated

    num_filled = np.sum(small_holes)
    print(f"      Filled {num_filled} pixels in small holes")

    return vx_filled, vy_filled

# -- Find Flowline Functions -- #
def find_grounding_line_seeds(basin_geom, grounding_line_geom, vx_interp, vy_interp,
                              spacing, min_velocity, buffer):

    """
    Find seed points along the grounding line in a basin.

    Inputs:
    ----------
    basin_geom: geometry of basin
    grounding_line_geom: geometry of grounding line
    vx_interp, vy_interp: velocity interpolators
    spacing: spacing between seed points (m)
    min_velocity: minimum velocity at seed points (m/yr)
    buffer: buffer for basin boundary in case of mismatches in grounding line (m)

    Outputs:
    ----------
    seed_points : list of seed points (x,y,v_mag)
    """

    if isinstance(grounding_line_geom, gpd.GeoDataFrame): # if GeoDataFrame
        gl_geom = grounding_line_geom.unary_union # combine into one geometry
    else:
        gl_geom = grounding_line_geom

    """ find intersection between grounding line and basin """
    basin_buffered = basin_geom.buffer(buffer) # use buffer in case there's a mismatch in overlap
    intersection = gl_geom.intersection(basin_buffered)
    if intersection.is_empty:
        return []

    """ convert intersection to LineStrings """
    if isinstance(intersection, LineString):
        lines = [intersection]
    elif isinstance(intersection, MultiLineString):
        lines = list(intersection.geoms)
    else:
        return []

    """ seed points along the grounding line segments """
    seed_points = []
    for line in lines:
        line_length = line.length

        """ find number of points """
        if line_length < spacing:
            n_points = 1 # if line is shorter than spacing, use midpoint
        else:
            n_points = int(line_length / spacing) + 1

        """ define points """
        for i in range(n_points):
            distance = i * spacing
            if distance > line_length:
                distance = line_length

            point = line.interpolate(distance)
            x, y = point.x, point.y

            """ check the velocity at points within one seed spacing of the basin """
            if basin_geom.buffer(spacing).contains(Point(x, y)):
                vx = vx_interp((y, x))
                vy = vy_interp((y, x))

                """ if velocity is high enough, add to seed points """
                if not np.isnan(vx) and not np.isnan(vy):
                    v_mag = np.sqrt(vx**2 + vy**2)
                    if v_mag >= min_velocity:
                        seed_points.append((float(x), float(y), float(v_mag)))

    return seed_points

def trace_flowline_upstream(seed_point, vx_interp, vy_interp, basin_geom,
                            step_size, max_steps, min_velocity, buffer,
                            stuck_check_steps, stuck_min_progress_steps, max_nan_steps):

    """
    This function traces a flowline starting at the grounding line and moving
    upstream. It defines the flowline based on a minimum velocity.

    Inputs:
    ----------
    seed_point: starting point (x,y)
    vx_interp, vy_interp: velocity interpolators
    basin_geom: basin geometry info
    step_size: distance to advance (m)
    max_steps: maximum number of steps
    min_velocity: minimum velocity threshold (m/yr)
    buffer: buffer for basin boundary in case of mismatches in grounding line (m)
    stuck_check_steps: number of steps over which progress is checked
    stuck_min_progress_steps: step lengths the trace must cover in that time, or it is stuck
    max_nan_steps: consecutive steps the trace may take across a velocity gap

    Outputs:
    ----------
    flowlines_string: flowline geometry
    diagnostics: diagnostic info about the flowline calculation
    """

    """ start at the seed point """
    flowline = [seed_point]
    current = np.array(seed_point, dtype=float)

    """ define a buffer around the basin boundary """
    basin_boundary = basin_geom.buffer(buffer)

    """ the trace is stuck if it covers less than this distance in stuck_check_steps steps """
    min_progress_distance = step_size * stuck_min_progress_steps

    """ count the steps taken across a velocity gap """
    consecutive_nan_steps = 0

    """ save diagnostics """
    diagnostics = {
        'stop_reason': None,
        'final_velocity': None,
        'steps_taken': 0,
        'nan_gaps_crossed': 0
    }

    for step in range(max_steps):
        diagnostics['steps_taken'] = step # track steps

        """ check if progress is being made at given intervals """
        if step > 0 and step % stuck_check_steps == 0:
            if len(flowline) > stuck_check_steps:
                old_position = np.array(flowline[-stuck_check_steps])
                current_position = np.array(flowline[-1])
                progress = np.linalg.norm(current_position - old_position)
                if progress < min_progress_distance:
                    diagnostics['stop_reason'] = 'stuck' # flowline isn't making progress
                    break

        """ get velocity at current point """
        vx = vx_interp((current[1], current[0]))
        vy = vy_interp((current[1], current[0]))

        """ if there are velocity data gaps, try to keep going """
        if np.isnan(vx) or np.isnan(vy):
            consecutive_nan_steps += 1

            # try to cross the gap by continuing in the direction of the last 10 points
            if len(flowline) >= 2:
                lookback = min(10, len(flowline) - 1)
                prev_vec = np.array(flowline[-1]) - np.array(flowline[-lookback])
                prev_mag = np.linalg.norm(prev_vec)

                if prev_mag > 0:
                    next_point = current + (prev_vec / prev_mag) * step_size

                    """ see if we are at the boundary, if so, stop """
                    if not basin_boundary.contains(Point(next_point)):
                        diagnostics['stop_reason'] = 'boundary_exit'
                        break

                    """ add to flowline """
                    flowline.append(tuple(next_point))
                    current = next_point

                    """ if too many NaN in a row, stop """
                    if consecutive_nan_steps > max_nan_steps:
                        diagnostics['stop_reason'] = 'too_many_nans'
                        break

                    continue

            """ stop if the data hole is too large """
            diagnostics['stop_reason'] = 'no_velocity_data'
            break
        else:
            if consecutive_nan_steps > 0:
                diagnostics['nan_gaps_crossed'] = diagnostics.get('nan_gaps_crossed', 0) + 1
            consecutive_nan_steps = 0

        """ calculate speed """
        v_mag = np.sqrt(vx**2 + vy**2)
        diagnostics['final_velocity'] = v_mag

        """ if speed is less than minimum, stop """
        if v_mag < min_velocity:
            diagnostics['stop_reason'] = 'low_velocity'
            break

        """ define next point based on the velocity direction (moving upstream) """
        vx_norm = -vx / v_mag
        vy_norm = -vy / v_mag

        next_point = current + np.array([vx_norm, vy_norm]) * step_size

        """ check if we're at the boundary; if so, stop """
        if not basin_boundary.contains(Point(next_point)):
            diagnostics['stop_reason'] = 'boundary_exit'
            break

        flowline.append(tuple(next_point))
        current = next_point

    """ if we've exceeded max steps, stop """
    if step >= max_steps - 1:
        diagnostics['stop_reason'] = 'max_steps'

    if len(flowline) > 1:
        return LineString(flowline), diagnostics
    else:
        return None, diagnostics


def smooth_path(line, window=7, polyorder=2):

    """
    Smooth a flowline with a Savitzky-Golay filter.

    The line is returned unchanged if it is shorter than the window.

    Inputs:
    ----------
    line: LineString to smooth
    window: filter window (points), made odd if even
    polyorder: order of the fitted polynomial

    Outputs:
    ----------
    the smoothed LineString
    """

    if line is None or window < 3:
        return line
    coords = np.array(line.coords)
    if len(coords) < window + 1:
        return line
    w = window if window % 2 == 1 else window + 1
    try:
        xs = savgol_filter(coords[:, 0], w, polyorder)
        ys = savgol_filter(coords[:, 1], w, polyorder)
    except Exception:
        return line
    smoothed = list(zip(xs, ys))
    return LineString(smoothed)


def clip_endpoint_loops(line, max_clip_km=10):

    """
    Trim a loop at the upstream end of a flowline.

    Everything after the point of greatest distance along the line is
    clipped, unless that tail is longer than max_clip_km.

    Inputs:
    ----------
    line: LineString of the flowline, starting at the outlet
    max_clip_km: longest tail that is clipped (km)

    Outputs:
    ----------
    the clipped LineString
    """

    if line is None:
        return line
    coords = np.array(line.coords)
    if len(coords) < 5:
        return line
    seg = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(seg)])
    end_idx = int(np.argmax(cumlen))
    if end_idx >= len(coords) - 1:
        return line
    clip_km = (cumlen[-1] - cumlen[end_idx]) / 1000
    if clip_km > max_clip_km:
        return line
    return LineString(coords[:end_idx + 1])


def trace_flowline_upstream_ridge(seed_point, vx_interp, vy_interp, basin_geom,
                                  step_size, max_steps, min_velocity, buffer,
                                  stuck_check_steps, stuck_min_progress_steps, max_nan_steps,
                                  subthresh_tolerance=20):

    """
    Trace a flowline upstream by following the velocity ridge.

    Inputs:
    ----------
    seed_point: starting point (x,y)
    vx_interp, vy_interp: velocity interpolators
    basin_geom: basin geometry info
    step_size: distance to advance (m)
    max_steps: maximum number of steps
    min_velocity: minimum velocity threshold (m/yr)
    buffer: buffer for basin boundary in case of mismatches in grounding line (m)
    stuck_check_steps: number of steps over which progress is checked
    stuck_min_progress_steps: step lengths the trace must cover in that time, or it is stuck
    max_nan_steps: consecutive steps the trace may take across a velocity gap
    subthresh_tolerance: consecutive steps the trace may take below min_velocity

    Outputs:
    ----------
    flowline geometry (LineString, or None)
    diagnostics: diagnostic info about the flowline calculation
    """

    flowline = [seed_point]
    current = np.array(seed_point, dtype=float)
    prev = None
    basin_boundary = basin_geom.buffer(buffer)

    diagnostics = {'stop_reason': None, 'final_velocity': None,
                   'steps_taken': 0, 'subthresh_steps': 0,
                   'nan_gaps_crossed': 0}

    consecutive_subthresh = 0
    consecutive_nans = 0
    last_upstream = None

    """ the eight candidate step directions """
    n_dirs = 8
    candidate_dirs = np.array([
        [np.cos(2 * np.pi * k / n_dirs), np.sin(2 * np.pi * k / n_dirs)]
        for k in range(n_dirs)
    ])

    min_progress_distance = step_size * stuck_min_progress_steps

    step = 0
    for step in range(max_steps):
        diagnostics['steps_taken'] = step

        if step > 0 and step % stuck_check_steps == 0:
            if len(flowline) > stuck_check_steps:
                old_pos = np.array(flowline[-stuck_check_steps])
                cur_pos = np.array(flowline[-1])
                if np.linalg.norm(cur_pos - old_pos) < min_progress_distance:
                    diagnostics['stop_reason'] = 'stuck'
                    break

        vx = vx_interp((current[1], current[0]))
        vy = vy_interp((current[1], current[0]))

        if np.isnan(vx) or np.isnan(vy):
            consecutive_nans += 1
            if consecutive_nans > max_nan_steps:
                diagnostics['stop_reason'] = 'too_many_nans'
                break
            if last_upstream is None:
                diagnostics['stop_reason'] = 'no_velocity_data'
                break
            next_point = current + last_upstream * step_size
            if not basin_boundary.contains(Point(next_point)):
                diagnostics['stop_reason'] = 'boundary_exit'
                break
            flowline.append(tuple(next_point))
            current = next_point
            continue
        else:
            if consecutive_nans > 0:
                diagnostics['nan_gaps_crossed'] += 1
            consecutive_nans = 0

        v_mag = np.sqrt(vx * vx + vy * vy)
        diagnostics['final_velocity'] = v_mag

        if v_mag >= min_velocity:
            upstream = np.array([-vx, -vy]) / v_mag
            last_upstream = upstream
            consecutive_subthresh = 0
        else:
            consecutive_subthresh += 1
            diagnostics['subthresh_steps'] = max(diagnostics['subthresh_steps'],
                                                  consecutive_subthresh)
            if consecutive_subthresh > subthresh_tolerance:
                diagnostics['stop_reason'] = 'low_velocity'
                break
            if last_upstream is None:
                diagnostics['stop_reason'] = 'low_velocity'
                break
            upstream = last_upstream

        best_vmag = -np.inf
        best_next = None
        for d in candidate_dirs:
            if np.dot(d, upstream) <= 0:
                continue
            cand = current + d * step_size
            if not basin_boundary.contains(Point(cand)):
                continue
            if prev is not None and np.linalg.norm(cand - prev) < 0.5 * step_size:
                continue
            cvx = vx_interp((cand[1], cand[0]))
            cvy = vy_interp((cand[1], cand[0]))
            if np.isnan(cvx) or np.isnan(cvy):
                continue
            cmag = np.sqrt(cvx * cvx + cvy * cvy)
            if cmag > best_vmag:
                best_vmag = cmag
                best_next = cand

        if best_next is None:
            diagnostics['stop_reason'] = 'boundary_exit'
            break

        prev = current.copy()
        flowline.append(tuple(best_next))
        current = best_next

    if step >= max_steps - 1:
        diagnostics['stop_reason'] = 'max_steps'

    if len(flowline) > 1:
        return LineString(flowline), diagnostics
    return None, diagnostics


def find_longest_flowline_from_grounding_line(log_file, basin_geom, grounding_line_geom,
                                              vx_interp, vy_interp,
                                              step_size, seed_spacing, min_velocity, max_steps, buffer,
                                              stuck_check_steps, stuck_min_progress_steps, max_nan_steps,
                                              basin_overrides, basin_name=None):

    """
    This function finds the longest flowline in a basin, seeding from the grounding
    line and tracing upstream.

    Inputs:
    ----------
    log_file: file that outputs are logged to
    basin_geom: basin geometry
    grounding_line_geom: grounding line geometry
    vx_interp, vy_interp: velocity interpolators
    step_size: distance to advance (m)
    seed_spacing: spacing of seed points
    min_velocity: minimum velocity threshold (m/yr)
    max_steps: maximum steps when tracing flowline
    buffer: buffer for basin boundary in case of mismatches in grounding line (m)
    stuck_check_steps, stuck_min_progress_steps: stuck-trace test (see trace_flowline_upstream)
    max_nan_steps: consecutive steps a trace may take across a velocity gap
    basin_overrides: tracing settings of the basins traced along the velocity ridge, by basin name
    basin_name: name of the basin, to look up in basin_overrides

    Outputs:
    ----------
    longest_flowline: longest flowline as LineString
    max_length: length of longest flowline
    diagnostics: info about the flowline calculation
    """

    """ find seed points along grounding line """
    seed_points = find_grounding_line_seeds(basin_geom, grounding_line_geom,
                                           vx_interp, vy_interp,
                                           seed_spacing,
                                           min_velocity, buffer)
    log_and_print(log_file, f"    Found {len(seed_points)} seed points on grounding line")

    """ if no seed points are found, exit """
    if len(seed_points) == 0:
        diagnostics = {
            'valid_seeds': 0,
            'no_velocity': 0,
            'flowlines_found': 0,
            'short_flowlines': 0,
            'stop_reasons': {}
        }
        log_and_print(log_file, f"    ERROR: No valid seed points found on grounding line!")
        return None, 0, diagnostics

    """ sort seed points by velocity """
    seed_points.sort(key=lambda p: p[2], reverse=True)

    velocities = [p[2] for p in seed_points]
    log_and_print(log_file, f"    Seed velocity range: {min(velocities):.1f} to {max(velocities):.1f} m/yr")
    log_and_print(log_file, f"    Median seed velocity: {np.median(velocities):.1f} m/yr")

    """ for all seed points, trace flowlines """
    longest_flowline = None
    max_length = 0
    flowlines_found = 0
    short_flowlines = 0
    flowline_lengths = []
    stop_reasons = {}
    all_diagnostics = []

    override = basin_overrides.get(basin_name) if basin_name else None
    if override:
        log_and_print(log_file, f"    [override] {basin_name}: applying {override.get('trace mode')} trace + patch")
    for i, (x, y, v_mag) in enumerate(seed_points):
        if override and override.get('trace mode') == 'ridge':
            flowline, diag = trace_flowline_upstream_ridge(
                (x, y), vx_interp, vy_interp, basin_geom, step_size, max_steps,
                min_velocity, override.get('buffer', buffer),
                stuck_check_steps, stuck_min_progress_steps, max_nan_steps,
                subthresh_tolerance=override.get('subthreshold tolerance', 20))
            # clip any loop at the upstream end, then smooth
            if flowline is not None and override.get('endpoint clip'):
                flowline = clip_endpoint_loops(flowline, max_clip_km=override.get('endpoint clip max km', 10))
            if flowline is not None and override.get('smooth window', 0) >= 3:
                flowline = smooth_path(flowline, window=override['smooth window'], polyorder=3)
        else:
            flowline, diag = trace_flowline_upstream((x, y), vx_interp, vy_interp,
                                                     basin_geom, step_size, max_steps,
                                                     min_velocity, buffer,
                                                     stuck_check_steps, stuck_min_progress_steps, max_nan_steps)

        all_diagnostics.append(diag)

        """ save the reasons for stopping """
        reason = diag.get('stop_reason', 'unknown')
        stop_reasons[reason] = stop_reasons.get(reason, 0) + 1

        """ see if it's the longest flowline """
        if flowline: # if flowline found
            flowlines_found += 1
            length = flowline.length
            flowline_lengths.append(length)

            if length < 1000:
                short_flowlines += 1

            if length > max_length:
                max_length = length
                longest_flowline = flowline
                log_and_print(log_file, f"      New longest: {max_length/1000:.1f} km (seed #{i+1}, v={v_mag:.1f} m/yr, stop: {reason})")

    """ output flowline info """
    if flowline_lengths:
        log_and_print(log_file, f"    Flowline statistics:")
        log_and_print(log_file, f"      Count: {len(flowline_lengths)}")
        log_and_print(log_file, f"      Lengths: min={min(flowline_lengths)/1000:.1f} km, max={max(flowline_lengths)/1000:.1f} km, mean={np.mean(flowline_lengths)/1000:.1f} km")
        log_and_print(log_file, f"    Stop reasons: {stop_reasons}")

    """ save diagnostics """
    diagnostics = {
        'valid_seeds': len(seed_points),
        'no_velocity': 0,
        'flowlines_found': flowlines_found,
        'short_flowlines': short_flowlines,
        'stop_reasons': stop_reasons
    }

    return longest_flowline, max_length, diagnostics

# -- Basin Geometry Functions -- #
def extract_basin_info(basin_row):

    """
    Extract basin info, including name, region, subregion.

    Inputs:
    ----------
    basin_row: row of basin from geodataframe

    Outputs:
    ----------
    name: basin name
    region: basin region
    subregion: basin subregion
    """

    """ account for different column names """
    name_columns = ['NAME', 'Name', 'name', 'basin_name', 'BASIN_NAME', 'Basin_Name']
    region_columns = ['REGION', 'Region', 'region', 'Regions', 'REGIONS']
    subregion_columns = ['SUBREGION', 'SubRregion', 'subregion', 'Subregions', 'SUBREGIONS']

    name = None
    for col in name_columns:
        if col in basin_row.index:
            name = basin_row[col]
            break

    region = None
    for col in region_columns:
        if col in basin_row.index:
            region = basin_row[col]
            break

    subregion = None
    for col in subregion_columns:
        if col in basin_row.index:
            subregion = basin_row[col]
            break

    if name is None:
        name = basin_row.get('basin_id', basin_row.name)

    return name, region, subregion

def calculate_basin_length_maritan_rigon(basin_geom, flowline=None):

    """
    Maritan/Rigon basin length L_|| — Euclidean distance from the outlet
    to the farthest point on the divide along the flow direction.

    Inputs:
    ----------
    basin_geom: basin geometry
    flowline: LineString of the longest flowline. coords[0] must be
              at the outlet (grounding line) and coords[-1] is used
              only to define the flow direction.

    Outputs:
    ----------
    max_distance: L_|| (m), or NaN if degenerate
    """

    if flowline is None:
        return np.nan

    coords = list(flowline.coords)
    if len(coords) < 2:
        return np.nan

    outlet = np.array(coords[0], dtype=float)
    terminus = np.array(coords[-1], dtype=float)
    flow_vec = terminus - outlet
    flow_mag = np.linalg.norm(flow_vec)
    if flow_mag == 0:
        return np.nan
    flow_unit = flow_vec / flow_mag

    if basin_geom.geom_type == 'MultiPolygon':
        polys = list(basin_geom.geoms)
        outlet_pt = Point(outlet[0], outlet[1])
        containing = [p for p in polys if p.buffer(1.0).contains(outlet_pt)]
        if containing:
            poly = max(containing, key=lambda p: p.area)
        else:
            poly = max(polys, key=lambda p: p.area)
    else:
        poly = basin_geom

    ray_length = 1.0e8  # 100,000 km
    far_point = outlet + flow_unit * ray_length
    ray = LineString([tuple(outlet), tuple(far_point)])

    intersection = ray.intersection(poly.boundary)
    if intersection.is_empty:
        return np.nan

    points = []
    geom_type = intersection.geom_type
    if geom_type == 'Point':
        points.append((intersection.x, intersection.y))
    elif geom_type == 'MultiPoint':
        points.extend([(p.x, p.y) for p in intersection.geoms])
    elif geom_type in ('LineString', 'MultiLineString'):
        lines = [intersection] if geom_type == 'LineString' else list(intersection.geoms)
        for line in lines:
            points.extend(list(line.coords))
    elif geom_type == 'GeometryCollection':
        for g in intersection.geoms:
            if g.geom_type == 'Point':
                points.append((g.x, g.y))
            elif g.geom_type == 'MultiPoint':
                points.extend([(p.x, p.y) for p in g.geoms])
            elif g.geom_type in ('LineString', 'MultiLineString'):
                lines = [g] if g.geom_type == 'LineString' else list(g.geoms)
                for line in lines:
                    points.extend(list(line.coords))

    if not points:
        return np.nan

    pts_arr = np.array(points, dtype=float)
    distances = np.hypot(pts_arr[:, 0] - outlet[0], pts_arr[:, 1] - outlet[1])
    max_distance = float(np.max(distances))

    if not np.isfinite(max_distance) or max_distance <= 0:
        return np.nan

    return max_distance


def calculate_basin_length_classical(basin_geom, flowline=None):

    """
    Classical channel-sinuosity basin length — Euclidean straight-line
    distance between the flowline's outlet and its upstream terminus.

    Inputs:
    ----------
    basin_geom: basin geometry (unused)
    flowline: LineString of the longest flowline. coords[0] is the
              outlet, coords[-1] is the upstream terminus.

    Outputs:
    ----------
    distance: Euclidean distance between flowline endpoints (m), or
              NaN if degenerate
    """

    if flowline is None:
        return np.nan

    coords = list(flowline.coords)
    if len(coords) < 2:
        return np.nan

    outlet = np.array(coords[0], dtype=float)
    terminus = np.array(coords[-1], dtype=float)
    distance = float(np.linalg.norm(terminus - outlet))

    if not np.isfinite(distance) or distance <= 0:
        return np.nan

    return distance


def calculate_basin_area(basin_geom):

    """
    Find basin area (m^2).

    Inputs:
    ----------
    basin_geom: basin geometry

    Outputs:
    ----------
    basin_geom.area: basin area (m^2)
    """

    return basin_geom.area

def calculate_basin_width(basin_geom, basin_length):

    """
    Find basin width by area / length.

    Inputs:
    ----------
    basin_geom: basin geometry
    basin_length: basin length (m); may be NaN if no flow direction is
                  defined for this basin

    Outputs:
    ----------
    width: basin width (m), NaN if basin_length is NaN or non-positive
    """

    area = basin_geom.area

    if basin_length is None or not np.isfinite(basin_length) or basin_length <= 0:
        return np.nan

    width = area / basin_length

    return width

# -- Save Functions -- #
def define_output_filename(Params):

    """
    Define the output filename (without extension) from the basins, resolution and velocity threshold.

    Inputs:
    ----------
    Params: dictionary of parameters

    Outputs:
    ----------
    filename: output filename, in the output folder
    """

    if 'IMBIE' in Params['inputParams']['basin file']:
        basin_type = 'IMBIE'
    else:
        basin_type = 'MEaSUREs'

    if Params['velocityParams']['vx fill file'] is not None:
        resolution = '120'
    else:
        resolution = '450'

    parts = ['Antarctica', 'LongestFlowline', 'BasinGeometry',
             'basins=' + str(basin_type),
             'resolution=' + str(resolution),
             'minvelocity=' + str(Params['flowlineParams']['minimum velocity'])]

    filename = "_".join(parts)
    # the outputs of every velocity threshold go in one folder, with the threshold in the file name
    output_dir = Params['outputParams']['output dir']
    os.makedirs(output_dir, exist_ok=True)
    filename = output_dir + filename

    return filename

# ----------------------- #
# ---- Main Function ---- #
# ----------------------- #

def main(Params):

    """
    Main function to extract longest flowlines from basins

    Inputs:
    ----------
    Params: nested parameter dict (see the Run block) with 'inputParams'
            (data files), 'velocityParams' (velocity processing),
            'flowlineParams' (tracing and basin length) and 'outputParams'
            (output folder, log)

    Outputs:
    ----------
    flowlines_gdf, metrics_df: dataframes with the flowlines and relevant basin metrics
    """

    # unpack Params
    vx_file = Params['inputParams']['vx file']
    vy_file = Params['inputParams']['vy file']
    mask_file = Params['inputParams']['mask file']
    basin_file = Params['inputParams']['basin file']
    grounding_line_file = Params['inputParams']['grounding line file']

    vx_fill_file = Params['velocityParams']['vx fill file']
    vy_fill_file = Params['velocityParams']['vy fill file']
    max_hole_size = Params['velocityParams']['max hole size']

    seed_spacing = Params['flowlineParams']['seed spacing']
    max_steps = Params['flowlineParams']['max steps']
    step_size = Params['flowlineParams']['step size']
    min_velocity = Params['flowlineParams']['minimum velocity']
    buffer = Params['flowlineParams']['basin boundary buffer']
    stuck_check_steps = Params['flowlineParams']['stuck check steps']
    stuck_min_progress_steps = Params['flowlineParams']['stuck min progress steps']
    max_nan_steps = Params['flowlineParams']['max nan steps']
    basin_overrides = Params['flowlineParams']['per basin overrides']
    basin_length_definition = Params['flowlineParams']['basin length definition']


    write_log = Params['outputParams']['write log']

    if basin_length_definition not in ('maritan_rigon', 'classical'):
        raise ValueError(f"Unknown basin length definition '{basin_length_definition}'. "
                         f"Valid options: 'maritan_rigon', 'classical'")

    """ define output filenames """
    output_filename = define_output_filename(Params)
    output_file = output_filename + '.shp'
    output_csv = output_filename + '_metrics.csv'
    log_file = output_filename + '.txt' if write_log else None

    """ start log file """
    if log_file is not None:
        with open(log_file, 'w') as f:
            f.write(f"=== Flowline Extraction Log ===\n")
            f.write(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    start_time = time.time()

    print("Loading velocity data...")
    log_and_print(log_file,"Loading velocity data...")
    vx, vy, transform, crs, bounds = load_velocity_data(log_file, vx_file, vy_file,
                                                                vx_fill_file, vy_fill_file)

    print("Processing velocity data...")
    log_and_print(log_file,"Processing velocity data...")
    vx, vy = mask_ice_shelf(log_file, mask_file, crs, transform, vx, vy)
    vx, vy = fill_small_holes(vx, vy, max_hole_size)

    print("Creating velocity interpolators...")
    log_and_print(log_file,"Creating velocity interpolators...")
    vx_interp, vy_interp = create_interpolators(vx, vy, transform)

    print("Loading grounding line...")
    log_and_print(log_file, "Loading grounding line...")
    grounding_line = load_grounding_line(grounding_line_file, crs)

    print("Loading basin data...")
    log_and_print(log_file,"Loading basin data...")
    basins = load_basins(basin_file)

    if basins.crs != crs:
        basins = basins.to_crs(crs) # reproject if needed

    total_basins = len(basins)
    print(f"\nProcessing {total_basins} basins...")
    log_and_print(log_file,f"\nProcessing {total_basins} basins...\n")

    """ find flowlines """
    flowlines = []
    basin_metrics = []
    basin_times = []

    for idx, basin in basins.iterrows():
        basin_start_time = time.time()

        basin_id = basin.get('basin_id', basin.get('NAME', idx))
        basin_num = idx + 1

        """ print info to console """
        elapsed = time.time() - start_time
        if basin_num > 1:
            avg_time_per_basin = elapsed / (basin_num - 1)
            remaining_basins = total_basins - basin_num + 1
            eta_seconds = avg_time_per_basin * remaining_basins
            eta = timedelta(seconds=int(eta_seconds))
            print(f"[{basin_num}/{total_basins}] Processing: {basin_id} (ETA: {eta})")
        else:
            print(f"[{basin_num}/{total_basins}] Processing: {basin_id}")

        log_and_print(log_file,f"\n{'='*60}")
        log_and_print(log_file,f"Basin {basin_num}/{total_basins}: {basin_id}")
        log_and_print(log_file,f"{'='*60}")

        """ find basin info """
        basin_name, basin_region, basin_subregion = extract_basin_info(basin)
        log_and_print(log_file,f"Name: {basin_name}, Region: {basin_region}")

        """ calculate basin area """
        basin_area = calculate_basin_area(basin.geometry)
        basin_area_km2 = basin_area / 1e6
        log_and_print(log_file,f"Basin area: {basin_area_km2:.1f} km²")

        """ find longest flowline """
        flowline, length, diagnostics = find_longest_flowline_from_grounding_line(
            log_file, basin.geometry, grounding_line,
            vx_interp, vy_interp, step_size, seed_spacing, min_velocity, max_steps, buffer,
            stuck_check_steps, stuck_min_progress_steps, max_nan_steps,
            basin_overrides, basin_name=basin_name
        )

        """ save flowline info """
        if flowline:
            basin_length_mr = calculate_basin_length_maritan_rigon(basin.geometry, flowline)
            basin_length_cl = calculate_basin_length_classical(basin.geometry, flowline)

            basin_length = {'maritan_rigon': basin_length_mr, 'classical': basin_length_cl}[basin_length_definition]
            basin_length_km = basin_length / 1000 if np.isfinite(basin_length) else np.nan
            basin_length_mr_km = basin_length_mr / 1000 if np.isfinite(basin_length_mr) else np.nan
            basin_length_cl_km = basin_length_cl / 1000 if np.isfinite(basin_length_cl) else np.nan

            flowline_length_km = length / 1000
            basin_width = calculate_basin_width(basin.geometry, basin_length)
            basin_width_km = basin_width / 1000 if np.isfinite(basin_width) else np.nan

            flowlines.append({
                'geometry': flowline,
                'basin_id': basin_id,
                'basin_name': basin_name,
                'basin_region': basin_region,
                'basin_subregion': basin_subregion,
                'length_m': length,
                'length_km': flowline_length_km,
                'basin_area_m2': basin_area,
                'basin_area_km2': basin_area_km2,
                'basin_length_m': basin_length,
                'basin_length_km': basin_length_km,
                'basin_length_mr_m': basin_length_mr,
                'basin_length_mr_km': basin_length_mr_km,
                'basin_length_cl_m': basin_length_cl,
                'basin_length_cl_km': basin_length_cl_km,
                'basin_length_definition': 'both',
                'basin_width_m': basin_width,
                'basin_width_km': basin_width_km,
            })

            log_and_print(log_file, f"✓ Flowline found: {flowline_length_km:.1f} km")
            log_and_print(log_file, f"  Basin length (maritan_rigon): {basin_length_mr_km:.1f} km")
            log_and_print(log_file, f"  Basin length (classical):     {basin_length_cl_km:.1f} km")
            log_and_print(log_file, f"  Flowlines traced: {diagnostics['flowlines_found']}")
            log_and_print(log_file, f"  Reached boundary: {diagnostics.get('flowlines_reached_boundary', 0)}")
        else:
            basin_length = np.nan
            basin_length_km = np.nan
            basin_length_mr = np.nan
            basin_length_mr_km = np.nan
            basin_length_cl = np.nan
            basin_length_cl_km = np.nan
            flowline_length_km = 0
            basin_width = np.nan
            basin_width_km = np.nan
            flowline = None

            log_and_print(log_file, f"✗ No flowline found")
            log_and_print(log_file, f"  Basin length: NaN")
            log_and_print(log_file, f"  Valid seeds: {diagnostics['valid_seeds']}")
            log_and_print(log_file, f"  Seeds with no velocity: {diagnostics['no_velocity']}")
            log_and_print(log_file, f"  Flowlines traced: {diagnostics['flowlines_found']}")
            log_and_print(log_file, f"  Short flowlines (<1km): {diagnostics['short_flowlines']}")

        """ save basin info """
        basin_metrics.append({
            'basin_id': basin_id,
            'basin_name': basin_name,
            'basin_region': basin_region,
            'basin_subregion': basin_subregion,
            'flowline_length_km': flowline_length_km,
            'basin_area_km2': basin_area_km2,
            'basin_length_km': basin_length_km,
            'basin_length_mr_km': basin_length_mr_km,
            'basin_length_cl_km': basin_length_cl_km,
            'basin_length_definition': 'both',
            'basin_width_km': basin_width_km,
            'has_flowline': flowline is not None,
            'flowlines_traced': diagnostics['flowlines_found'],
            'flowlines_reached_boundary': diagnostics.get('flowlines_reached_boundary', 0),
        })

        """ track time """
        basin_time = time.time() - basin_start_time
        basin_times.append(basin_time)
        log_and_print(log_file,f"Processing time: {basin_time:.1f}s")

    """ save flowlines to geodataframe """
    print(f"\nSaving {len(flowlines)} flowlines to {output_file}...")
    log_and_print(log_file,f"\n{'='*60}")
    log_and_print(log_file,f"Saving {len(flowlines)} flowlines to {output_file}...")
    flowlines_gdf = gpd.GeoDataFrame(flowlines, crs=crs)
    flowlines_gdf.to_file(output_file)

    """ save basin metrics to dataframe """
    metrics_df = pd.DataFrame(basin_metrics)
    metrics_df = metrics_df.sort_values('flowline_length_km', ascending=False)
    metrics_df.to_csv(output_csv, index=False)
    print(f"Saved basin metrics to {output_csv}")
    log_and_print(log_file,f"Saved basin metrics to {output_csv}")

    """ print summary statistics """
    total_time = time.time() - start_time

    log_and_print(log_file,f"\n{'='*60}")
    log_and_print(log_file,"SUMMARY STATISTICS")
    log_and_print(log_file,f"{'='*60}")
    log_and_print(log_file,f"Total processing time: {timedelta(seconds=int(total_time))}")
    log_and_print(log_file,f"Average time per basin: {np.mean(basin_times):.1f}s")
    log_and_print(log_file,f"\nTotal basins processed: {len(basin_metrics)}")
    log_and_print(log_file,f"Basins with flowlines: {len(flowlines)}")
    log_and_print(log_file,f"Basins without flowlines: {len(basin_metrics) - len(flowlines)}")

    if len(flowlines) > 0:
        log_and_print(log_file,f"\nFlowline lengths:")
        log_and_print(log_file,f"  Min: {metrics_df[metrics_df['has_flowline']]['flowline_length_km'].min():.1f} km")
        log_and_print(log_file,f"  Max: {metrics_df[metrics_df['has_flowline']]['flowline_length_km'].max():.1f} km")
        log_and_print(log_file,f"  Mean: {metrics_df[metrics_df['has_flowline']]['flowline_length_km'].mean():.1f} km")
        log_and_print(log_file,f"  Median: {metrics_df[metrics_df['has_flowline']]['flowline_length_km'].median():.1f} km")

    log_and_print(log_file,f"\nBasin areas:")
    log_and_print(log_file,f"  Min: {metrics_df['basin_area_km2'].min():.1f} km²")
    log_and_print(log_file,f"  Max: {metrics_df['basin_area_km2'].max():.1f} km²")
    log_and_print(log_file,f"  Mean: {metrics_df['basin_area_km2'].mean():.1f} km²")

    log_and_print(log_file,f"\nBasin lengths:")
    log_and_print(log_file,f"  Min: {metrics_df['basin_length_km'].min():.1f} km")
    log_and_print(log_file,f"  Max: {metrics_df['basin_length_km'].max():.1f} km")
    log_and_print(log_file,f"  Mean: {metrics_df['basin_length_km'].mean():.1f} km")

    log_and_print(log_file,f"\nBasin widths:")
    log_and_print(log_file,f"  Min: {metrics_df['basin_width_km'].min():.1f} km")
    log_and_print(log_file,f"  Max: {metrics_df['basin_width_km'].max():.1f} km")
    log_and_print(log_file,f"  Mean: {metrics_df['basin_width_km'].mean():.1f} km")

    log_and_print(log_file,f"\n{'='*60}")
    log_and_print(log_file,f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_and_print(log_file,f"{'='*60}")

    print(f"\n{'='*60}")
    print("COMPLETE!")
    print(f"{'='*60}")
    print(f"Total time: {timedelta(seconds=int(total_time))}")
    print(f"Basins processed: {len(basin_metrics)}")
    print(f"Flowlines found: {len(flowlines)}")
    print(f"Results saved to: {output_file}")
    print(f"Metrics saved to: {output_csv}")
    if log_file is not None:
        print(f"Log saved to: {log_file}")
    print(f"{'='*60}")

    return flowlines_gdf, metrics_df

# ----------------------- #
# --------- Run --------- #
# ----------------------- #
if __name__ == "__main__":

    params_input_filename = {'vx file': '/path/to/data/MEaSUREs/Antarctica/measures_velocity_450_vx_v2.tif',
                             'vy file': '/path/to/data/MEaSUREs/Antarctica/measures_velocity_450_vy_v2.tif',
                             'basin file': '/path/to/data/Measures_Boundaries/Basins_Antarctica_v02.shp',
                             'mask file': '/path/to/data/BedMachine/Antarctica/bedmachinev03_mask.tif',
                             'grounding line file': '/path/to/data/Measures_Boundaries/GroundingLine_Antarctica_v02.gpkg'}

    params_velocity_processing = {'max hole size': 10,
                                  'vx fill file': None,
                                  'vy fill file': None}

    params_flowline_calculation = {'seed spacing': 500, # spacing of the seed points along the grounding line (m)
                                   'step size': 500, # tracing step (m)
                                   'max steps': 50000,
                                   'minimum velocity': 30, # velocity threshold (m/yr); the paper averages runs at 20, 30 and 50
                                   'basin boundary buffer': 500, # buffer on the basin boundary (m)
                                   'stuck check steps': 100, # a trace is stuck if, over this many steps,
                                   'stuck min progress steps': 10, # it covers less than this many step lengths
                                   'max nan steps': 5, # consecutive steps a trace may take across a velocity gap
                                   'basin length definition': 'maritan_rigon', # 'maritan_rigon' or 'classical', used for basin_length_km and the width
                                   # basins traced along the velocity ridge instead (the standard trace loses Shackleton's ~137 km trunk)
                                   'per basin overrides': {'Shackleton': {'trace mode': 'ridge',
                                                                          'subthreshold tolerance': 20, # steps the trace may take below the threshold
                                                                          'buffer': 500, # buffer on the basin boundary (m)
                                                                          'smooth window': 21, # Savitzky-Golay window (points)
                                                                          'endpoint clip': True, # clip a loop at the upstream end
                                                                          'endpoint clip max km': 25}}} # longest loop that is clipped (km)

    params_output = {'output dir': '/path/to/Clean_Code/AIS_Flowlines/',
                     'write log': False}

    Params = {'inputParams': params_input_filename,
              'velocityParams': params_velocity_processing,
              'flowlineParams': params_flowline_calculation,
              'outputParams': params_output}

    flowlines_gdf, metrics_df = main(Params)
