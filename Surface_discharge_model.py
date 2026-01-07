# -*- coding: utf-8 -*-
"""
Created on Wed Jan  7 19:36:40 2026

@author: Matthias
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

import time

import matplotlib.pyplot as plt
from matplotlib import cm

from scipy.io import savemat
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def create_edge(matrix: NDArray, value: float | int | None = np.nan) -> NDArray:
    """
    Add a 1-cell-wide border ("edge") around a 2D array.

    The function returns a new array that is larger by 2 rows and 2 columns.
    The outermost cells are filled with `value`, and the original `matrix`
    is placed in the center.

    Parameters
    ----------
    matrix
        Input 2D array of shape (n, m). The content can be any numeric type.
    value
        Border value to use. Default is NaN.

        Notes on dtype:
        - If `value` is NaN (default), the output will be floating-point
          because NaN cannot be represented in integer arrays.
        - If you pass a finite integer value and `matrix` is integer, the
          output will typically remain integer.

    Returns
    -------
    NDArray
        Output array of shape (n+2, m+2) with a one-cell border.

    Raises
    ------
    ValueError
        If `matrix` is not 2D.

    Examples
    --------
    >>> import numpy as np
    >>> A = np.array([[1, 2],
    ...               [3, 4]])
    >>> create_edge(A)
    array([[nan, nan, nan, nan],
           [nan,  1.,  2., nan],
           [nan,  3.,  4., nan],
           [nan, nan, nan, nan]])
    >>> create_edge(A, value=0)
    array([[0, 0, 0, 0],
           [0, 1, 2, 0],
           [0, 3, 4, 0],
           [0, 0, 0, 0]])
    """
    # Convert to NumPy array (keeps existing ndarray unchanged; converts lists, etc.)
    arr = np.asarray(matrix)

    # Validate dimensionality: this utility is defined for 2D arrays only.
    if arr.ndim != 2:
        raise ValueError(f"`matrix` must be a 2D array, got arr.ndim={arr.ndim}.")

    n_rows, n_cols = arr.shape

    # Decide output dtype:
    # - If value is NaN -> float output (to represent NaN)
    # - Otherwise: use a dtype that can hold both arr and value safely
    if value is None:
        # Treat None as "use NaN" for the edge
        value_to_use = np.nan
    else:
        value_to_use = value

    if isinstance(value_to_use, float) and np.isnan(value_to_use):
        out_dtype = np.float64 if not np.issubdtype(arr.dtype, np.floating) else arr.dtype
    else:
        out_dtype = np.result_type(arr.dtype, np.asarray(value_to_use).dtype)

    # Create the enlarged array and fill it with the border value
    result = np.empty((n_rows + 2, n_cols + 2), dtype=out_dtype)
    result.fill(value_to_use)

    # Insert the original array into the center (leaving a 1-cell border)
    result[1:-1, 1:-1] = arr

    return result

def delete_edge(matrix):
    """
    Remove a 1-cell-wide border ("edge") from a 2D array.

    This function removes the outermost row and column on all sides of the
    input array. It is intended as the inverse operation of `create_edge`.

    Parameters
    ----------
    matrix
        Input 2D array of shape (n, m). The content can be any numeric type.

    Returns
    -------
    ndarray
        Output array of shape (n-2, m-2), containing only the interior of
        the original array.

    Raises
    ------
    ValueError
        If the input is not 2D or is smaller than 3×3 (cannot remove an edge).

    Examples
    --------
    >>> import numpy as np
    >>> A = np.array([[0, 0, 0, 0],
    ...               [0, 1, 2, 0],
    ...               [0, 3, 4, 0],
    ...               [0, 0, 0, 0]])
    >>> delete_edge(A)
    array([[1, 2],
           [3, 4]])
    """
    # Convert to NumPy array to ensure slicing works consistently
    arr = np.asarray(matrix)

    # Validate dimensionality
    if arr.ndim != 2:
        raise ValueError(f"`matrix` must be a 2D array, got arr.ndim={arr.ndim}.")

    # The array must be at least 3x3 to have an interior after removing edges
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(
            "Input array is too small to remove an edge; "
            "minimum shape is (3, 3)."
        )

    # Remove top, bottom, left, and right edges using slicing
    result = arr[1:-1, 1:-1]

    return result

def pit_removal(elevn):
    """
    Remove local minima ("pits") from a digital elevation model (DEM) by
    iteratively raising each pit cell to the mean elevation of its 8 neighbors.

    A cell is treated as a pit if `setup_DDIRN_D8(elevn)` returns 0 at that cell.
    Pits within a 2-cell margin of the boundary are intentionally ignored.

    The procedure repeats until no pits remain in the interior region
    (rows 2..-3 and cols 2..-3 in 0-based indexing).

    Parameters
    ----------
    elevn
        2D array-like of numeric elevations with shape (n, m).

    Returns
    -------
    ndarray
        2D array of elevations after pit removal. The output is floating-point
        because averaging neighbors generally produces non-integer values.

    Raises
    ------
    ValueError
        If `elevn` is not a 2D numeric array or is too small to have an interior
        beyond the 2-cell boundary margin.

    Notes
    -----
    - This is a simple pit-filling approach (mean-of-neighbors update), not a
      hydrologically rigorous depression-filling algorithm.
    - Convergence is guaranteed in practice for finite grids because pit cells
      are raised and the check is repeated, but runtime can increase if many
      pits interact.

    Requires
    --------
    setup_DDIRN_D8(elevn) must be defined in the same module and must return a
    2D array with the same shape as `elevn`, where 0 flags a pit cell.
    """
    # Convert input to a NumPy array for predictable indexing and math
    arr = np.asarray(elevn)

    # Basic validation: must be 2D and numeric
    if arr.ndim != 2:
        raise ValueError(f"`elevn` must be a 2D array, got arr.ndim={arr.ndim}.")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError("`elevn` must contain numeric elevation values.")

    n_rows, n_cols = arr.shape

    # Because we ignore a 2-cell boundary on all sides, the smallest usable
    # grid must have at least 5 rows and 5 columns to leave any interior cells.
    if n_rows < 5 or n_cols < 5:
        raise ValueError(
            "Input array is too small for pit removal with a 2-cell boundary margin; "
            "minimum shape is (5, 5)."
        )

    # Work in floating point to accommodate mean updates reliably
    elev = arr.astype(float, copy=True)

    # Compute initial flow-direction / pit indicator grid.
    # Convention: DDIRN == 0 indicates a local minimum (pit).
    ddirn = setup_DDIRN_D8(elev)

    # Helper slice for the "active" interior region (ignore 2-cell boundary)
    interior = (slice(2, -2), slice(2, -2))

    # Continue until there are no pit cells in the interior region.
    # `np.any` is used to avoid creating large temporary arrays via sum.
    while np.any(ddirn[interior] == 0):
        # Start this iteration from the current elevation field
        elev_modified = elev.copy()

        # Loop over the interior region only: indices 2..n-3 (inclusive)
        # in 0-based indexing.
        for i in range(2, n_rows - 2):
            for j in range(2, n_cols - 2):
                # If this cell is a pit, replace it by the mean of its 8 neighbors
                if ddirn[i, j] == 0:
                    # Neighbors in clockwise order starting at north (i-1, j)
                    neighbors = np.array(
                        [
                            elev[i - 1, j],     # N
                            elev[i - 1, j + 1], # NE
                            elev[i, j + 1],     # E
                            elev[i + 1, j + 1], # SE
                            elev[i + 1, j],     # S
                            elev[i + 1, j - 1], # SW
                            elev[i, j - 1],     # W
                            elev[i - 1, j - 1], # NW
                        ],
                        dtype=float,
                    )

                    elev_modified[i, j] = neighbors.mean()

        # Update the working elevation field
        elev = elev_modified

        # Recompute pit indicators based on the updated elevations
        ddirn = setup_DDIRN_D8(elev)

    return elev

def setup_DDIRN_D8(elevn):
    """
    Compute the D8 flow direction toward the lowest neighboring cell for each
    element in a 2D elevation grid.

    For every interior cell, the function compares the elevation of the
    eight surrounding neighbors (N, NE, E, SE, S, SW, W, NW). If at least one
    neighbor is lower than the current cell, the direction toward the lowest
    neighbor is stored as an integer code. If all neighbors are higher, the
    cell is flagged as a local minimum.

    Direction codes:
        0 : all neighbors are higher (local minimum)
        1 : north
        2 : northeast
        3 : east
        4 : southeast
        5 : south
        6 : southwest
        7 : west
        8 : northwest

    Diagonal neighbors are distance-corrected by dividing the elevation
    difference by sqrt(2), reflecting their larger spatial separation.

    Boundary cells (outermost row and column) are left as 0.

    Parameters
    ----------
    elevn
        2D array-like of numeric elevations with shape (n, m).

    Returns
    -------
    ndarray
        2D integer array of shape (n, m) containing direction codes as defined
        above.

    Raises
    ------
    ValueError
        If `elevn` is not a 2D numeric array.

    Notes
    -----
    - This implementation follows a simple D8-style neighbor comparison.
    - No flow accumulation or routing is performed; only the direction toward
      the steepest descent is identified.
    """
    # Convert input to a NumPy array for consistent indexing
    arr = np.asarray(elevn)

    # Basic validation
    if arr.ndim != 2:
        raise ValueError(f"`elevn` must be a 2D array, got arr.ndim={arr.ndim}.")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError("`elevn` must contain numeric elevation values.")

    n_rows, n_cols = arr.shape

    # Initialize direction array with zeros (local minimum / undefined)
    direction = np.zeros((n_rows, n_cols), dtype=int)

    # Precompute diagonal distance correction factor
    diag_factor = np.sqrt(2.0)

    # Loop over interior cells only (exclude boundary)
    for i in range(1, n_rows - 1):
        for j in range(1, n_cols - 1):
            # Elevation differences to the 8 neighbors, ordered clockwise
            # starting from north
            diffs = np.array(
                [
                    arr[i - 1, j],     # N
                    arr[i - 1, j + 1], # NE
                    arr[i, j + 1],     # E
                    arr[i + 1, j + 1], # SE
                    arr[i + 1, j],     # S
                    arr[i + 1, j - 1], # SW
                    arr[i, j - 1],     # W
                    arr[i - 1, j - 1], # NW
                ],
                dtype=float,
            ) - arr[i, j]

            # Apply distance correction to diagonal neighbors
            diffs[1::2] /= diag_factor  # indices 1, 3, 5, 7

            # Identify the lowest (most negative) neighbor difference
            lowest = diffs.min()
            pos_lowest = diffs.argmin()  # index 0..7

            # Assign direction only if a neighbor is lower than the current cell
            if lowest < 0.0:
                # +1 because direction codes are 1..8
                direction[i, j] = pos_lowest + 1

    return direction

def setup_DDIRN_Dinf(elevn, dx=10.0, dy=10.0):
    """
    Compute a D-infinity-style flow direction for each cell in a 2D elevation grid.

    The direction is returned in **degrees**, measured from the **east** direction
    (0° = east) and rotating **counter-clockwise**:
        0°   = east
        90°  = north
        180° = west
        270° = south

    For each interior cell, the method evaluates potential downslope directions
    over eight triangular facets formed by the cell center, a cardinal neighbor
    and a diagonal neighbor. For each facet, it computes:
      - a local angle within the facet
      - a downslope magnitude (slope proxy) for that facet

    The facet with the maximum positive downslope magnitude is selected, and a
    continuous direction angle is assigned. Cells without a valid continuous
    direction (or certain interior cases) fall back to a discrete neighbor-based
    direction and then convert that discrete code into an angle.

    Boundary cells are set to NaN.

    Parameters
    ----------
    elevn
        2D array-like of numeric elevations (shape: n x m).
    dx
        Grid spacing in x-direction (east-west). Must be numeric and > 0.
    dy
        Grid spacing in y-direction (north-south). Must be numeric and > 0.

    Returns
    -------
    ndarray
        2D float array (shape: n x m) of flow directions in degrees.
        Boundary cells are NaN. Cells with no downslope direction may remain NaN.

    Raises
    ------
    ValueError
        If `elevn` is not 2D numeric, or if dx/dy are not positive.

    Notes
    -----
    - The output angle is designed to be continuous where possible.
    - A fallback step assigns directions to some remaining interior cells using
      a discrete neighbor selection and then converts that to an angle.
    - This implementation mirrors the control flow and corner-case handling of
      the provided algorithm (e.g., clamping angles to the facet limits and the
      special-case handling when both component slopes are negative).
    """
    arr = np.asarray(elevn)

    if arr.ndim != 2:
        raise ValueError(f"`elevn` must be a 2D array, got arr.ndim={arr.ndim}.")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError("`elevn` must contain numeric elevation values.")

    dx = float(dx)
    dy = float(dy)
    if dx <= 0 or dy <= 0:
        raise ValueError("`dx` and `dy` must be positive numbers.")

    n_rows, n_cols = arr.shape

    # Initialize directions as NaN everywhere (including boundaries)
    direction = np.full((n_rows, n_cols), np.nan, dtype=float)

    # Precompute constants and reusable buffers
    atan_dy_dx = np.arctan(dy / dx)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    diag_dist = np.sqrt(dx * dx + dy * dy)

    # These arrays encode how each facet's local angle maps to an absolute angle.
    # The final angle is: a_f[k] * r[k] + a_c[k] * (pi/2)
    a_c = np.array([0, 1, 1, 2, 2, 3, 3, 4], dtype=float)
    a_f = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=float)

    # Buffers for per-cell facet computations
    r = np.zeros(8, dtype=float)
    s = np.zeros(8, dtype=float)

    # Iterate over interior cells only (exclude outermost boundary)
    for i in range(1, n_rows - 1):
        for j in range(1, n_cols - 1):
            e0 = float(arr[i, j])

            # "Non-diagonal" neighbor elevations used per facet (8 entries).
            # Ordering here is specific to the facet construction used below.
            e1 = np.array(
                [
                    arr[i, j + 1],  # E
                    arr[i - 1, j],  # N
                    arr[i - 1, j],  # N (repeated)
                    arr[i, j - 1],  # W
                    arr[i, j - 1],  # W (repeated)
                    arr[i + 1, j],  # S
                    arr[i + 1, j],  # S (repeated)
                    arr[i, j + 1],  # E (repeated)
                ],
                dtype=float,
            )

            # Diagonal neighbor elevations per facet (8 entries).
            e2 = np.array(
                [
                    arr[i - 1, j + 1],  # NE
                    arr[i - 1, j + 1],  # NE (repeated)
                    arr[i - 1, j - 1],  # NW
                    arr[i - 1, j - 1],  # NW (repeated)
                    arr[i + 1, j - 1],  # SW
                    arr[i + 1, j - 1],  # SW (repeated)
                    arr[i + 1, j + 1],  # SE
                    arr[i + 1, j + 1],  # SE (repeated)
                ],
                dtype=float,
            )

            # Evaluate each of the 8 facets around the cell
            for k in range(8):
                # Component slopes along the two legs of the facet triangle
                # s1: from center to cardinal neighbor (distance dx)
                # s2: from cardinal neighbor to diagonal neighbor (distance dy)
                s1 = (e0 - e1[k]) / dx
                s2 = (e1[k] - e2[k]) / dy

                # Local angle within the facet
                # (If s1 is 0, s2/s1 is infinite; arctan handles inf -> pi/2)
                r_k = np.arctan(s2 / s1) if s1 != 0 else (np.pi / 2 if s2 > 0 else -np.pi / 2)
                s_k = np.sqrt(s1 * s1 + s2 * s2)

                # Clamp to the facet's angular bounds; adjust slope magnitude consistently
                if r_k < 0:
                    r_k = 0.0
                    s_k = s1
                elif r_k > atan_dy_dx:
                    r_k = atan_dy_dx
                    s_k = (e0 - e2[k]) / diag_dist

                # Special case: if both component slopes are negative, enforce
                # a clearly "not downslope" marker (matches the original logic)
                if (s1 < 0) and (s2 < 0):
                    s_k = -1.0

                r[k] = r_k
                s[k] = s_k

            # Choose the facet with maximum downslope magnitude (positive means downslope)
            pos_highest = int(np.argmax(s))
            highest = float(s[pos_highest])

            # Assign continuous direction (in radians) if there is a valid downslope facet
            if highest > 0.0:
                theta = a_f[pos_highest] * r[pos_highest] + a_c[pos_highest] * (np.pi / 2.0)
                direction[i, j] = theta

            # Fallback: for cells still without direction and not too close to boundary,
            # estimate direction via lowest neighbor and convert to an angle.
            if (2 <= i <= n_rows - 3) and (2 <= j <= n_cols - 3) and np.isnan(direction[i, j]):
                # Neighbor differences in clockwise order starting at east:
                # [E, NE, N, NW, W, SW, S, SE]
                diffs = np.array(
                    [
                        arr[i, j + 1],     # E
                        arr[i - 1, j + 1], # NE
                        arr[i - 1, j],     # N
                        arr[i - 1, j - 1], # NW
                        arr[i, j - 1],     # W
                        arr[i + 1, j - 1], # SW
                        arr[i + 1, j],     # S
                        arr[i + 1, j + 1], # SE
                    ],
                    dtype=float,
                ) - e0

                # Distance correction for diagonal steps
                diffs[1::2] *= inv_sqrt2

                lowest = float(diffs.min())
                pos_lowest = int(diffs.argmin())  # 0..7

                if lowest < 0.0:
                    # Convert discrete neighbor index (1..8) into an angle.
                    # The mapping here is: angle = (pos+1)/4 * pi
                    # which yields {45°, 90°, ..., 360°} in steps of 45°.
                    direction[i, j] = ((pos_lowest + 1) / 4.0) * np.pi

    # Convert radians to degrees for final output
    direction = direction / (2.0 * np.pi) * 360.0
    return direction

def solve_system_Dinf(ddirn_deg, recharge=1.0):
    """
    Solve a spatial grid of flowing liquid using a finite-volume style balance
    with a D-infinity flow-direction field.

    The unknowns are the (relative) amounts of liquid passing through each
    interior cell. A linear system is assembled such that each cell's balance
    includes:
      - a diagonal contribution of +1 for the cell itself
      - negative contributions from neighboring cells whose flow direction
        routes discharge into the current cell (with linear weights)

    Parameters
    ----------
    ddirn_deg : array-like
        2D array (n_rows, n_cols) of flow directions in degrees.
        Angle convention:
          - 0° points east
          - angles increase counter-clockwise
        Boundary cells can be NaN.
    recharge : float, optional
        Uniform recharge value added to every interior cell (right-hand side).

    Returns
    -------
    ndarray
        2D array (n_rows, n_cols) with solved flow values in the interior and
        zeros on the boundary.

    Raises
    ------
    ValueError
        If `ddirn_deg` is not 2D or not numeric.

    Requires
    --------
    This function expects the following imports to exist once in your module:
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve
    """
    arr = np.asarray(ddirn_deg)

    if arr.ndim != 2:
        raise ValueError(f"`ddirn_deg` must be a 2D array, got arr.ndim={arr.ndim}.")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError("`ddirn_deg` must contain numeric values (degrees).")

    n_rows, n_cols = arr.shape

    # Number the interior cells (exclude the outermost boundary)
    # Use 1..n indexing in `grid_id` for a direct, readable mapping.
    grid_id = np.zeros((n_rows, n_cols), dtype=int)

    # Also store the inverse mapping id -> (i, j) to avoid costly searches later.
    # Index 0 is unused so that ids align with 1..n.
    n_unknowns = (n_rows - 2) * (n_cols - 2)
    id_to_i = np.empty(n_unknowns + 1, dtype=int)
    id_to_j = np.empty(n_unknowns + 1, dtype=int)

    counter = 1
    for i in range(1, n_rows - 1):
        for j in range(1, n_cols - 1):
            grid_id[i, j] = counter
            id_to_i[counter] = i
            id_to_j[counter] = j
            counter += 1

    # Right-hand side: uniform recharge for each unknown (interior cell)
    r = np.full(n_unknowns, float(recharge), dtype=float)

    # Normalize directions to [0, 360) once (NaNs remain NaN)
    ddirn = np.mod(arr, 360.0)

    # We assemble a sparse matrix B in COO form using row/col/value lists.
    rows = []
    cols = []
    vals = []

    # Neighbor order used throughout (starting at WEST, then clockwise):
    # 1  : W    (i,   j-1)
    # 2  : SW   (i+1, j-1)
    # 3  : S    (i+1, j)
    # 4  : SE   (i+1, j+1)
    # 5  : E    (i,   j+1)
    # 6  : NE   (i-1, j+1)
    # 7  : N    (i-1, j)
    # 8  : NW   (i-1, j-1)
    #
    # For each interior cell x (row in B), we:
    #   - put +1 on the diagonal (x, x)
    #   - check each neighbor k: if neighbor's direction points into current cell,
    #     add a negative weight to (x, neighbor_id)
    #
    # Angles are evaluated in 45° sectors with linear interpolation within the sector.
    for x in range(1, n_unknowns + 1):
        i = id_to_i[x]
        j = id_to_j[x]

        # Convert 1-based cell id to 0-based system index
        row_idx = x - 1

        # Diagonal contribution
        rows.append(row_idx)
        cols.append(row_idx)
        vals.append(1.0)

        # Gather neighbor directions and neighbor ids in the specified order
        neighbours_dir = np.array(
            [
                ddirn[i, j - 1],     # W
                ddirn[i + 1, j - 1], # SW
                ddirn[i + 1, j],     # S
                ddirn[i + 1, j + 1], # SE
                ddirn[i, j + 1],     # E
                ddirn[i - 1, j + 1], # NE
                ddirn[i - 1, j],     # N
                ddirn[i - 1, j - 1], # NW
            ],
            dtype=float,
        )

        neighbours = np.array(
            [
                grid_id[i, j - 1],
                grid_id[i + 1, j - 1],
                grid_id[i + 1, j],
                grid_id[i + 1, j + 1],
                grid_id[i, j + 1],
                grid_id[i - 1, j + 1],
                grid_id[i - 1, j],
                grid_id[i - 1, j - 1],
            ],
            dtype=int,
        )

        # Sector boundary angles (degrees). This triplet slides by +45° each neighbor.
        angles = np.array([315.0, 0.0, 45.0], dtype=float)

        # --- Special handling for the first neighbor (wrap-around at 360/0) ---
        nd = neighbours_dir[0]
        nb_id = neighbours[0]
        if nb_id != 0 and np.isfinite(nd):
            if nd > angles[0]:
                # In (315, 360): weight increases from 0 to 1
                weight = -((nd - angles[0]) / 45.0)
                rows.append(row_idx)
                cols.append(nb_id - 1)
                vals.append(weight)
            elif (nd >= angles[1]) and (nd < angles[2]):
                # In [0, 45): weight decreases from 1 to 0
                weight = -(1.0 - (nd - angles[1]) / 45.0)
                rows.append(row_idx)
                cols.append(nb_id - 1)
                vals.append(weight)

        angles = np.mod(angles + 45.0, 360.0)

        # --- Neighbors 2..7 (no wrap-around special case needed) ---
        for k in range(1, 7):
            nd = neighbours_dir[k]
            nb_id = neighbours[k]
            if nb_id == 0 or not np.isfinite(nd):
                angles = np.mod(angles + 45.0, 360.0)
                continue

            if (nd > angles[0]) and (nd <= angles[1]):
                # In (angles[0], angles[1]]: weight increases 0..1
                weight = -((nd - angles[0]) / 45.0)
                rows.append(row_idx)
                cols.append(nb_id - 1)
                vals.append(weight)
            elif (nd > angles[1]) and (nd < angles[2]):
                # In (angles[1], angles[2]): weight decreases 1..0
                weight = -(1.0 - (nd - angles[1]) / 45.0)
                rows.append(row_idx)
                cols.append(nb_id - 1)
                vals.append(weight)

            angles = np.mod(angles + 45.0, 360.0)

        # --- Special handling for the last neighbor (wrap-around at 360/0) ---
        nd = neighbours_dir[7]
        nb_id = neighbours[7]
        if nb_id != 0 and np.isfinite(nd):
            if (nd > angles[0]) and (nd <= angles[1]):
                weight = -((nd - angles[0]) / 45.0)
                rows.append(row_idx)
                cols.append(nb_id - 1)
                vals.append(weight)
            elif nd >= angles[1]:
                # In [angles[1], 360): decreasing branch across the wrap
                weight = -(1.0 - (nd - angles[1]) / 45.0)
                rows.append(row_idx)
                cols.append(nb_id - 1)
                vals.append(weight)

    # Assemble sparse matrix and solve the linear system
    B = coo_matrix((vals, (rows, cols)), shape=(n_unknowns, n_unknowns)).tocsr()
    h = spsolve(B, r)  # solution vector of length n_unknowns

    # Reshape solution back into a grid (zeros on the boundary)
    grid_solved = np.zeros((n_rows, n_cols), dtype=float)
    counter = 0
    for i in range(1, n_rows - 1):
        for j in range(1, n_cols - 1):
            grid_solved[i, j] = h[counter]
            counter += 1

    return grid_solved

def accumulate_flow_D8(ddirn_code, recharge=1.0):
    """
    Compute D8 flow accumulation (total recharge passing through each cell).

    Parameters
    ----------
    ddirn_code : ndarray
        2D integer array with direction codes:
            0: local minimum / no downslope
            1: north
            2: northeast
            3: east
            4: southeast
            5: south
            6: southwest
            7: west
            8: northwest
        Boundary can be 0.
    recharge : float or ndarray
        Scalar recharge or 2D recharge field matching ddirn_code.

    Returns
    -------
    ndarray
        2D float array of accumulated flow (includes the cell's own recharge).
    """
    ddirn = np.asarray(ddirn_code)
    if ddirn.ndim != 2:
        raise ValueError("ddirn_code must be 2D")

    n_rows, n_cols = ddirn.shape

    # Recharge field
    if np.isscalar(recharge):
        acc = np.full((n_rows, n_cols), float(recharge), dtype=float)
    else:
        r = np.asarray(recharge, dtype=float)
        if r.shape != ddirn.shape:
            raise ValueError("recharge must be scalar or same shape as ddirn_code")
        acc = r.copy()

    # D8 offsets by code (row increases downward)
    offsets = {
        1: (-1, 0),   # N
        2: (-1, 1),   # NE
        3: (0, 1),    # E
        4: (1, 1),    # SE
        5: (1, 0),    # S
        6: (1, -1),   # SW
        7: (0, -1),   # W
        8: (-1, -1),  # NW
    }

    # Build indegree (number of upstream donors) for topological processing
    indeg = np.zeros((n_rows, n_cols), dtype=int)

    # For every cell, increment indegree of its receiver
    for i in range(1, n_rows - 1):
        for j in range(1, n_cols - 1):
            code = int(ddirn[i, j])
            if code in offsets:
                di, dj = offsets[code]
                ri, rj = i + di, j + dj
                # Ignore receivers outside interior (treat as outlet)
                if 0 < ri < n_rows - 1 and 0 < rj < n_cols - 1:
                    indeg[ri, rj] += 1

    # Initialize queue with "sources" (cells that receive from nobody)
    # Restrict to interior cells
    queue = [(i, j) for i in range(1, n_rows - 1) for j in range(1, n_cols - 1) if indeg[i, j] == 0]

    # Process cells upstream -> downstream
    head = 0
    while head < len(queue):
        i, j = queue[head]
        head += 1

        code = int(ddirn[i, j])
        if code in offsets:
            di, dj = offsets[code]
            ri, rj = i + di, j + dj

            # Pass accumulated flow to receiver if it is inside the interior.
            if 0 < ri < n_rows - 1 and 0 < rj < n_cols - 1:
                acc[ri, rj] += acc[i, j]
                indeg[ri, rj] -= 1
                if indeg[ri, rj] == 0:
                    queue.append((ri, rj))

    return acc

def main():
    """
    Main workflow:
    - Load DEM from topodata.npz
    - Add NaN edge + pit removal
    - Compute D8 directions + D8 accumulation
    - Remove edge again
    - Save results
    - Plot:
        (1) 3D elevation surface (optional coloring by log10(accumulation))
        (2) 2D elevation background with D8 receiver links drawn for high-flow cells
            (this is the robust "continuous" network visualization)
    """
    t0 = time.perf_counter()

    dx = 10.0  # grid spacing in x direction (not used by D8, but kept for consistency)
    dy = 10.0  # grid spacing in y direction (not used by D8, but kept for consistency)
    recharge = 1.0

    # -----------------------------
    # Load topography
    # -----------------------------
    topo = np.load("topodata.npz")
    Z = topo["Z"]
    elevn = np.asarray(Z, dtype=float)

    # -----------------------------
    # Pre-processing
    # -----------------------------
    elevn = create_edge(elevn)   # add NaN boundary
    elevn = pit_removal(elevn)   # remove pits (ignoring a 2-cell margin)

    # -----------------------------
    # Flow direction + accumulation
    # -----------------------------
    ddirn = setup_DDIRN_D8(elevn)                 # D8 codes (0..8)
    grid_solved = accumulate_flow_D8(ddirn, recharge)

    # Diagnostics: remaining interior pits/sinks after pit removal
    pits = int(np.sum(ddirn[2:-2, 2:-2] == 0))
    print("Interior local minima (should be ~0 after pit removal):", pits)

    # Save with edge (debug)
    np.savez("grid_solved_with_edge.npz", grid_solved=grid_solved, ddirn=ddirn, elevn=elevn)

    # -----------------------------
    # Remove artificial edge
    # -----------------------------
    grid_solved = delete_edge(grid_solved)
    elevn = delete_edge(elevn)
    ddirn = delete_edge(ddirn)

    # Save final arrays (edge removed)
    np.savez("grid_solved.npz", grid_solved=grid_solved, elevn=elevn, ddirn=ddirn)

    # -----------------------------
    # Plotting coordinates
    # -----------------------------
    r, c = grid_solved.shape
    Xp, Yp = np.meshgrid(np.arange(1, c + 1), np.arange(1, r + 1))
   
    # -----------------------------
    # Figure 2: receiver-link network overlay (robust continuous visualization)
    # -----------------------------
    def d8_receiver_indices(ddirn_code_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Return receiver indices (ri, rj) for each cell, or (-1, -1) if no receiver.

        Direction codes:
            0: none / local minimum
            1: N, 2: NE, 3: E, 4: SE, 5: S, 6: SW, 7: W, 8: NW

        Note: array indices are (row=i, col=j) with row increasing downward.
        """
        d = np.asarray(ddirn_code_2d)
        rr, cc = d.shape
        ri = np.full((rr, cc), -1, dtype=int)
        rj = np.full((rr, cc), -1, dtype=int)

        offsets = {
            1: (-1, 0),   # N
            2: (-1, 1),   # NE
            3: (0, 1),    # E
            4: (1, 1),    # SE
            5: (1, 0),    # S
            6: (1, -1),   # SW
            7: (0, -1),   # W
            8: (-1, -1),  # NW
        }

        for i in range(rr):
            for j in range(cc):
                code = int(d[i, j])
                if code in offsets:
                    di, dj = offsets[code]
                    ii, jj = i + di, j + dj
                    # allow receivers anywhere inside the grid (exclude out-of-bounds)
                    if 0 <= ii < rr and 0 <= jj < cc:
                        ri[i, j] = ii
                        rj[i, j] = jj
        return ri, rj

    ri, rj = d8_receiver_indices(ddirn)

    # Use a percentile threshold so you don't have to guess an absolute number.
    # Start with top 1% and adjust to taste (e.g., 99.5 for fewer lines).
    thr = float(np.nanpercentile(grid_solved, 99.0))
    mask = np.isfinite(grid_solved) & (grid_solved >= thr)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.imshow(elevn, origin="upper", cmap="gray")
    ax2.set_title(f"D8 flow network (receiver links), threshold = {thr:.2f} (99th percentile)")
    ax2.set_xlabel("X-direction [-]")
    ax2.set_ylabel("Y-direction [-]")

    # Draw links as line segments from cell center to receiver center
    # (Plotting in 2D avoids 3D masking artifacts and makes connectivity obvious.)
    for i in range(r):
        for j in range(c):
            if not mask[i, j]:
                continue
            ii, jj = ri[i, j], rj[i, j]
            if ii < 0 or jj < 0:
                continue
            ax2.plot([j, jj], [i, ii], linewidth=0.6)

    plt.tight_layout()

    # -----------------------------
    # Done
    # -----------------------------
    t1 = time.perf_counter()
    print(f"Runtime: {t1 - t0:.2f} s")
    plt.show()



if __name__ == "__main__":
    main()
