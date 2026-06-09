import sys
import time
import numpy as np
import pyvista as pv


DEFAULT_BUFFER_SIZE = 500_000


def _show_native(plotter: pv.Plotter) -> None:
    if sys.platform != "darwin":
        plotter.show()
        return

    closed = {"value": False}

    def mark_closed(*_):
        closed["value"] = True

    plotter.iren.interactor.AddObserver("ExitEvent", mark_closed)
    plotter.iren.interactor.AddObserver("DeleteEvent", mark_closed)

    plotter.show(interactive_update=True, auto_close=False)

    try:
        while not closed["value"]:
            plotter.update(stime=10, force_redraw=False)
            time.sleep(0.01)
    except KeyboardInterrupt:
        raise
    finally:
        plotter.close()


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.dtype == np.uint8:
        return scores.astype(np.float32) / 255.0

    return np.clip(scores.astype(np.float32), 0.0, 1.0)


def _add_score_buffer(
    plotter: pv.Plotter,
    points: np.ndarray,
    scores: np.ndarray,
    origin: np.ndarray,
    point_size: int,
    render_points_as_spheres: bool,
    clim: tuple[float, float],
    show_scalar_bar: bool,
) -> None:
    local_points = np.ascontiguousarray(points - origin, dtype=np.float32)
    cloud = pv.PolyData(local_points)
    cloud["trench_score"] = np.ascontiguousarray(scores, dtype=np.float32)

    plotter.add_mesh(
        cloud,
        scalars="trench_score",
        cmap="turbo",
        clim=clim,
        point_size=point_size,
        render_points_as_spheres=render_points_as_spheres,
        show_scalar_bar=show_scalar_bar,
        scalar_bar_args={"title": "Trench score"},
    )


def plot_trench_score(
    points: np.ndarray,
    scores: np.ndarray,
    buffer_size: int = DEFAULT_BUFFER_SIZE,
    point_size: int = 4,
    render_points_as_spheres: bool = False,
    verbose: bool = False,
) -> None:
    """
    Plot continuous trench scores on a point cloud.

    scores can be either float 0-1 or uint8 0-255.
    """
    points = np.asarray(points)
    scores = _normalize_scores(scores)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    if scores.ndim != 1:
        raise ValueError(f"scores must have shape (N,), got {scores.shape}")
    if len(scores) != len(points):
        raise ValueError(
            f"scores must have the same length as points: {len(scores)} != {len(points)}"
        )
    if buffer_size <= 0:
        raise ValueError(f"buffer_size must be positive, got {buffer_size}")

    origin = points.mean(axis=0)
    plotter = pv.Plotter(notebook=False, off_screen=False)

    if verbose:
        print(f"Plot origin subtracted before float32 conversion: {origin}")
        print(f"Displaying {len(points):,} scored points")

    for start in range(0, len(points), buffer_size):
        stop = min(start + buffer_size, len(points))
        if verbose and len(points) > buffer_size:
            print(f"Adding score buffer {start:,}-{stop:,} / {len(points):,}")

        _add_score_buffer(
            plotter,
            points[start:stop],
            scores[start:stop],
            origin,
            point_size,
            render_points_as_spheres,
            clim=(0.0, 1.0),
            show_scalar_bar=start == 0,
        )

    plotter.reset_camera()
    _show_native(plotter)
