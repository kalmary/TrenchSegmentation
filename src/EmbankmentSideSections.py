from typing import Optional

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm


class EmbankmentSideSections:
    def __init__(
        self,
        distance_limit: float = 20.,
        ground_label: int = 1,
        rail_label: int = 0,
        embankment_label: int = 10,
        length: float = 20.,
        side_distance: float = 20.,
        verbose: bool = False,
    ):
        self.distance_limit = distance_limit
        self.ground_label = ground_label
        self.rail_label = rail_label
        self.embankment_label = embankment_label
        self.length = length
        self.side_distance = side_distance
        self.verbose = verbose

    def _filter_points(self, points: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        class_mask = (
            (labels == self.ground_label)
            | (labels == self.embankment_label)
            | (labels == self.rail_label)
        )
        points = points[class_mask]
        labels = labels[class_mask]
        indices = np.flatnonzero(class_mask)

        embankment_points = points[labels == self.embankment_label]
        if embankment_points.shape[0] == 0:
            return points[:0], labels[:0], indices[:0]

        tree = cKDTree(embankment_points[:, :2], copy_data=False)
        distances, _ = tree.query(
            points[:, :2],
            k=1,
            distance_upper_bound=self.distance_limit,
            workers=-1,
        )

        near_mask = distances < self.distance_limit
        return points[near_mask], labels[near_mask], indices[near_mask]

    def _get_embankment_axes(self, points: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        embankment_points = points[labels == self.embankment_label]
        if embankment_points.shape[0] < 2:
            raise ValueError("at least two embankment points are required")

        center = embankment_points[:, :2].mean(axis=0)
        xy = embankment_points[:, :2] - center
        covariance = np.cov(xy, rowvar=False)
        values, vectors = np.linalg.eigh(covariance)
        long_axis = vectors[:, np.argmax(values)]
        side_axis = np.array([long_axis[1], -long_axis[0]], dtype=np.float64)
        rotation_matrix = np.array(
            [
                [side_axis[0], side_axis[1], 0.],
                [long_axis[0], long_axis[1], 0.],
                [0., 0., 1.],
            ],
            dtype=np.float64,
        )

        return center, long_axis, side_axis, rotation_matrix

    def iter_sections(
        self,
        points: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        desc: Optional[str] = None,
        position: Optional[int] = None,
    ):
        if points.shape[0] == 0:
            return

        global_center, global_long_axis, _, _ = self._get_embankment_axes(points, labels)
        filtered_xy = points[:, :2] - global_center
        global_along = filtered_xy @ global_long_axis
        embankment_along = global_along[labels == self.embankment_label]
        start_min = embankment_along.min()
        start_max = embankment_along.max()
        starts = np.arange(start_min, start_max + self.length, self.length)
        margin = min(self.side_distance, self.length * 0.5)

        iterator = starts
        if self.verbose:
            iterator = tqdm(
                starts,
                total=len(starts),
                desc=desc,
                unit=" section",
                leave=False,
                position=position,
            )

        for start in iterator:
            stop = start + self.length
            embankment_mask = (
                (labels == self.embankment_label)
                & (global_along >= start)
                & (global_along <= stop)
            )
            if embankment_mask.sum() < 2:
                continue

            center, long_axis, side_axis, rotation_matrix = self._get_embankment_axes(
                points[embankment_mask],
                labels[embankment_mask],
            )
            xy = points[:, :2] - center
            along = xy @ long_axis
            side = xy @ side_axis
            section_mask = (
                (np.abs(along) <= self.length * 0.5 + margin)
                & (np.abs(side) <= self.side_distance)
            )
            if section_mask.sum() == 0:
                continue

            section_points = points[section_mask]
            origin = np.array([center[0], center[1], 0.], dtype=np.float64)
            section_points_rotated = (section_points - origin) @ rotation_matrix.T

            yield section_points_rotated, indices[section_mask]

    def segment(self, points: np.ndarray, labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        from utils.plot_cloud import plot_cloud

        points = np.asarray(points)
        labels = np.asarray(labels)
        labels_full = labels

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {points.shape}")
        if labels.ndim != 1:
            raise ValueError(f"labels must have shape (N,), got {labels.shape}")
        if len(labels) != len(points):
            raise ValueError(
                f"labels must have the same length as points: {len(labels)} != {len(points)}"
            )
        if self.length <= 0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.side_distance <= 0:
            raise ValueError(f"side_distance must be positive, got {self.side_distance}")
        if self.distance_limit <= 0:
            raise ValueError(f"distance_limit must be positive, got {self.distance_limit}")

        points, labels, indices = self._filter_points(points, labels)

        sections = []
        for section, section_indices in self.iter_sections(points, labels, indices):
            sections.append((section, section_indices))
            labels_section = labels_full[section_indices]
            plot_cloud(section, labels_section)

        return sections



def main():
    import laspy

    las_file = laspy.read("/Users/michalsiniarski/Documents/DATA/BRIK/GRAJEWO-TEST/14-32_mini_mod.laz")
    points = np.vstack((las_file.x, las_file.y, las_file.z)).transpose()
    labels = np.asarray(las_file.classification)

    sections = EmbankmentSideSections(
        length=20.,
        side_distance=20.,
        verbose=True,
    )
    sections.segment(points, labels)


if __name__ == "__main__":
    main()
