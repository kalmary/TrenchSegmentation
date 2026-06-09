from typing import Optional

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm


class TrenchScore:
    def __init__(self,
                 distance_limit: float = 10.,
                 ground_label: int = 1,
                 embankment_label: int = 10,
                 inner_radius: float = 0.35,
                 rim_radius: float = 1.50,
                 normal_radii: tuple[float, ...] = (0.50, 1.50),
                 min_depth: float = 0.08,
                 max_depth: float = 0.60,
                 min_slope: float = 0.12,
                 max_slope: float = 0.75,
                 min_normal_tilt: float = 0.08,
                 max_normal_tilt: float = 0.45,
                 rim_quantile: float = 0.80,
                 slope_quantile: float = 0.85,
                 normal_quantile: float = 0.85,
                 depth_weight: float = 0.45,
                 slope_weight: float = 0.35,
                 normal_weight: float = 0.20):
        
        self.distance_limit = distance_limit
        self.ground_label = ground_label
        self.embankment_label = embankment_label
        self.inner_radius = inner_radius
        self.rim_radius = rim_radius
        self.normal_radii = normal_radii
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.min_slope = min_slope
        self.max_slope = max_slope
        self.min_normal_tilt = min_normal_tilt
        self.max_normal_tilt = max_normal_tilt
        self.rim_quantile = rim_quantile
        self.slope_quantile = slope_quantile
        self.normal_quantile = normal_quantile
        self.depth_weight = depth_weight
        self.slope_weight = slope_weight
        self.normal_weight = normal_weight

    @staticmethod
    def voxel_subsample(points, voxel_size=0.10):
        if points.shape[0] == 0:
            return np.zeros(0, dtype=bool)

        keys     = np.floor(points / voxel_size).astype(np.int32)
        centers  = (keys + 0.5) * voxel_size
        dists_sq = np.sum((points - centers) ** 2, axis=1)
    
        keys_min  = keys.min(axis=0)
        keys      = keys - keys_min
        key_range = keys.max(axis=0) + 1
    
        rx, ry, rz = int(key_range[0]), int(key_range[1]), int(key_range[2])
        assert (ry * rz * rx) < np.iinfo(np.int64).max, "key encoding overflow"
    
        key_enc = (keys[:, 0].astype(np.int64) * ry * rz +
                keys[:, 1].astype(np.int64) * rz +
                keys[:, 2].astype(np.int64))
        
        order      = np.lexsort((dists_sq, key_enc))
        key_sorted = key_enc[order]
        _, first   = np.unique(key_sorted, return_index=True)
        chosen     = order[first]
    
        mask = np.zeros(points.shape[0], dtype=bool)
        mask[chosen] = True
        return mask

    def voxelGridFragmentation(self, 
                               data,
                               voxel_size: np.array = np.array([50., 50.]),
                               num_points = 0,
                               overlap_ratio: float = 0.0,
                               verbose: bool = False,
                               desc: Optional[str] = None,
                               position: Optional[int] = None):
    
        """
        Voxel grid fragmentation of a point cloud.

        Args:
            data (np.ndarray): The input point cloud data.
            voxel_size (np.array): The size of each voxel.
            num_points (int): The number of points to sample in each voxel - if 0, returns all indices
            overlap_ratio (float): The overlap ratio between voxels.

        Yields:
            tuple: A tuple containing:
                - np.ndarray: The indices of the sampled points.
        
        """

        if data.shape[0] == 0:
            return

        min_xyz = data.min(axis=0)
        max_xyz = data.max(axis=0)
        stride = voxel_size * (1 - overlap_ratio)
        if np.any(stride <= 0):
            raise ValueError("voxel_size * (1 - overlap_ratio) must be positive")

        x_range = np.arange(min_xyz[0], max_xyz[0] + stride[0], stride[0])
        y_range = np.arange(min_xyz[1], max_xyz[1] + stride[1], stride[1])

        voxel_coords = [(x, y) for x in x_range for y in y_range]
        if verbose:
            pbar = tqdm(voxel_coords, total=len(voxel_coords), desc=desc, unit=" voxel", leave=False, position=position)
        else:
            pbar = voxel_coords
            

        # Precompute all voxel bounding boxes
        for (x, y) in pbar:
            lower = np.array([x, y])
            upper = lower + voxel_size

            mask = np.all((data[:, :2] >= lower) & (data[:, :2] <= upper), axis=1)
            if mask.sum() == 0:
                continue
            centroid = data[mask].mean(axis=0)

            yield mask, centroid

    def _get_normals(
        self,
        points: np.ndarray,
        radius: Optional[float] = None,
        max_nn: int = 30,
    ) -> np.ndarray:
        """
        get normals of points using open3d.

        radius controls the physical area used for normals. Smaller radii make
        small pits visible; larger radii smooth noise and highlight bigger forms.
        """
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if radius is None:
            search_param = o3d.geometry.KDTreeSearchParamKNN(knn=max_nn)
        else:
            search_param = o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius,
                max_nn=max_nn,
            )
        pcd.estimate_normals(search_param=search_param)
        normals = np.asarray(pcd.normals)

        return normals

    @staticmethod
    def _ramp(values: np.ndarray, low: float, high: float) -> np.ndarray:
        if high <= low:
            return (values >= low).astype(np.float32)

        scores = (values - low) / (high - low)
        return np.clip(scores, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _validate_quantile(value: float, name: str) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in range 0-1, got {value}")

    def _normal_tilt_scores(
        self,
        points: np.ndarray,
        rim_neighbors: list[list[int]],
    ) -> np.ndarray:
        if not self.normal_radii or self.normal_weight <= 0.0:
            return np.zeros(points.shape[0], dtype=np.float32)

        self._validate_quantile(self.normal_quantile, "normal_quantile")

        all_scores = []
        for radius in self.normal_radii:
            normals = self._get_normals(points, radius=radius)
            normal_tilt = 1.0 - np.abs(normals[:, 2])
            area_tilt = np.zeros(points.shape[0], dtype=np.float32)

            for point_idx, neighbor_idx in enumerate(rim_neighbors):
                if len(neighbor_idx) == 0:
                    continue
                area_tilt[point_idx] = np.quantile(
                    normal_tilt[neighbor_idx],
                    self.normal_quantile,
                )

            all_scores.append(
                self._ramp(
                    area_tilt,
                    self.min_normal_tilt,
                    self.max_normal_tilt,
                )
            )

        return np.max(np.vstack(all_scores), axis=0).astype(np.float32)


    def _find_trench_score(self, points: np.ndarray) -> np.ndarray:
        """
        args:
            points: (N, 3) array of point coordinates, filtered to ground + embankment points, dist < self.distance_limit

        returns:
            scores: (N,) array of trench scores, 0-1 float32
        """
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {points.shape}")
        if points.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        if self.inner_radius < 0.0:
            raise ValueError(f"inner_radius must be non-negative, got {self.inner_radius}")
        if self.rim_radius <= self.inner_radius:
            raise ValueError(
                f"rim_radius must be larger than inner_radius: "
                f"{self.rim_radius} <= {self.inner_radius}"
            )

        self._validate_quantile(self.rim_quantile, "rim_quantile")
        self._validate_quantile(self.slope_quantile, "slope_quantile")

        tree_2d = cKDTree(points[:, :2])
        candidate_neighbors = tree_2d.query_ball_point(points[:, :2], self.rim_radius)

        depth = np.zeros(points.shape[0], dtype=np.float32)
        slope = np.zeros(points.shape[0], dtype=np.float32)
        rim_neighbors = []

        for point_idx, neighbor_idx in enumerate(candidate_neighbors):
            neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
            horizontal_dist = np.linalg.norm(
                points[neighbor_idx, :2] - points[point_idx, :2],
                axis=1,
            )
            ring_mask = horizontal_dist > self.inner_radius
            ring_idx = neighbor_idx[ring_mask]
            ring_dist = horizontal_dist[ring_mask]
            rim_neighbors.append(ring_idx.tolist())

            if ring_idx.shape[0] == 0:
                continue

            dz = points[ring_idx, 2] - points[point_idx, 2]
            depth[point_idx] = max(
                np.quantile(points[ring_idx, 2], self.rim_quantile) - points[point_idx, 2],
                0.0,
            )

            rising_mask = dz > 0.0
            if np.any(rising_mask):
                slope[point_idx] = np.quantile(
                    dz[rising_mask] / np.maximum(ring_dist[rising_mask], 1e-6),
                    self.slope_quantile,
                )

        depth_score = self._ramp(depth, self.min_depth, self.max_depth)
        slope_score = self._ramp(slope, self.min_slope, self.max_slope)
        normal_score = self._normal_tilt_scores(points, rim_neighbors)

        weights = np.asarray(
            [self.depth_weight, self.slope_weight, self.normal_weight],
            dtype=np.float32,
        )
        if np.any(weights < 0.0) or weights.sum() <= 0.0:
            raise ValueError(
                "depth_weight, slope_weight and normal_weight must be non-negative "
                "and have a positive sum"
            )
        weights = weights / weights.sum()

        scores = (
            depth_score * weights[0]
            + slope_score * weights[1]
            + normal_score * weights[2]
        )
        return np.clip(scores, 0.0, 1.0).astype(np.float32)
    
    def _cast_score_to_uint8(self, scores: np.ndarray) -> np.ndarray:
        return np.clip(scores * 255.0, 0, 255).astype(np.uint8)

    def _find_nearest_points(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        get mask of points in distance < self.distance_limit to embankment

        """

        from utils.plot_cloud import plot_cloud
        plot_cloud(points, labels)

        embankment_mask = labels == self.embankment_label
        embankment_points = points[embankment_mask]
        if embankment_points.shape[0] == 0:
            return np.zeros(points.shape[0], dtype=bool)

        tree = cKDTree(embankment_points)
        distances, _ = tree.query(points, k=1)

        nearest_points_mask = distances < self.distance_limit
        return nearest_points_mask

    def segment(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        1. get mask + embankment
        2. mask trench points
        3. find nearest points to trench points
        4. score trench points: 0-1: float32
        5. cast score to uint8: 0-1 -> 0-255
        """
        points = points.copy()
        points[:, :2] = points[:, :2] - np.mean(points[:, :2], axis=0)
        points[:, 2] = points[:, 2] - np.min(points[:, 2], axis = 0)
        points = points.astype(np.float32)


        mask  = (labels == self.ground_label) | (labels == self.embankment_label)
        filtered_points = points[mask]
        filtered_labels = labels[mask]
        filtered_indices = np.flatnonzero(mask)
        print(f"Total points: {points.shape[0]}, filtered points: {filtered_points.shape[0]}")

        scoring = np.zeros(points.shape[0], dtype=np.float32)
        nearest_points_mask = self._find_nearest_points(filtered_points, filtered_labels)
        nearest_points = filtered_points[nearest_points_mask]
        print(f"Points near embankment: {nearest_points.shape[0]}")

        if nearest_points.shape[0] == 0:
            return np.zeros(points.shape[0], dtype=np.uint8)

        scoring[filtered_indices[nearest_points_mask]] = self._find_trench_score(nearest_points)
        print(np.max(scoring), np.mean(scoring), np.sum(scoring > 0.1))

        return self._cast_score_to_uint8(scoring)