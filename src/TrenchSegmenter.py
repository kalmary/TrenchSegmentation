from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from tqdm import tqdm


class TrenchScore:
    """
    Scores likely trench points in a classified point cloud.
    """

    def __init__(self,
                 distance_limit: float = 10.,
                 ground_label: int = 1,
                 rail_label: int = 0,
                 embankment_label: int = 10,
                 radius_list: Optional[list] = [0.25, 0.5],
                 score_points_per_pixel: float = 64.,
                 kernel_size: int = 32,
                 broad_score_cap: float = 2.,
                 verbose: bool = False):
        """
        Initialize trench scoring parameters.

        Args:
            distance_limit: Maximum distance from embankment used for candidate selection.
            ground_label: Classification label for ground points.
            rail_label: Classification label for rail points.
            embankment_label: Classification label for embankment points.
            radius_list: Neighborhood radii used for feature computation.
            score_points_per_pixel: Target average candidate points per score image pixel.
            kernel_size: Mean filter size in score image pixels.
            broad_score_cap: Maximum small-radius score allowed relative to broad-radius score.
            verbose: Whether to show progress bars for large point clouds.
        """
    
        self.distance_limit = distance_limit
        self.ground_label = ground_label
        self.rail_label = rail_label
        self.embankment_label = embankment_label
        self.radius_list = radius_list
        self.score_points_per_pixel = score_points_per_pixel
        self.kernel_size = kernel_size
        self.broad_score_cap = broad_score_cap
        self.verbose = verbose

    def _voxel_subsample_vectorized(self, xyz, voxel_size=0.10):
        if xyz.shape[0] == 0:
            return np.zeros(0, dtype=bool)

        keys     = np.floor(xyz / voxel_size).astype(np.int32)
        centers  = (keys + 0.5) * voxel_size
        dists_sq = np.sum((xyz - centers) ** 2, axis=1)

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

        mask = np.zeros(xyz.shape[0], dtype=bool)
        mask[chosen] = True
        return mask


    def _voxelGridFragmentation(self, 
                               data,
                               voxel_size: np.array = np.array([50., 50.]),
                               overlap_ratio: float = 0.0,
                               verbose: bool = False,
                               desc: Optional[str] = None,
                               position: Optional[int] = None):
    
        """
        Split a point cloud into overlapping XY voxel windows.

        Args:
            data: Input point cloud, shape (N, 3).
            voxel_size: XY size of each voxel window.
            overlap_ratio: Fractional overlap between neighboring windows.
            verbose: Whether to show a progress bar.
            desc: Progress bar label.
            position: Progress bar position.

        Yields:
            Boolean mask selecting points inside one voxel window.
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

            yield mask

    def _get_normals(
        self,
        points: np.ndarray,
        radius: Optional[float] = None,
        max_nn: int = 30,
    ) -> np.ndarray:
        """
        Estimate surface normals for point positions.

        Args:
            points: Point coordinates, shape (N, 3).
            radius: Search radius for normal estimation. If None, KNN search is used.
            max_nn: Maximum number of neighbors.

        Returns:
            Normal vectors, shape (N, 3).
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
    
    def _get_geometry_features(self, points: np.ndarray, radius: float) -> np.ndarray:
        """
        Compute local depth and slope features.

        Args:
            points: Point coordinates, shape (N, 3).
            radius: XY neighborhood radius.

        Returns:
            Tuple of arrays: relative depth and max local slope, each shape (N,).
        """
        if points.shape[0] == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        xy = points[:, :2]
        tree = cKDTree(xy, copy_data=False)
        z = points[:, 2]
        local_max_z = z.astype(np.float32, copy=True)
        local_max_slope = np.zeros(points.shape[0], dtype=np.float32)
        neighbor_pairs = tree.query_pairs(radius, output_type="ndarray")
        if neighbor_pairs.size > 0:
            left = neighbor_pairs[:, 0]
            right = neighbor_pairs[:, 1]
            np.maximum.at(local_max_z, left, z[right])
            np.maximum.at(local_max_z, right, z[left])

            dz = np.abs(z[left] - z[right])
            dxy = np.linalg.norm(xy[left] - xy[right], axis=1)
            valid = dxy > 0
            pair_slope = np.zeros(dz.shape[0], dtype=np.float32)
            pair_slope[valid] = dz[valid] / dxy[valid]
            np.maximum.at(local_max_slope, left, pair_slope)
            np.maximum.at(local_max_slope, right, pair_slope)

        relative_depth = np.maximum(local_max_z - z, 0.0)
        return relative_depth.astype(np.float32, copy=False), local_max_slope.astype(np.float32, copy=False)

    def _resample_scores_image(self, points: np.ndarray, scores: np.ndarray) -> np.ndarray:
        if points.shape[0] == 0:
            return scores.astype(np.float32, copy=False)

        xy_span = np.ptp(points[:, :2], axis=0)
        area = xy_span[0] * xy_span[1]
        if area <= 0 or self.score_points_per_pixel <= 0:
            return scores.astype(np.float32, copy=False)

        point_density = points.shape[0] / area
        image_resolution = np.sqrt(self.score_points_per_pixel / point_density)
        if image_resolution <= 0:
            return scores.astype(np.float32, copy=False)

        min_xy = points[:, :2].min(axis=0)
        max_xy = points[:, :2].max(axis=0)
        x_edges = np.arange(min_xy[0], max_xy[0] + image_resolution * 2, image_resolution)
        y_edges = np.arange(min_xy[1], max_xy[1] + image_resolution * 2, image_resolution)
        if x_edges.size < 2 or y_edges.size < 2:
            return scores.astype(np.float32, copy=False)

        x_bins = np.clip(np.searchsorted(x_edges, points[:, 0], side="right") - 1, 0, x_edges.size - 2)
        y_bins = np.clip(np.searchsorted(y_edges, points[:, 1], side="right") - 1, 0, y_edges.size - 2)

        score_sum, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=[x_edges, y_edges], weights=scores)
        score_count, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=[x_edges, y_edges])
        score_image = np.divide(
            score_sum,
            score_count,
            out=np.zeros_like(score_sum, dtype=np.float32),
            where=score_count > 0,
        )

        if self.kernel_size > 1:
            occupied = score_count > 0
            if np.any(occupied):
                _, nearest_indices = ndimage.distance_transform_edt(
                    ~occupied,
                    return_distances=True,
                    return_indices=True,
                )
                score_image = score_image[tuple(nearest_indices)]

            score_image = ndimage.uniform_filter(
                score_image,
                size=self.kernel_size,
                mode="nearest",
            )

        return score_image[x_bins, y_bins].astype(np.float32, copy=False)

    def _find_nearest_points(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Find candidate points near embankment.

        Args:
            points: Point coordinates, shape (N, 3).
            labels: Classification labels, shape (N,).

        Returns:
            Boolean mask for non-rail points within distance_limit of embankment.
        """
        nearest_points_mask = np.zeros(points.shape[0], dtype=bool)

        embankment_mask = labels == self.embankment_label
        candidate_indices = np.flatnonzero(labels != self.rail_label)
        if candidate_indices.size == 0:
            return nearest_points_mask

        embankment_points = points[embankment_mask]
        if embankment_points.shape[0] == 0:
            return nearest_points_mask

        tree = cKDTree(embankment_points[:, :2], copy_data=False)
        distances, _ = tree.query(
            points[candidate_indices, :2],
            k=1,
            distance_upper_bound=self.distance_limit,
            workers=-1,
        )

        nearest_points_mask[candidate_indices] = distances < self.distance_limit
        return nearest_points_mask
    

    def _find_trench_score(self, points: np.ndarray) -> np.ndarray:
        """
        Compute trench likelihood scores for candidate ground points.

        Main steps:
            1. For each configured radius, estimate normals.
            2. Compute relative depth and local slope features.
            3. Combine slope and normal tilt into one side-steepness signal.
            4. Combine depth and side-steepness into a trench score.
            5. Average scores across all radii.

        Args:
            points: Candidate point coordinates, shape (N, 3).

        Returns:
            Score array, shape (N,).
        """
        if points.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)

        scores_all = []
        for radius in self.radius_list:
            normals = self._get_normals(points, radius=radius, max_nn=128)
            relative_depth, slope_score = self._get_geometry_features(points, radius=radius)

            depth_score = relative_depth
            tilt_score = np.linalg.norm(normals[:, :2], axis=1)
            side_score = (slope_score + tilt_score) * 0.5
            
            scores_all.append(np.sqrt(depth_score * side_score))
        
        if len(scores_all) == 1:
            scores_all = scores_all[0].astype(np.float32, copy=False)
        else:
            detail_score = scores_all[0]
            broad_score = scores_all[-1]
            broad_cap = broad_score * self.broad_score_cap
            scores_all = np.minimum(detail_score, broad_cap).astype(np.float32, copy=False)

        return scores_all


    def _segment_small(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Score one point-cloud chunk without further fragmentation.

        Args:
            points: Chunk point coordinates, shape (N, 3).
            labels: Chunk classification labels, shape (N,).

        Returns:
            Score array for the chunk, shape (N,).
        """
        nearest_mask = self._find_nearest_points(points, labels)
        trench_candidate_mask = nearest_mask & (labels == self.ground_label)

        if trench_candidate_mask.sum() == 0:
            return np.zeros(points.shape[0], dtype=np.float32)
        
        scores_voxel = np.zeros(points.shape[0], dtype=np.float32)
        trench_candidate_points = points[trench_candidate_mask]
        scores = self._find_trench_score(trench_candidate_points)
        # scores = self._resample_scores_image(trench_candidate_points, scores)
        scores_voxel[trench_candidate_mask] = scores

        return scores_voxel


    def _segment_big(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Score a large point cloud by averaging overlapping voxel-window scores.

        Args:
            points: Point coordinates, shape (N, 3).
            labels: Classification labels, shape (N,).

        Returns:
            Score array, shape (N,).
        """
        scores_full = np.zeros((points.shape[0], 2), dtype=np.float32)

        for voxel_mask in self._voxelGridFragmentation(points, 
                                                       voxel_size=np.array([50., 50.]),
                                                       overlap_ratio=0.3,
                                                       verbose=True, desc="Scoring big point cloud",
                                                       position=0):
            if voxel_mask.sum() < 128:
                return np.zeros(points.shape[0], dtype=np.float32)
               
            scores = self._segment_small(points[voxel_mask], labels[voxel_mask])
            visited_mask = scores > 0
            voxel_indices = np.flatnonzero(voxel_mask)[visited_mask]
            scores_full[voxel_indices, 0] += scores[visited_mask]
            scores_full[voxel_indices, 1] += 1

        visited_mask = scores_full[:, 1] > 0
        scores_full[visited_mask, 0] = scores_full[visited_mask, 0] / scores_full[visited_mask, 1]
        scores_full = scores_full[:, 0]
        scores_full = scores_full.flatten()

        return scores_full

    def segment(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Segment likely trench points from a classified point cloud.

        Args:
            points: Original point coordinates, shape (N, 3).
            labels: Classification labels, shape (N,).

        Returns:
            Score array, shape (N,). Unprocessed classes receive -1.
        """
        
        points_org = points.copy()
        points[:, :2] = points[:, :2] - np.mean(points[:, :2], axis=0)
        points[:, 2] = points[:, 2] - np.min(points[:, 2], axis = 0)
        points = points.astype(np.float32)
        
        mask  = (labels == self.ground_label) | (labels == self.embankment_label) | (labels == self.rail_label)
        ground_embankment_points = points[mask]
        ground_embankment_labels = labels[mask]


        # no need to fragment till this point
        scoring_full = np.full(points.shape[0], -1, dtype=np.float32)

        if mask.sum() > 5e5:
            scoring = self._segment_big(ground_embankment_points, ground_embankment_labels)
        else:
            scoring = self._segment_small(ground_embankment_points, ground_embankment_labels)

        scoring_full[mask] = scoring

        return scoring_full
