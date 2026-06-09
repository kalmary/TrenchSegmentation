from typing import Optional

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm


class TrenchScore:
    def __init__(self,
                 distance_limit: float = 10.,
                 ground_label: int = 1,
                 rail_label: int = 0,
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
        self.rail_label = rail_label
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
    def _voxel_subsample(points, voxel_size=0.10):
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

    def _voxelGridFragmentation(self, 
                               data,
                               voxel_size: np.array = np.array([50., 50.]),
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

            yield mask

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

    def _find_nearest_points(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        get mask of points in distance < self.distance_limit to embankment

        """

        embankment_mask = labels == self.embankment_label
        embankment_points = points[embankment_mask]
        if embankment_points.shape[0] == 0:
            return np.zeros(points.shape[0], dtype=bool)

        tree = cKDTree(embankment_points)
        distances, _ = tree.query(points, k=1)

        nearest_points_mask = distances < self.distance_limit
        return nearest_points_mask
    
    def _find_trench_score(self, points: np.ndarray) -> np.ndarray:
        """
        get trench score for points. Score is a float between 0 and 1, where 1 means high probability of being a trench point.

        """
        if points.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)

        # depth_score = self._compute_depth_score(points)
        # slope_score = self._compute_slope_score(points)
        # normal_score = self._compute_normal_score(points)

        # score = (self.depth_weight * depth_score +
        #          self.slope_weight * slope_score +
        #          self.normal_weight * normal_score)

        # TODO add scoring

        return np.full(points.shape[0], 1., dtype=np.float32)
    
    def _segment_small(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        nearest_mask = self._find_nearest_points(points, labels)
        trench_candidate_mask = nearest_mask & (labels != self.embankment_label)

        if trench_candidate_mask.sum() == 0:
            return np.zeros(points.shape[0], dtype=np.float32)
        
        scores_voxel = np.zeros(points.shape[0], dtype=np.float32)
        scores = self._find_trench_score(points[trench_candidate_mask])
        scores_voxel[trench_candidate_mask] = scores

        return scores_voxel

    def _segment_big(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        scores_full = np.zeros((points.shape[0], 2), dtype=np.float32)

        for voxel_mask in self._voxelGridFragmentation(points, 
                                                       voxel_size=np.array([50., 50.]),
                                                       overlap_ratio=0.3,
                                                       verbose=True, desc="Scoring big point cloud",
                                                       position=0):            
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
