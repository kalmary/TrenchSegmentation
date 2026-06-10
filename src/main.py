import laspy
import numpy as np
from TrenchSegmenter import TrenchScore
from utils.plot_trench_score import plot_trench_score



def main():
    # Load the LAS file
    las_file = laspy.read("/Users/michalsiniarski/Documents/DATA/BRIK/GRAJEWO-TEST/ITWL_Grajewo20_mini_mod.laz")
    
    # Extract point cloud data
    points = np.vstack((las_file.x, las_file.y, las_file.z)).transpose()
    print(points.shape, flush=True)
    labels  = np.asanyarray(las_file.classification)

    TrenchScorer = TrenchScore(radius_list=[0.5, 2.], distance_limit=15.)
    scores = TrenchScorer.segment(points, labels)
    
    plot_trench_score(points, scores)


if __name__ == "__main__":
    main()
