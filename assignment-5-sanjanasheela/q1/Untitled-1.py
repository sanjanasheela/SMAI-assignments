# %%
import os
import cv2
import math
import numpy as np
from datetime import datetime
from collections import namedtuple
import matplotlib.pyplot as plt

# %%
def username():
     plt.text(0.95, 0.95, "sanjana.sheela",ha='right', va='top',transform=plt.gca().transAxes ,fontsize =10, color='gray', alpha =0.7)

# %% [markdown]
# ### 1.1 Image Pre-Processing

# %%
bg = cv2.imread("Q1-20251110T095734Z-1-001/Q1/back.jpg")
test = cv2.imread("Q1-20251110T095734Z-1-001/Q1/Full.jpg")
h,w = bg.shape[:2]
test = cv2.resize(test,(w,h))

# %% [markdown]
# feature extraction 

# %%
features_bg = bg.reshape(-1,3)
features_test = test.reshape(-1,3)

# %% [markdown]
# ### 1.2 Custom KDE Implementation

# %%

class CustomKDE:
    def __init__(self, kernel='gaussian', bandwidth=1.0, sample_size=5000):
        self.kernel = kernel
        self.bandwidth = float(bandwidth)
        self.sample_size = int(sample_size)
        self.data = None
        self.d = None

    def fit(self, data):
        data = np.asarray(data, dtype=np.float64)
        n = len(data)
        if n > self.sample_size:
            idx = np.random.choice(n, self.sample_size, replace=False)
            self.data = data[idx]
        else:
            self.data = data.copy()
        self.d = self.data.shape[1]

    def _kernel_vals_from_norm(self, r):
        if self.kernel == 'gaussian':
            coef = (2 * math.pi) ** (-0.5 * self.d)
            return coef * np.exp(-0.5 * (r ** 2))
        elif self.kernel == 'uniform':
            vals = np.zeros_like(r)
            vals[r <= 1.0] = 0.5
            return vals
        elif self.kernel == 'triangular':
            vals = np.maximum(0.0, 1.0 - r)
            return vals
        else:
            raise ValueError("Unknown kernel")

    def predict(self, samples, batch_size=2000):
        samples = np.asarray(samples, dtype=np.float64)
        if self.data is None:
            raise ValueError("Model not fitted")
        n_train = self.data.shape[0]
        d = self.d
        h = self.bandwidth
        M = len(samples)
        densities = np.zeros(M, dtype=np.float64)
        denom = n_train * (h ** d)
        for start in range(0, M, batch_size):
            end = min(M, start + batch_size)
            batch = samples[start:end]
            diffs = (batch[:, None, :] - self.data[None, :, :]) / h
            norms = np.linalg.norm(diffs, axis=2)
            K = self._kernel_vals_from_norm(norms)
            densities[start:end] = np.sum(K, axis=1) / denom
        return densities

# %% [markdown]
# ### 1.3 Foreground Detection

# %%


def edge_alignment_score(test_img, mask):
    gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx*gx + gy*gy)
    grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-9)
    edges = cv2.Canny((gray).astype(np.uint8), 50, 150)
    mask_edges = cv2.Canny(mask, 50, 150)
    overlap = np.logical_and(edges > 0, mask_edges > 0).sum()
    mask_edge_count = mask_edges.sum() // 255
    if mask_edge_count == 0:
        return 0.0
    alignment = overlap / (mask_edge_count + 1e-9)
    return float(alignment)


# %% [markdown]
# [1/45] gaussian bw=5.0 p=2 area=0.0200 comps=218 small=212 edge=0.138 score=0.2352
# [2/45] gaussian bw=5.0 p=5 area=0.0500 comps=290 small=273 edge=0.154 score=0.5388
# [3/45] gaussian bw=5.0 p=10 area=0.1000 comps=200 small=190 edge=0.183 score=0.0466
# [4/45] gaussian bw=10.0 p=2 area=0.0200 comps=184 small=175 edge=0.132 score=0.2338
# [5/45] gaussian bw=10.0 p=5 area=0.0500 comps=105 small=97 edge=0.180 score=0.5471
# [6/45] gaussian bw=10.0 p=10 area=0.1000 comps=136 small=121 edge=0.269 score=0.0692
# [7/45] gaussian bw=15.0 p=2 area=0.0200 comps=85 small=78 edge=0.120 score=0.2325
# [8/45] gaussian bw=15.0 p=5 area=0.0500 comps=96 small=90 edge=0.259 score=0.5667
# [9/45] gaussian bw=15.0 p=10 area=0.1000 comps=263 small=249 edge=0.392 score=0.0984
# [10/45] gaussian bw=20.0 p=2 area=0.0200 comps=105 small=94 edge=0.155 score=0.2408
# [11/45] gaussian bw=20.0 p=5 area=0.0500 comps=63 small=57 edge=0.269 score=0.5710
# [12/45] gaussian bw=20.0 p=10 area=0.1000 comps=332 small=324 edge=0.452 score=0.1133
# [13/45] gaussian bw=30.0 p=2 area=0.0199 comps=81 small=74 edge=0.137 score=0.2359
# [14/45] gaussian bw=30.0 p=5 area=0.0500 comps=106 small=97 edge=0.234 score=0.5605
# [15/45] gaussian bw=30.0 p=10 area=0.1000 comps=169 small=158 edge=0.534 score=0.1347
# [16/45] uniform bw=5.0 p=2 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [17/45] uniform bw=5.0 p=5 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [18/45] uniform bw=5.0 p=10 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [19/45] uniform bw=10.0 p=2 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [20/45] uniform bw=10.0 p=5 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [21/45] uniform bw=10.0 p=10 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [22/45] uniform bw=15.0 p=2 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [23/45] uniform bw=15.0 p=5 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [24/45] uniform bw=15.0 p=10 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [25/45] uniform bw=20.0 p=2 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [26/45] uniform bw=20.0 p=5 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [27/45] uniform bw=20.0 p=10 area=0.0973 comps=177 small=158 edge=0.205 score=0.0792
# [28/45] uniform bw=30.0 p=2 area=0.0130 comps=170 small=162 edge=0.106 score=0.1579
# [29/45] uniform bw=30.0 p=5 area=0.0452 comps=141 small=132 edge=0.180 score=0.4986
# [30/45] uniform bw=30.0 p=10 area=0.0986 comps=323 small=297 edge=0.283 score=0.0847
# [31/45] triangular bw=5.0 p=2 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [32/45] triangular bw=5.0 p=5 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [33/45] triangular bw=5.0 p=10 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [34/45] triangular bw=10.0 p=2 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [35/45] triangular bw=10.0 p=5 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [36/45] triangular bw=10.0 p=10 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [37/45] triangular bw=15.0 p=2 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [38/45] triangular bw=15.0 p=5 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [39/45] triangular bw=15.0 p=10 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [40/45] triangular bw=20.0 p=2 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [41/45] triangular bw=20.0 p=5 area=0.0000 comps=0 small=0 edge=0.000 score=0.2500
# [42/45] triangular bw=20.0 p=10 area=0.1000 comps=181 small=172 edge=0.205 score=0.0523
# [43/45] triangular bw=30.0 p=2 area=0.0199 comps=201 small=195 edge=0.137 score=0.2343
# [44/45] triangular bw=30.0 p=5 area=0.0500 comps=167 small=150 edge=0.189 score=0.5483
# [45/45] triangular bw=30.0 p=10 area=0.0997 comps=153 small=134 edge=0.278 score=0.0736
# 
# BEST CONFIG (heuristic score):
# Result(kernel='gaussian', bandwidth=20.0, percentile=5, threshold=1.3967248067343642e-08, area_frac=0.05, num_components=63, mean_area=244.71428571428572, small_components=57, edge_alignment=0.26909327266809585, score=0.5710405595463344, mask_file='masks_no_gt/mask_gaussian_bw20.0_p5.png')

# %% [markdown]
# 
# BEST CONFIG (heuristic score):
# Result(kernel='gaussian', bandwidth=20.0, percentile=5, threshold=1.3967248067343642e-08, area_frac=0.05, num_components=63, mean_area=244.71428571428572, small_components=57, edge_alignment=0.26909327266809585, score=0.5710405595463344, mask_file='masks_no_gt/mask_gaussian_bw20.0_p5.png')

# %%

def connected_components_stats(mask):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([])
    if areas.size == 0:
        return {'num_components':0, 'mean_area':0.0, 'small_components':0}
    mean_area = float(areas.mean())
    small_components = int((areas < 50).sum())
    return {'num_components': int(len(areas)), 'mean_area': mean_area, 'small_components': small_components}

def compute_score(area_frac, comp_stats, edge_score, expected_area_frac=0.05):
    area_score = max(0.0, 1.0 - abs(area_frac - expected_area_frac)/expected_area_frac)
    comp_penalty = 1.0 / (1.0 + comp_stats['small_components'])
    comp_scale = max(0.0, 1.0 - (comp_stats['num_components'] / 500.0))
    edge_score_clipped = float(edge_score)
    score = 0.5*area_score + 0.25*comp_penalty*comp_scale + 0.25*edge_score_clipped
    return float(score)

def detect_foreground_with_kde(bg_img, test_img, kde, threshold_percent=5, fixed_threshold=None):
    H, W = bg_img.shape[:2]
    features_bg = bg_img.reshape(-1, 3).astype(np.float64)
    features_test = test_img.reshape(-1, 3).astype(np.float64)
    kde.fit(features_bg)
    densities = kde.predict(features_test, batch_size=4000)
    if fixed_threshold is not None:
        threshold = fixed_threshold
    else:
        threshold = np.percentile(densities, threshold_percent)
    mask = (densities < threshold).astype(np.uint8).reshape(H, W) * 255
    return mask, float(threshold)


# %%

def run_grid_no_gt(background_path='background.jpg', test_path='test.jpg',
                   kernels=['gaussian','uniform','triangular'],
                   bandwidths=[5.0,10.0,15.0,20.0,30.0],
                   threshold_percents=[2,5,10],
                   sample_size=5000,
                   output_dir='masks_no_gt'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    bg = cv2.imread(background_path)
    test = cv2.imread(test_path)
    if bg is None or test is None:
        raise FileNotFoundError("background.jpg or test.jpg not found")
    h, w = bg.shape[:2]
    test = cv2.resize(test, (w, h))
    Result = namedtuple('Result', ['kernel','bandwidth','percentile','threshold','area_frac','num_components','mean_area','small_components','edge_alignment','score','mask_file'])
    results = []
    total = len(kernels)*len(bandwidths)*len(threshold_percents)
    cnt = 0
    for kernel in kernels:
        for bw in bandwidths:
            kde = CustomKDE(kernel=kernel, bandwidth=bw, sample_size=sample_size)
            for tp in threshold_percents:
                cnt += 1
                mask, thresh = detect_foreground_with_kde(bg, test, kde, threshold_percent=tp, fixed_threshold=None)
                area_frac = mask.sum()/(255.0 * h * w)
                comp_stats = connected_components_stats(mask)
                edge_score = edge_alignment_score(test, mask)
                score = compute_score(area_frac, comp_stats, edge_score, expected_area_frac=0.05)
                fname = f"{output_dir}/mask_{kernel}_bw{bw}_p{tp}.png"
                cv2.imwrite(fname, mask)
                results.append(Result(kernel, bw, tp, thresh, area_frac, comp_stats['num_components'], comp_stats['mean_area'], comp_stats['small_components'], edge_score, score, fname))
                print(f"[{cnt}/{total}] {kernel} bw={bw} p={tp} area={area_frac:.4f} comps={comp_stats['num_components']} small={comp_stats['small_components']} edge={edge_score:.3f} score={score:.4f}")
    best = max(results, key=lambda r: r.score)
    print("\nBEST CONFIG (heuristic score):")
    print(best)
    return results, best


# %%


results, best = run_grid_no_gt(
        background_path="/home/sanjana/Documents/SMAI/assignment-5-sanjanasheela/Q1-20251110T095734Z-1-001/Q1/back.jpg",
        test_path="/home/sanjana/Documents/SMAI/assignment-5-sanjanasheela/Q1-20251110T095734Z-1-001/Q1/Full.jpg",
        kernels=['gaussian','uniform','triangular'],
        bandwidths=[5.0,10.0,15.0,20.0,30.0],
        threshold_percents=[2,5,10],
        sample_size=5000,
        output_dir='masks_no_gt'
    )


# %%
def run_for_config_array(configurations, sample_size, output_dir, 
                         background_path='background.jpg', test_path='test.jpg'):
    """
    Executes the foreground detection for an array of specific configurations 
    using the high-scoring Gaussian kernel region.
    """
    if not configurations:
        print("Configuration array is empty.")
        return [], None
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 1. Load and Pre-process Images (CV2 required here)
    bg = cv2.imread(background_path)
    test = cv2.imread(test_path)
    if bg is None or test is None:
        raise FileNotFoundError(f"Image files not found: {background_path} or {test_path}")
    
    h, w = bg.shape[:2]
    test = cv2.resize(test, (w, h))

    Result = namedtuple('Result', ['kernel','bandwidth','percentile','threshold','area_frac','num_components','mean_area','small_components','edge_alignment','score','mask_file'])
    results = []
    
    # 2. Process Configurations using List Comprehension (Eliminates explicit nested loops)
    
    for config in configurations:
        kernel = config['kernel']
        bw = config['bandwidth']
        tp = config['percentile']
        
        # Initialize and run KDE detection
        kde = CustomKDE(kernel=kernel, bandwidth=bw, sample_size=sample_size)
        
        mask, thresh = detect_foreground_with_kde(bg, test, kde, threshold_percent=tp, fixed_threshold=None)
        
        # Calculate scores
        area_frac = mask.sum() / (255.0 * h * w)
        comp_stats = connected_components_stats(mask)
        edge_score = edge_alignment_score(test, mask)
        score = compute_score(area_frac, comp_stats, edge_score, expected_area_frac=0.05)
        
        # Save output mask
        fname = f"{output_dir}/mask_{kernel}_bw{bw}_p{tp}.png"
        cv2.imwrite(fname, mask)
        
        results.append(Result(kernel, bw, tp, thresh, area_frac, comp_stats['num_components'], 
                              comp_stats['mean_area'], comp_stats['small_components'], 
                              edge_score, score, fname))

    # 3. Final Output
    if not results:
        return [], None
        
    best = max(results, key=lambda r: r.score)
    print("\nBEST CONFIG (heuristic score):")
    print(best)
    
    return results, best

# ----------------------------------------------------------------------
# PART 3: EXECUTION EXAMPLE (USING THE SUGGESTED OPTIMAL CONFIGURATIONS)
# ----------------------------------------------------------------------

# 🎯 Configurations suggested for local search around the best result (bw=20.0, p=5)
targeted_configs = [
    {'kernel': 'gaussian', 'bandwidth': 20.0, 'percentile': 7},
    {'kernel': 'gaussian', 'bandwidth': 20.0, 'percentile': 8},
    {'kernel': 'gaussian', 'bandwidth': 15.0, 'percentile': 6}, # The previous best
    {'kernel': 'gaussian', 'bandwidth': 30.0, 'percentile': 6},
    {'kernel': 'gaussian', 'bandwidth': 30.5, 'percentile': 6},
    {'kernel': 'gaussian', 'bandwidth': 35.0, 'percentile': 6},
]

# --- EXECUTION (Requires background.jpg and test.jpg in the directory) ---
try:
    results, best_result = run_for_config_array(
        configurations=targeted_configs, 
        sample_size=5000, 
        output_dir='targeted_masks',
        # NOTE: Update these paths if your files are named differently
         background_path="Q1-20251110T095734Z-1-001/Q1/back.jpg",
        test_path="Q1-20251110T095734Z-1-001/Q1/Full.jpg"
    )
except FileNotFoundError as e:
    print(f"ERROR: Please place 'background.jpg' and 'test.jpg' in the current directory.")
    print(e)
except Exception as e:
    print(f"An unexpected error occurred: {e}")


