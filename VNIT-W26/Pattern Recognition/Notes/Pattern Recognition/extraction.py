import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix

# ===================================================
# Helper Functions
# ===================================================
def compute_probabilities(P):
    """Compute marginal and derived probabilities from GLCM P."""
    # Marginals
    px = np.sum(P, axis=1)   # sum over rows
    py = np.sum(P, axis=0)   # sum over cols

    # Means
    ux = np.sum(np.arange(256) * px)
    uy = np.sum(np.arange(256) * py)

    # Standard deviations
    sigx = np.sqrt(np.sum((np.arange(256) - ux) ** 2 * px))
    sigy = np.sqrt(np.sum((np.arange(256) - uy) ** 2 * py))

    # p_{x+y} and p_{x-y}
    px_plus_y = {}
    px_minus_y = {}
    for i in range(256):
        for j in range(256):
            if P[i, j] > 0:
                px_plus_y[i + j] = px_plus_y.get(i + j, 0) + P[i, j]
                px_minus_y[abs(i - j)] = px_minus_y.get(abs(i - j), 0) + P[i, j]

    return px, py, ux, uy, sigx, sigy, px_plus_y, px_minus_y


# ===================================================
# Feature Extraction (f1–f12 from your book’s Table 7.1)
# ===================================================
def extract_features(gray_img, distances=[1], angles=[0]):
    # --- Step 1: Compute normalized GLCM ---
    glcm = graycomatrix(gray_img,
                        distances=distances,
                        angles=angles,
                        levels=256,
                        symmetric=True,
                        normed=True)
    P = glcm[:, :, 0, 0]  # take first distance and angle

    # --- Step 2: Probabilities and stats ---
    px, py, ux, uy, sigx, sigy, px_plus_y, px_minus_y = compute_probabilities(P)

    # --- Step 3: Features ---
    # f1: Angular Second Moment
    f1 = np.sum(P ** 2)

    # f2: Contrast
    f2 = np.sum([(i - j) ** 2 * P[i, j] for i in range(256) for j in range(256)])

    # f3: Correlation
    num = np.sum([i * j * P[i, j] for i in range(256) for j in range(256)]) - ux * uy
    den = sigx * sigy if sigx * sigy != 0 else 1e-12
    f3 = num / den

    # f4: Variance (using mean μ = ux)
    mu = ux
    f4 = np.sum([((i - mu) ** 2) * px[i] for i in range(256)])

    # f5: Inverse Difference Moment (Homogeneity)
    f5 = np.sum([P[i, j] / (1 + (i - j) ** 2) for i in range(256) for j in range(256)])

    # f6: Sum Average
    f6 = np.sum([k * px_plus_y.get(k, 0) for k in range(2 * 256)])

    # f7: Sum Variance
    Hxy = -np.sum([P[i, j] * np.log(P[i, j] + 1e-12) for i in range(256) for j in range(256)])
    f7 = np.sum([(k - Hxy) ** 2 * px_plus_y.get(k, 0) for k in range(2 * 256)])

    # f8: Sum Entropy
    f8 = -np.sum([px_plus_y[k] * np.log(px_plus_y[k] + 1e-12) for k in px_plus_y])

    # f9: Entropy
    f9 = Hxy

    # f10: Difference Variance
    mu_diff = np.mean(list(px_minus_y.keys()))
    f10 = np.sum([(k - mu_diff) ** 2 * px_minus_y[k] for k in px_minus_y])

    # f11: Difference Entropy
    f11 = -np.sum([px_minus_y[k] * np.log(px_minus_y[k] + 1e-12) for k in px_minus_y])

    # f12: Information Measure of Correlation 1
    Hx = -np.sum([p * np.log(p + 1e-12) for p in px])
    Hy = -np.sum([p * np.log(p + 1e-12) for p in py])
    Hxy1 = -np.sum([P[i, j] * np.log(px[i] * py[j] + 1e-12)
                    for i in range(256) for j in range(256)])
    f12 = (Hxy - Hxy1) / max(Hx, Hy)

    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12]


# ===================================================
# Dataset Processing
# ===================================================
def process_dataset(root_dir, output_csv="leaf_features.csv"):
    data = []
    for tree_folder in os.listdir(root_dir):
        folder_path = os.path.join(root_dir, tree_folder)
        if not os.path.isdir(folder_path):
            continue
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)

            # Read and convert to grayscale
            img = cv2.imread(img_path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Extract features
            feats = extract_features(gray)
            data.append([tree_folder, img_name] + feats)

    # Save to CSV
    columns = ["Tree", "Image",
               "ASM", "Contrast", "Correlation", "Variance", "IDM",
               "SumAverage", "SumVariance", "SumEntropy",
               "Entropy", "DiffVariance", "DiffEntropy", "IMC1"]
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(output_csv, index=False)
    print(f"✅ Saved features to {output_csv}")


# ===================================================
# Run Script
# ===================================================
if __name__ == "__main__":
    process_dataset(".")
