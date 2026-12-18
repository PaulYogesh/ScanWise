"""Frozen estimator definitions (protocol §3). No held-out information is used anywhere in this module."""
import zlib
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier

from common import normalize

BLOCK = 256
NB = 4  # 4x4 blocks on a 1024 crop
THRESHOLDS = np.linspace(0.1, 0.9, 17)
RF_PARAMS = dict(n_estimators=100, max_depth=12, min_samples_leaf=20, max_features="sqrt",
                 random_state=0, n_jobs=4)
N_WITHIN = 20000
N_PER_TRAIN_IMAGE = 2500


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def otsu(a):
    counts, edges = np.histogram(a, bins=128, range=(0, 1))
    centers = (edges[1:] + edges[:-1]) / 2
    p = counts / counts.sum()
    w = np.cumsum(p); mu = np.cumsum(p * centers)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(centers[np.argmax(between)])


def iou(pred, truth):
    u = np.count_nonzero(pred | truth)
    return float(np.count_nonzero(pred & truth) / u) if u else 1.0


# ------------------------------------------------------------------ block geometry
def fold_of_blocks():
    f = np.zeros((NB, NB), int)
    for i in range(NB):
        for j in range(NB):
            f[i, j] = 2 * (i % 2) + (j % 2)
    return f


def fold_pixel_mask(k, shape=(1024, 1024)):
    f = fold_of_blocks()
    m = np.zeros(shape, bool)
    for i in range(NB):
        for j in range(NB):
            if f[i, j] == k:
                m[i * BLOCK:(i + 1) * BLOCK, j * BLOCK:(j + 1) * BLOCK] = True
    return m


def train_pixel_mask(k, guard, shape=(1024, 1024)):
    test = fold_pixel_mask(k, shape)
    if guard > 0:
        near = ndi.binary_dilation(test, structure=np.ones((2 * guard + 1, 2 * guard + 1), bool))
    else:
        near = test
    return ~near


# ------------------------------------------------------------------ features (23)
FEATURE_NAMES = (["g0", "g1", "g2", "g4", "g8", "gm1", "gm2", "gm4", "gm8", "log1", "log2", "log4", "log8",
                  "he2a", "he2b", "he4a", "he4b", "dog14", "dog28", "lsd2", "lsd8"])


def features(img_u8):
    a = normalize(img_u8).astype(np.float32)
    F = [a]
    g = {}
    for s in (1, 2, 4, 8):
        g[s] = ndi.gaussian_filter(a, s)
        F.append(g[s])
    for s in (1, 2, 4, 8):
        F.append(ndi.gaussian_gradient_magnitude(a, s))
    for s in (1, 2, 4, 8):
        F.append(ndi.gaussian_laplace(a, s))
    for s in (2, 4):
        hxx = ndi.gaussian_filter(a, s, order=(0, 2)); hyy = ndi.gaussian_filter(a, s, order=(2, 0))
        hxy = ndi.gaussian_filter(a, s, order=(1, 1))
        tr = (hxx + hyy) / 2; d = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
        F += [tr + d, tr - d]
    F += [g[1] - g[4], g[2] - g[8]]
    for s in (2, 8):
        m = ndi.gaussian_filter(a, s); m2 = ndi.gaussian_filter(a * a, s)
        F.append(np.sqrt(np.maximum(m2 - m * m, 0)))
    X = np.stack(F, axis=-1).reshape(-1, len(F)).astype(np.float32)
    return X  # (1024*1024, 21)


N_FEATURES = 21  # protocol lists exactly these 21 filters; its stated count "23" was an arithmetic slip (ledger)


# ------------------------------------------------------------------ threshold estimators
def fit_threshold(train_pairs, method):
    """train_pairs: list of (normalised image values 1-D, bool labels 1-D, otsu threshold of full image).
    Returns (threshold or None for Otsu, bright polarity)."""
    best = (-1, None, None)
    grid = [None] if method == "otsu" else THRESHOLDS
    for t in grid:
        for bright in (True, False):
            s = np.mean([iou(((a > (ot if t is None else t)) == bright), y) for a, y, ot in train_pairs])
            if s > best[0]:
                best = (s, t, bright)
    return best[1], best[2]


def predict_threshold(a_full, t, bright):
    thr = otsu(a_full) if t is None else t
    return (a_full > thr) == bright


def make_rf():
    return RandomForestClassifier(**RF_PARAMS)
