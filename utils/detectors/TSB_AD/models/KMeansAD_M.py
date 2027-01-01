"""
This function is adapted from [TimeEval-algorithms] by [CodeLionX&wenig]
Original source: [https://github.com/TimeEval/TimeEval-algorithms]
"""

from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.cluster import KMeans
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from TSB_AD.utils.utility import standardizer  

class KMeansAD_M(BaseEstimator, OutlierMixin):
    def __init__(self, k, window_size, stride, n_jobs=1, normalize=True):
        self.k = k
        self.window_size = window_size
        self.stride = stride
        self.model = KMeans(n_clusters=k)
        self.padding_length = 0
        self.normalize = normalize

    def _preprocess_data(self, X: np.ndarray, fit_scaler=False) -> np.ndarray:
        self.n_orig_dims_ = X.shape[1] if X.ndim > 1 else 1  # store before windowing
        print("ORIGIN DIMS = ", self.n_orig_dims_)
        flat_shape = (X.shape[0] - (self.window_size - 1), -1)
        slides = sliding_window_view(X, window_shape=self.window_size, axis=0).reshape(flat_shape)[::self.stride, :]
        self.padding_length = X.shape[0] - (slides.shape[0] * self.stride + self.window_size - self.stride)
        print(f"Required padding_length={self.padding_length}")
        if self.normalize:
            if fit_scaler:
                slides, self.scaler_ = standardizer(slides, keep_scalar=True)
            else:
                slides = self.scaler_.transform(slides)
        return slides

    def _custom_reverse_windowing(self, scores: np.ndarray) -> np.ndarray:

        print("RICEVO", scores.shape)

        """
        scores: (n_windows,) or (n_windows, n_dims)
        returns: (n_points,) or (n_points, n_dims)
        """
        per_dim = scores.ndim == 2
        if not per_dim:
            scores = scores[:, np.newaxis]  # (n_windows, 1) for unified handling

        n_windows, n_dims = scores.shape
        print("Reversing window-based scores to point-based scores:")
        print(f"Before reverse-windowing: scores.shape={scores.shape}")

        begins = np.array([i * self.stride for i in range(n_windows)])
        ends = begins + self.window_size
        unwindowed_length = self.stride * (n_windows - 1) + self.window_size + self.padding_length

        mapped = np.full((unwindowed_length, n_dims), fill_value=np.nan)

        indices = np.unique(np.r_[begins, ends])
        for i, j in zip(indices[:-1], indices[1:]):
            window_indices = np.flatnonzero((begins <= i) & (j - 1 < ends))
            mapped[i:j, :] = np.nanmean(scores[window_indices, :], axis=0)

        np.nan_to_num(mapped, copy=False)
        print(f"After reverse-windowing: mapped.shape={mapped.shape}")

        return mapped if per_dim else mapped[:, 0]

    def fit(self, X: np.ndarray, y=None, preprocess=True) -> 'KMeansAD':
        if preprocess:
            X = self._preprocess_data(X, fit_scaler = True)
        self.model.fit(X)
        return self

    def decision_function(self, X: np.ndarray, preprocess=True, per_dim=True) -> np.ndarray: ### per_dim = True if per dim scores

        print("SONO IN DECISION FUNCTIONNNN", per_dim)

        if preprocess:
            X = self._preprocess_data(X, fit_scaler=False)

        print(X)
        print(X.shape)

        clusters = self.model.predict(X)
        residuals = X - self.model.cluster_centers_[clusters]  # (n_windows, window_size * n_orig_dims)

        if not per_dim:
            diffs = np.linalg.norm(residuals, axis=1)           # (n_windows,)
            return self._custom_reverse_windowing(diffs)

        n_windows = residuals.shape[0]
        resid_3d = residuals.reshape(n_windows, self.window_size, self.n_orig_dims_)
        dim_scores = (resid_3d ** 2).mean(axis=1)

        print(dim_scores.shape)
        print(dim_scores)

        return self._custom_reverse_windowing(dim_scores)      # (n_points, n_orig_dims)

    def fit_predict(self, X, y=None) -> np.ndarray:
        X = self._preprocess_data(X, fit_scaler = True)
        self.fit(X, y, preprocess=False)
        return self.decision_function(X, preprocess=False)