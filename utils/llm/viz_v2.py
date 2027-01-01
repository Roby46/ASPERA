import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal as scipy_signal
from utils.llm.tsfresh import extract_tsfresh_features
import pycatch22


def save(fig, path):
    fig.write_image(str(path))

def fill_nan_1d(x):
    x = np.asarray(x, dtype=float)

    if not np.isnan(x).any():
        return x

    # forward fill
    mask = np.isnan(x)
    idx = np.where(~mask, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    x = x[idx]

    # backward fill (per NaN iniziali)
    mask = np.isnan(x)
    if mask.any():
        idx = np.where(~mask, np.arange(len(x)), len(x) - 1)
        idx = np.minimum.accumulate(idx[::-1])[::-1]
        x = x[idx]

    return x


def plot_ts_single(series, path):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            y=series,
            mode="lines",
            line=dict(width=1)
        )
    )

    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=500,
        width=1500,
        showlegend=False
    )

    save(fig, path)


def plot_shad_multivariate(df, path, dim_names=None):
    numeric_cols = df.select_dtypes(include=[np.number]).columns[:10]

    fig = make_subplots(
        rows=2,
        cols=5,
        shared_xaxes=True,
        vertical_spacing=0.08,
        horizontal_spacing=0.05,
        subplot_titles=[
            f"Dimension {i}"
            for i in range(len(numeric_cols[:10]))
        ]
    )

    for i, col in enumerate(numeric_cols[:10]):
        r = i // 5 + 1
        c = i % 5 + 1

        fig.add_trace(
            go.Scatter(
                y=df[col].values,
                mode="lines",
                name=str(i),
                showlegend=False,
                line=dict(width=1)
            ),
            row=r,
            col=c
        )

    fig.update_layout(
        height=800,
        width=1500,
        title=None,
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10)
    )

    save(fig, path)

# =====================================================
# SPECTROGRAM
# =====================================================
def format_spectrogram_for_llm(spectrogram, dim_name="Data"):
    """
    Convert spectrogram output into LLM-readable format.
    """

    frequencies = spectrogram["frequencies"]
    times = spectrogram["times"]
    power = spectrogram["power_db"]

    out = {
        dim_name: {
            "times": times,
            "frequencies": {}
        }
    }

    for freq, values in zip(frequencies, power):
        out[dim_name]["frequencies"][str(freq)] = values

    return out

def format_spectrogram_multidim_for_llm(spectrogram):

    out = {}

    for dim_name, dim_spectrogram in spectrogram.items():

        frequencies = dim_spectrogram["frequencies"]
        times = dim_spectrogram["times"]
        power = dim_spectrogram["power_db"]

        out[dim_name] = {
            "times": times,
            "frequencies": {}
        }

        for freq, values in zip(frequencies, power):
            out[dim_name]["frequencies"][str(freq)] = values

    return out

def compute_spectrogram_multidim(series, dim_names=None, nperseg=64):

    series = np.asarray(series)

    if series.ndim != 2:
        raise ValueError("Expected series with shape (T, D)")

    n_dims = series.shape[1]

    if dim_names is None:
        dim_names = [f"dim_{i}" for i in range(n_dims)]

    out = {}

    for i, name in enumerate(dim_names):
        out[name] = compute_spectrogram(series[:, i], nperseg)

    return out

def compute_spectrogram(series_dim, nperseg=64):
    ts = np.asarray(series_dim, dtype=float)

    ts = fill_nan_1d(ts)

    nperseg = min(nperseg, len(ts) // 4)
    nperseg = max(8, nperseg)  

    noverlap = nperseg // 2

    freqs, times, Zxx = scipy_signal.spectrogram(
        ts,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="spectrum",
        mode="psd"
    )

    power = np.abs(Zxx) ** 2
    power_db = 10 * np.log10(power + 1e-12)

    # global normalization 
    pmin, pmax = power_db.min(), power_db.max()

    if pmax > pmin:
        power_norm = (power_db - pmin) / (pmax - pmin)
    else:
        power_norm = np.zeros_like(power_db)

    return {
        "frequencies": freqs.tolist(),
        "times": times.tolist(),
        "power_db": power_norm.tolist(),
    }

def render_spectrogram(series, path):
    spec = compute_spectrogram(series)

    fig = go.Figure(data=go.Heatmap(
    z=spec["power_db"],
    x=spec["times"],
    y=spec["frequencies"],
    colorscale="Viridis",
    showscale=True
    ))

    fig.update_layout(
    margin=dict(l=10, r=10, t=10, b=10),
    height=500,
    width=1500  
    )

    save(fig, path)


# =====================================================
# FEATURE MAP
# =====================================================

def compute_feature_map_multidim(series, dim_names=None, nperseg=64):
    series = np.asarray(series)

    if series.ndim != 2:
        raise ValueError("Expected series with shape (T, D)")

    n_dims = series.shape[1]

    if dim_names is None:
        dim_names = [f"dim_{i}" for i in range(n_dims)]

    out = {}

    for i, name in enumerate(dim_names):
        out[name] = compute_feature_map(series[:, i], nperseg)

    return out

def compute_feature_map(series_dim, nperseg=64):
    ts = np.asarray(series_dim, dtype=float)
    ts = fill_nan_1d(ts)

    n = len(ts)

    nperseg = min(nperseg, n // 4)
    nperseg = max(8, nperseg)
    step = nperseg // 2

    feature_vectors = []
    feature_names = None
    subseq_starts = []

    for start in range(0, n - nperseg + 1, step):

        end = start + nperseg

        subseq = ts[start:end]
        subseq = fill_nan_1d(subseq)

        # Catch24 = Catch22 + mean + standard deviation
        out = pycatch22.catch22_all(
            subseq,
            catch24=True
        )

        if feature_names is None:
            feature_names = out["names"]

        values = []

        for v in out["values"]:
            if v is None or np.isnan(v):
                values.append(0.0)
            else:
                values.append(float(v))

        feature_vectors.append(
            np.asarray(values, dtype=float)
        )

        subseq_starts.append(start)

    if len(feature_vectors) == 0:
        raise ValueError("Signal too short for feature extraction")

    # (n_features, n_windows)
    feature_matrix = np.stack(feature_vectors, axis=1)

    feature_matrix = np.nan_to_num(
        feature_matrix,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Normalizzazione per feature mantenendo la stessa logica originale
    mins = feature_matrix.min(axis=1, keepdims=True)
    maxs = feature_matrix.max(axis=1, keepdims=True)

    ranges = maxs - mins

    feature_matrix = np.where(
        ranges > 1e-12,
        (feature_matrix - mins) / ranges,
        0.0
    )

    return {
        "feature_names": feature_names,
        "subseq_starts": subseq_starts,
        "features": feature_matrix.tolist()
    }

def format_feature_map_for_llm(feature_map, dim_name="Data"):
    """
    Convert feature_map output into LLM-readable format.
    """

    feature_names = feature_map["feature_names"]
    values = feature_map["features"]

    out = {
        dim_name: {}
    }

    for name, series in zip(feature_names, values):
        out[dim_name][name] = series

    return out

def format_feature_map_multidim_for_llm(feature_map):

    out = {}

    for dim_name, dim_features in feature_map.items():
        out[dim_name] = {}

        feature_names = dim_features["feature_names"]
        values = dim_features["features"]

        for name, series in zip(feature_names, values):
            out[dim_name][name] = series

    return out

def render_feature_map(series, path):
    fmap = compute_feature_map(series)

    fig = go.Figure(data=go.Heatmap(
    z=fmap["features"],
    x=fmap["subseq_starts"],
    y=fmap["feature_names"],
    colorscale="Viridis",
    showscale=True
    ))

    fig.update_layout(
    margin=dict(l=10, r=10, t=10, b=10),
    height=500,
    width=1500
    )

    save(fig, path)


# =====================================================
# MATRIX PROFILE
# =====================================================

def format_matrix_profile_for_llm(profile, dim_name="Data", temporal_stride=None):

    lengths = profile["subseq_lengths"]
    values = profile["profile"]

    out = {
        dim_name: {
            "temporal_stride": temporal_stride if temporal_stride is not None else 1,
            "subsequence_lengths": {}
        }
    }

    for m, series in zip(lengths, values):
        out[dim_name]["subsequence_lengths"][str(m)] = series

    return out

def format_matrix_profile_multidim_for_llm(profile, temporal_stride=None):

    out = {}

    for dim_name, dim_profile in profile.items():

        lengths = dim_profile["subseq_lengths"]
        values = dim_profile["profile"]

        out[dim_name] = {
            "temporal_stride": temporal_stride if temporal_stride is not None else 1,
            "subsequence_lengths": {}
        }

        for m, series in zip(lengths, values):
            out[dim_name]["subsequence_lengths"][str(m)] = series

    return out

def compute_matrix_profile_multidim(series,dim_names=None,temporal_stride=None):

    series = np.asarray(series)

    if series.ndim != 2:
        raise ValueError("Expected series with shape (T, D)")

    n_dims = series.shape[1]

    if dim_names is None:
        dim_names = [f"dim_{i}" for i in range(n_dims)]

    out = {}

    for i, name in enumerate(dim_names):
        out[name] = compute_matrix_profile(
            series[:, i],
            temporal_stride=temporal_stride
        )

    return out

def compute_matrix_profile(series_dim,m_min=20,m_max=100,temporal_stride=None):
    import stumpy

    ts = np.array(series_dim, dtype=float)
    ts = fill_nan_1d(ts)

    m_max = min(m_max, len(ts) // 4)
    m_min = max(4, m_min)

    step = max(1, (m_max - m_min) // 20)
    lengths = list(range(m_min, m_max + 1, step))

    rows = []
    for m in lengths:
        mp = stumpy.stump(ts, m)[:, 0]
        padded = np.concatenate([mp, np.zeros(len(ts) - len(mp))])

        if temporal_stride is not None and temporal_stride > 1:
            padded = padded[::temporal_stride]

        rows.append(padded)

    arr = np.array(rows)
    arr = np.nan_to_num(arr)

    arr = (arr - arr.min(axis=1, keepdims=True)) / (
        arr.max(axis=1, keepdims=True) - arr.min(axis=1, keepdims=True) + 1e-12
    )

    return {
        "subseq_lengths": lengths,
        "profile": arr.tolist(),
    }


def render_matrix_profile(series, path):
    mp = compute_matrix_profile(series)

    fig = go.Figure(data=go.Heatmap(
        z=mp["profile"],
        x=list(range(len(mp["profile"][0]))),
        y=mp["subseq_lengths"],
        colorscale="Viridis",
        showscale=True
    ))

    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=500,
        width=1500
    )

    save(fig, path)


# =====================================================
# DISPATCHER
# =====================================================

def render_extra_modality(viz_mode, series, dtype, path, dim_names=None):

    if dtype == "TSB-U":

        ts = series

        if viz_mode == "spectral_image":
            render_spectrogram(ts, path)

        elif viz_mode == "features":
            render_feature_map(ts, path)

        elif viz_mode == "pamap_image":
            render_matrix_profile(ts, path)

        return True

    else:

        if dim_names is None:
            dim_names = [f"dim_{i}" for i in range(series.shape[1])]

        render_extra_modality_shad_multidim(
            viz_mode,
            series,
            dim_names,
            path
        )

        return True


def render_extra_modality_shad_multidim(viz_mode, series, dim_names, path):
    """
    series: (T, D)
    dim_names: list of D dimension names
    """

    n_dims = series.shape[1]

    fig = make_subplots(
        rows=2,
        cols=5,
        shared_xaxes=False,
        shared_yaxes=True,
        vertical_spacing=0.08,
        horizontal_spacing=0.05,
        subplot_titles=[
            f"Dimension {i}"
            for i in range(n_dims)
        ]
    )

    for i in range(n_dims):

        r = i // 5 + 1
        c = i % 5 + 1

        ts = series[:, i]

        if viz_mode == "spectral_image":

            spec = compute_spectrogram(ts)

            fig.add_trace(
                go.Heatmap(
                    z=spec["power_db"],
                    x=spec["times"],
                    y=spec["frequencies"],
                    colorscale="Viridis",
                    showscale=False
                ),
                row=r,
                col=c
            )

        elif viz_mode == "features":

            fmap = compute_feature_map(ts)

            fig.add_trace(
                go.Heatmap(
                    z=fmap["features"],
                    x=fmap["subseq_starts"],
                    y=fmap["feature_names"],
                    colorscale="Viridis",
                    showscale=False
                ),
                row=r,
                col=c
            )

        elif viz_mode == "pamap_image":

            mp = compute_matrix_profile(ts)

            fig.add_trace(
                go.Heatmap(
                    z=mp["profile"],
                    x=list(range(len(mp["profile"][0]))),
                    y=mp["subseq_lengths"],
                    colorscale="Viridis",
                    showscale=False
                ),
                row=r,
                col=c
            )


    # Nasconde le label Y in tutte le colonne tranne la prima
    for row in range(1, 3):
        for col in range(2, 6):

            axis_name = (
                "yaxis"
                if row == 1 and col == 1
                else f"yaxis{(row-1)*5 + col}"
            )

            if axis_name in fig.layout:
                fig.layout[axis_name].showticklabels = False


    fig.update_layout(
        height=800,
        width=1500,
        title=None,
        showlegend=False,
        margin=dict(
            l=120,
            r=10,
            t=10,
            b=10
        )
    )

    save(fig, path)