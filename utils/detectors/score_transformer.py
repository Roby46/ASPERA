import numpy as np
from scipy.stats import genpareto


def response_presence(scores, k=3):

    scores = np.asarray(scores)

    threshold = np.mean(scores) + k * np.std(scores)

    if np.any(scores > threshold):
        return "YES", threshold

    return "NO", threshold


def response_cardinality(scores, k=3):

    scores = np.asarray(scores)

    threshold = np.mean(scores) + k * np.std(scores)

    binary_scores = scores > threshold

    if not np.any(binary_scores):

        threshold = np.nextafter(np.max(scores), -np.inf)

        binary_scores = scores > threshold

    n_sequences = 0
    inside_sequence = False

    for value in binary_scores:

        if value and not inside_sequence:

            n_sequences += 1
            inside_sequence = True

        elif not value:

            inside_sequence = False

    return str(max(1, min(n_sequences, 5))), threshold



def response_localization(scores):

    scores = np.asarray(scores)

    return str(np.argmax(scores))



import numpy as np


def _pot_threshold(scores, risk=1e-3, init_level=0.98, min_exceedances=10):

    scores = np.asarray(scores, dtype=float)
    n = len(scores)
 
    t = np.quantile(scores, init_level)
    excesses = scores[scores > t] - t
    n_t = len(excesses)
 
    if n_t < min_exceedances:
        return t, t, 0.0, 0.0
 
    gamma, _loc, beta = genpareto.fit(excesses, floc=0.0)
 
    if abs(gamma) > 1e-6:
        z_q = t + (beta / gamma) * ((risk * n / n_t) ** (-gamma) - 1.0)
    else:
        z_q = t - beta * np.log(risk * n / n_t)
 
    return z_q, t, gamma, beta


def response_presence_pot(scores, risk=1e-3, init_level=0.98):
 
    scores = np.asarray(scores)
 
    threshold, _t, _gamma, _beta = _pot_threshold(
        scores, risk=risk, init_level=init_level
    )
 
    if np.any(scores > threshold):
        return "YES", threshold
 
    return "NO", threshold
 
 
def response_cardinality_pot(scores, risk=1e-3, init_level=0.98):
 
    scores = np.asarray(scores)
 
    threshold, _t, _gamma, _beta = _pot_threshold(
        scores, risk=risk, init_level=init_level
    )
 
    binary_scores = scores > threshold
 
    if not np.any(binary_scores):
 
        threshold = np.nextafter(np.max(scores), -np.inf)
 
        binary_scores = scores > threshold
 
    n_sequences = 0
    inside_sequence = False
 
    for value in binary_scores:
 
        if value and not inside_sequence:
 
            n_sequences += 1
            inside_sequence = True
 
        elif not value:
 
            inside_sequence = False
 
    return str(max(1, min(n_sequences, 5))), threshold
 
 
 
def response_drawing(scores, window_df, min_length=50, k=3):
 
    scores = np.asarray(scores)
 
    def extract_sequences(binary_scores):
        sequences = []
        start_seq = None
 
        for idx, value in enumerate(binary_scores):
            if value and start_seq is None:
                start_seq = idx
 
            elif not value and start_seq is not None:
                sequences.append((start_seq, idx - 1))
                start_seq = None
 
        if start_seq is not None:
            sequences.append((start_seq, len(binary_scores) - 1))
 
        return sequences
 
    threshold = np.mean(scores) + k * np.std(scores)
 
    binary_scores = scores > threshold
    sequences = extract_sequences(binary_scores)
 

    if not any(end - start + 1 >= min_length
               for start, end in sequences):
 
        candidate_thresholds = np.unique(scores)[::-1]
 
        for candidate_threshold in candidate_thresholds:
 
            binary_scores = scores > candidate_threshold
            sequences = extract_sequences(binary_scores)
 
            if any(end - start + 1 >= min_length
                   for start, end in sequences):
 
                threshold = candidate_threshold
                break
 
    valid_sequences = [
        (start, end)
        for start, end in sequences
        if end - start + 1 >= min_length
    ]

    if valid_sequences:
 
        best_sequence = max(
            valid_sequences,
            key=lambda seq: np.mean(
                scores[seq[0]:seq[1] + 1]
            )
        )

    else:
 
        if not sequences:
 
            best_idx = np.argmax(scores)
            best_sequence = (best_idx, best_idx)
 
        else:
 
            best_sequence = max(
                sequences,
                key=lambda seq: np.mean(
                    scores[seq[0]:seq[1] + 1]
                )
            )
 
    start_s, end_s = best_sequence
 
    return (
        str(window_df.iloc[start_s:end_s + 1, 0].tolist()),
        threshold,
        best_sequence
    )