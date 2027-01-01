"""
Funzioni di plotting di debug per le 5 domande del questionario di anomaly detection.

Ogni funzione pubblica:
    - riceve model_name, questionnaire_id, task, dataset_name (per il naming/salvataggio)
    - riceve window_df (la finestra della serie con colonna 'Label') e i dati specifici
      necessari a quel tipo di plot (score, threshold, sequence, ecc.)
    - salva il plot in debug_plots/<model_name>/<questionnaire_id>/<task>_<dataset_name>.png
    - ritorna il Path del file salvato (comodo per log/debug, ignorabile se non serve)

Uso tipico nel loop principale:

    from debug_plots_utils import (
        plot_presence_check,
        plot_cardinality_check,
        plot_localization_check,
        plot_drawing_check,
        plot_dimension_check,
    )

    if task == "ad_detect_presence":
        response, threshold = response_presence(scores)
        plot_presence_check(model_name, q["questionnaire_id"], dataset_name, window_df, scores, threshold)
    ...
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# =====================================================
# HELPERS COMUNI
# =====================================================

def _get_plot_path(model_name: str, questionnaire_id, task: str, dataset_name: str) -> Path:
    """Costruisce (e crea se serve) il percorso di salvataggio, con lo stesso schema di naming originale."""
    plot_dir = Path("debug_plots") / model_name / str(questionnaire_id)
    plot_dir.mkdir(parents=True, exist_ok=True)
    return plot_dir / f"{task}_{dataset_name}.png"


def _init_base_plot(window_df, task: str, questionnaire_id):
    """
    Crea la figura a 2 assi condivisa da (quasi) tutti i plot:
      - asse sopra: serie storica grezza (prima colonna di window_df) + regioni anomale reali in rosso
      - asse sotto: lasciato vuoto, da riempire nella funzione chiamante con lo score specifico del task

    Ritorna (fig, axes, x, series) così la funzione chiamante ha già x e series pronti.
    """
    fig, axes = plt.subplots(
        2, 1,
        figsize=(14, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    x = np.arange(len(window_df))
    series = window_df.iloc[:, 0].values
    labels = window_df["Label"].values

    axes[0].plot(x, series, linewidth=1.5, label="time series")

    # regioni anomale reali (segmenti consecutivi di Label == 1)
    anomaly_idx = np.where(labels == 1)[0]
    if len(anomaly_idx) > 0:
        anomaly_groups = np.split(anomaly_idx, np.where(np.diff(anomaly_idx) > 1)[0] + 1)
        for i, group in enumerate(anomaly_groups):
            if len(group) > 0:
                axes[0].axvspan(
                    group[0], group[-1],
                    color="red", alpha=0.25,
                    label="anomaly" if i == 0 else None,
                )

    axes[0].set_title(f"{questionnaire_id} - {task}")
    axes[0].legend()
    axes[0].grid(True)

    return fig, axes, x, series


def _finalize_and_save(fig, axes, model_name, questionnaire_id, task, dataset_name):
    axes[1].set_xlabel("time index")
    axes[1].set_ylabel("anomaly score")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    path = _get_plot_path(model_name, questionnaire_id, task, dataset_name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# =====================================================
# 1) ad_detect_presence
# =====================================================

def plot_presence_check(model_name, questionnaire_id, dataset_name, window_df, scores, threshold,
                         task="ad_detect_presence"):
    """
    Plot per la domanda 'è presente un'anomalia?'.
    Sopra: serie + regioni anomale reali.
    Sotto: anomaly score con linea di soglia e area sopra soglia evidenziata in rosso
    (cioè i punti che il modello considera anomali secondo la soglia usata per rispondere).
    """
    fig, axes, x, series = _init_base_plot(window_df, task, questionnaire_id)

    axes[1].plot(x, scores, linewidth=1.5, label="anomaly score")
    axes[1].fill_between(x, scores, alpha=0.3, label="score area")
    axes[1].axhline(threshold, linestyle="--", label="threshold")

    above = scores > threshold
    axes[1].fill_between(x, scores, threshold, where=above, alpha=0.5, color="red", label="above threshold")

    return _finalize_and_save(fig, axes, model_name, questionnaire_id, task, dataset_name)


# =====================================================
# 2) ad_detect_cardinality
# =====================================================

def plot_cardinality_check(model_name, questionnaire_id, dataset_name, window_df, scores, threshold,
                            task="ad_detect_cardinality"):
    """
    Plot per la domanda 'quante anomalie ci sono?'.
    Identico nella struttura al plot di presence (score + soglia + area sopra soglia):
    la cardinalità viene dedotta dal numero di gruppi sopra soglia, quindi visivamente
    è lo stesso tipo di check, solo con task/nome file diversi.
    """
    fig, axes, x, series = _init_base_plot(window_df, task, questionnaire_id)

    axes[1].plot(x, scores, linewidth=1.5, label="anomaly score")
    axes[1].fill_between(x, scores, alpha=0.3, label="score area")
    axes[1].axhline(threshold, linestyle="--", label="threshold")

    above = scores > threshold
    axes[1].fill_between(x, scores, threshold, where=above, alpha=0.5, color="red", label="above threshold")

    return _finalize_and_save(fig, axes, model_name, questionnaire_id, task, dataset_name)


# =====================================================
# 3) ad_detect_localization
# =====================================================

def plot_localization_check(model_name, questionnaire_id, dataset_name, window_df, scores,
                             task="ad_detect_localization"):
    """
    Plot per la domanda 'dove si trova l'anomalia?'.
    Niente soglia qui: sopra viene marcato con una X viola il punto della serie
    corrispondente all'indice di score massimo; sotto lo stesso punto è marcato
    sulla curva dello score. Serve a verificare a colpo d'occhio se il picco di score
    coincide (o no) con la regione anomala reale.
    """
    fig, axes, x, series = _init_base_plot(window_df, task, questionnaire_id)

    max_idx = np.argmax(scores)
    axes[0].scatter(max_idx, series[max_idx], color="purple", s=80, marker="x", label="max anomaly score")

    axes[1].plot(x, scores, linewidth=1.5, label="anomaly score")
    axes[1].fill_between(x, scores, alpha=0.3, label="score area")
    axes[1].scatter(max_idx, scores[max_idx], color="purple", s=80, marker="x", label="max score")

    return _finalize_and_save(fig, axes, model_name, questionnaire_id, task, dataset_name)


# =====================================================
# 4) ad_understand_drawing
# =====================================================

def plot_drawing_check(model_name, questionnaire_id, dataset_name, window_df, scores, threshold, sequence,
                        task="ad_understand_drawing"):
    """
    Plot per la domanda sul 'disegno'/forma dell'anomalia.
    Sopra: oltre alle regioni anomale reali, viene evidenziato in verde il segmento
    (sequence = (seq_start, seq_end)) che il modello ha selezionato come porzione da descrivere/disegnare.
    Sotto: score con soglia e area sopra soglia, come per presence/cardinality.
    Se sequence è None, il riquadro verde viene semplicemente omesso.
    """
    fig, axes, x, series = _init_base_plot(window_df, task, questionnaire_id)

    if sequence is not None:
        seq_start, seq_end = sequence
        axes[0].axvspan(seq_start, seq_end, alpha=0.3, color="green", label="drawing segment")
        axes[0].legend()  # ri-genera la legenda per includere anche 'drawing segment'

    axes[1].plot(x, scores, linewidth=1.5, label="anomaly score")
    axes[1].fill_between(x, scores, alpha=0.3, label="score area")
    axes[1].axhline(threshold, linestyle="--", label="threshold")

    above = scores > threshold
    axes[1].fill_between(x, scores, threshold, where=above, alpha=0.5, color="red", label="above threshold")

    return _finalize_and_save(fig, axes, model_name, questionnaire_id, task, dataset_name)


# =====================================================
# 5) ad_explain_dimension  (multivariato, spiegazione via LIME)
# =====================================================

def plot_dimension_check(model_name, questionnaire_id, dataset_name, X_full, selected_dims, dimension_scores,
                          target_t, task="ad_explain_dimension"):
    """
    Plot per la domanda multivariata 'quali dimensioni spiegano l'anomalia?'.

    A differenza degli altri 4 plot, qui NON si usa _init_base_plot: non c'è un unico
    anomaly score né una soglia da mostrare (sono 10 dimensioni indipendenti pesate da LIME).
    Layout: griglia 2x5 (10 dimensioni, una per subplot). Ogni subplot mostra solo la serie
    grezza di quella dimensione, ordinata per rank decrescente di peso LIME (la dimensione
    più importante in alto a sinistra), col titolo che riporta rank e peso — niente score
    di anomalia, niente soglie. In ogni subplot viene inoltre marcato con una X il punto
    (target_t) analizzato da LIME, cioè l'istante di anomaly score massimo: è lo stesso
    indice temporale per tutti i subplot, cambia solo il valore della serie in quel punto.

    Parametri:
        X_full: array (T, n_dims) con la serie completa usata da LIME (colonne = selected_dims)
        selected_dims: lista dei nomi delle dimensioni, stesso ordine delle colonne di X_full
                       e degli indici in dimension_scores
        dimension_scores: array/lista di pesi LIME aggregati, uno per dimensione,
                          stesso ordine di selected_dims
        target_t: indice temporale del punto di anomalia massima analizzato da LIME
                  (lo stesso per tutte le dimensioni)
    """
    X_full = np.asarray(X_full)
    dimension_scores = np.asarray(dimension_scores)
    n_dims = len(selected_dims)

    ranked_idx = np.argsort(dimension_scores)[::-1]  # dagli indici di dimensione più pesanti a meno

    fig, axes = plt.subplots(2, 5, figsize=(20, 6), sharex=True)
    axes = axes.flatten()

    for rank, dim_idx in enumerate(ranked_idx):
        ax = axes[rank]
        ax.plot(X_full[:, dim_idx], linewidth=1.2)
        ax.scatter(
            target_t, X_full[target_t, dim_idx],
            color="purple", s=80, marker="x", zorder=5,
            label="max anomaly point" if rank == 0 else None,
        )
        ax.set_title(
            f"Rank {rank + 1} - {selected_dims[dim_idx]}\nweight: {dimension_scores[dim_idx]:.3f}",
            fontsize=9,
        )

    axes[0].legend(fontsize=8)
    fig.suptitle(f"{questionnaire_id} - {task}")
    plt.tight_layout()

    path = _get_plot_path(model_name, questionnaire_id, task, dataset_name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
