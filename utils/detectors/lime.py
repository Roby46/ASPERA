from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import pandas as pd


def create_lime_explainer(X, feature_names, random_state=101):
    """
    Create a LIME tabular explainer for regression.

    X: 2D array-like, shape (n_instances, n_dimensions)
    feature_names: names of the dimensions
    """
    return LimeTabularExplainer(
        np.asarray(X),
        feature_names=list(feature_names),
        mode="regression",
        random_state=random_state
    )


def return_lime_weights(exp, n_features):
    """
    Extract LIME weights and return them in feature order.

    Missing features receive weight 0.
    """
    weights = np.zeros(n_features)

    for feature_idx, weight in exp.as_map()[1]:
        weights[feature_idx] = weight

    return weights


def explain_instance_lime(explainer, instance, predict_fn, n_features):
    """
    Explain one instance with LIME and return one weight per feature.
    """
    exp = explainer.explain_instance(
        np.asarray(instance),
        predict_fn,
        num_features=n_features,
        num_samples=1000,
    )

    return return_lime_weights(exp, n_features)


def explain_instances_lime(
    explainer,
    X,
    predict_fn,
    feature_names
):
    """
    Explain multiple instances with LIME.

    Returns a DataFrame:
        rows    = instances
        columns = features/dimensions
        values  = LIME weights
    """
    X = np.asarray(X)
    feature_names = list(feature_names)
    n_features = X.shape[1]

    weights = []

    for instance in X:
        instance_weights = explain_instance_lime(
            explainer,
            instance,
            predict_fn,
            n_features
        )
        weights.append(instance_weights)

    return pd.DataFrame(
        weights,
        columns=feature_names
    )


def aggregate_lime_weights(lime_weights):
    """
    Aggregate local LIME explanations using absolute mean.

    Returns one importance score per feature.
    """
    lime_weights = np.asarray(lime_weights)

    abs_mean = np.abs(lime_weights).mean(axis=0)

    return abs_mean