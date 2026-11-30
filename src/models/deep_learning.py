"""
deep_learning.py - a small LSTM (recurrent neural network).

It reads the LAST 8 WEEKS of a part's lines (divided by the part's training average,
so big and small parts share one scale) and predicts the next week. The last 13
weeks of each training period are held out for EARLY STOPPING: training stops when
the model no longer improves on weeks it has not seen.
"""

import os

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # hide TensorFlow start-up messages


def make_sequences(scaled, parts, target_weeks, all_weeks, window):
    """For every part and target week: input = previous `window` weeks, target = that week."""
    sequences, targets, keys = [], [], []
    for part in parts:
        values = scaled[part].values
        for week in target_weeks:
            position = all_weeks.get_loc(week)
            if position >= window:
                sequences.append(values[position - window:position])
                targets.append(values[position])
                keys.append((week, part))
    return np.array(sequences)[..., np.newaxis], np.array(targets), keys


def build_lstm(config):
    import tensorflow as tf

    settings = config["models"]["lstm"]
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(settings["window"], 1)),
        tf.keras.layers.LSTM(settings["units"]),
        tf.keras.layers.Dropout(settings["dropout"]),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=settings["learning_rate"]), loss="mse")
    return model


def train_lstm(demand, parts, train_weeks, config):
    """Train on `train_weeks` (last fold_weeks of them used for early stopping). Returns (model, scale, history)."""
    import tensorflow as tf

    settings = config["models"]["lstm"]
    window, hold_out = settings["window"], config["evaluation"]["fold_weeks"]
    scale = demand.loc[train_weeks, parts].mean().replace(0, 1)
    scaled = demand[parts] / scale
    X_fit, y_fit, _ = make_sequences(scaled, parts, train_weeks[:-hold_out], demand.index, window)
    X_stop, y_stop, _ = make_sequences(scaled, parts, train_weeks[-hold_out:], demand.index, window)

    tf.keras.utils.set_random_seed(config["project"]["random_state"])
    model = build_lstm(config)
    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=settings["patience"],
                                                  restore_best_weights=True)
    history = model.fit(X_fit, y_fit, validation_data=(X_stop, y_stop), epochs=settings["epochs"],
                        batch_size=settings["batch_size"], callbacks=[early_stop], verbose=0)
    return model, scale, history.history


def lstm_fold_predictions(demand, parts, fold, config):
    model, scale, history = train_lstm(demand, parts, fold["train_weeks"], config)
    scaled = demand[parts] / scale
    X_pred, _, keys = make_sequences(scaled, parts, fold["predict_weeks"], demand.index, config["models"]["lstm"]["window"])
    frame = pd.DataFrame(keys, columns=["week", "part_name"])
    frame["LSTM"] = np.clip(model.predict(X_pred, verbose=0).ravel() * frame["part_name"].map(scale).values, 0, None)
    return frame, (model, scale), history


def lstm_forecast_ahead(bundle, history, future_weeks, config):
    """Recursive: each predicted week becomes input for the next."""
    model, scale = bundle
    window = config["models"]["lstm"]["window"]
    parts = list(history.columns)
    scaled = (history / scale[parts]).copy()
    for week in future_weeks:
        sequences = np.array([scaled[part].values[-window:] for part in parts])[..., np.newaxis]
        scaled.loc[week] = np.clip(model.predict(sequences, verbose=0).ravel(), 0, None)
    return (scaled.loc[future_weeks] * scale[parts]).clip(lower=0)
