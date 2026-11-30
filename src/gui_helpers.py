"""
src/gui_helpers.py  -  The non-visual logic behind the GUI.
Owner: ESHAL  (GitHub Step 7)

Keeping the logic here (separate from the windows/buttons code) means:
  * it can be tested without opening a window
  * the GUI file stays short and easy to read

Flow when the user presses "Predict":
  1. read the text from every input box            (step5_gui_app.py)
  2. validate_inputs()  -> convert to numbers, check ranges
  3. make_input_frame() -> build a 1-row DataFrame with the SAME columns
                           the model was trained on
  4. predict()          -> the saved Pipeline does the preprocessing
                           (imputation, scaling, one-hot) and the model
                           returns the class + probability of each class
"""
import json

import joblib
import numpy as np
import pandas as pd

import config

BINARY_LABELS = {"Absent (0)": 0.0, "Present (1)": 1.0}


def fmt_number(v):
    """Readable number for an input box: 6217760.4 instead of 6.21776e+06."""
    v = float(v)
    if v == int(v):
        return str(int(v))
    return f"{v:.1f}"


def fmt_hint(v):
    """Readable number for the range hint: 1,012,050 instead of 1.01205e+06."""
    v = float(v)
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:g}"


def load_model_and_metadata():
    if not config.BEST_MODEL_PATH.exists() or not config.METADATA_PATH.exists():
        raise FileNotFoundError(
            "No trained model found. Run step3_train.py before the GUI.")
    model = joblib.load(config.BEST_MODEL_PATH)
    meta = json.loads(config.METADATA_PATH.read_text())
    return model, meta


def feature_order(meta):
    return ([f["name"] for f in meta["numeric_features"]] +
            [f["name"] for f in meta["categorical_features"]])


def default_values(meta):
    """Sensible starting values: median (numbers) / most frequent (text)."""
    vals = {}
    for f in meta["numeric_features"]:
        v = f["median"]
        if f["is_binary"]:
            vals[f["name"]] = "Present (1)" if round(v) == 1 else "Absent (0)"
        elif f["is_integer"]:
            vals[f["name"]] = str(int(round(v)))
        else:
            vals[f["name"]] = fmt_number(v)
    for f in meta["categorical_features"]:
        vals[f["name"]] = f["most_frequent"]
    return vals


def validate_inputs(raw, meta):
    """raw = {feature: text typed/selected by the user}.
    Returns (clean_values, errors, warnings).
    Empty boxes are allowed -> treated as 'unknown' and filled by the
    model's imputer (median / most frequent of the training data)."""
    clean, errors, warnings = {}, [], []
    for f in meta["numeric_features"]:
        name, text = f["name"], str(raw.get(f["name"], "")).strip()
        if text == "":
            clean[name] = np.nan
            warnings.append(f"{name} is empty -> the training median will be used.")
            continue
        if f["is_binary"] and text in BINARY_LABELS:
            clean[name] = BINARY_LABELS[text]
            continue
        try:
            value = float(text)
        except ValueError:
            errors.append(f"{name}: '{text}' is not a number.")
            continue
        if f["is_binary"] and value not in (0.0, 1.0):
            errors.append(f"{name} must be 0 or 1.")
            continue
        if value < f["min"] or value > f["max"]:
            warnings.append(f"{name} = {fmt_hint(value)} is outside the training range "
                            f"[{fmt_hint(f['min'])}, {fmt_hint(f['max'])}] - prediction may be less reliable.")
        clean[name] = value
    for f in meta["categorical_features"]:
        name, text = f["name"], str(raw.get(f["name"], "")).strip()
        if text == "":
            clean[name] = np.nan
            warnings.append(f"{name} is empty -> the most frequent value will be used.")
        else:
            if text not in f["categories"]:
                warnings.append(f"{name} = '{text}' was not seen in training (it will be ignored).")
            clean[name] = text
    return clean, errors, warnings


def make_input_frame(clean, meta):
    """One-row DataFrame with the exact training column order."""
    row = {c: [clean.get(c, np.nan)] for c in feature_order(meta)}
    df = pd.DataFrame(row)
    for f in meta["numeric_features"]:
        df[f["name"]] = pd.to_numeric(df[f["name"]], errors="coerce")
    for f in meta["categorical_features"]:
        df[f["name"]] = df[f["name"]].astype("object")
    return df


def predict(model, meta, raw):
    """Full prediction. Returns dict with label, probabilities, warnings
    or raises ValueError with all input errors."""
    clean, errors, warnings = validate_inputs(raw, meta)
    if errors:
        raise ValueError("\n".join(errors))
    X = make_input_frame(clean, meta)
    label = str(model.predict(X)[0])
    probs = {}
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[0]
        probs = {str(c): float(v) for c, v in zip(model.classes_, p)}
    return {"label": label, "probabilities": probs, "warnings": warnings}


def row_to_raw(row, meta):
    """Convert one row of test.csv into GUI text values (for the demo button)."""
    raw = {}
    for f in meta["numeric_features"]:
        v = pd.to_numeric(row.get(f["name"], np.nan), errors="coerce")
        if pd.isna(v):
            raw[f["name"]] = ""
        elif f["is_binary"]:
            raw[f["name"]] = "Present (1)" if v == 1 else "Absent (0)"
        elif f["is_integer"]:
            raw[f["name"]] = str(int(v))
        else:
            raw[f["name"]] = fmt_number(v)
    for f in meta["categorical_features"]:
        v = row.get(f["name"], np.nan)
        raw[f["name"]] = "" if pd.isna(v) else str(v).strip()
    return raw