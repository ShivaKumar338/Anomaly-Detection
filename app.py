
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from incident_copilot.api import router as incident_router
from incident_copilot.api import set_prediction_function
from incident_copilot.storage.database import initialize_database

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "lstm_autoencoder_model.keras"

DEFAULT_THRESHOLD = 0.000350

FEATURES = [
    "cpu_r",
    "load_1",
    "load_5",
    "mem_u",
    "disk_q",
    "disk_r",
    "disk_w",
    "disk_u",
    "eth1_fi",
    "eth1_fo",
    "tcp_timeouts",
]

SEQUENCE_LENGTH = 40


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize application resources during startup.
    """
    initialize_database()
    yield


app = FastAPI(
    title="SMD Anomaly Prediction API",
    description="ML Anomaly Detection and Incident Management API",
    version="1.0.0",
    lifespan=lifespan,
)

# Existing static frontend
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)

# Incident management API
app.include_router(incident_router)

# Existing ML model
model = None


class PredictionRequest(BaseModel):
    sequence: list[list[float]]
    threshold: float | None = DEFAULT_THRESHOLD


def load_model():
    """
    Load the trained LSTM Autoencoder model.
    """
    global model

    if model is not None:
        return model

    # Compatibility patch for models serialized with an older Keras setup.
    import tensorflow as tf
    from keras.src.initializers import random_initializers

    original_glorot_uniform_init = (
        random_initializers.GlorotUniform.__init__
    )

    def compatible_glorot_uniform_init(
        self,
        *args,
        seed=None,
        input_axes=None,
        output_axes=None,
        **kwargs,
    ):
        original_glorot_uniform_init(self, seed=seed)

    random_initializers.GlorotUniform.__init__ = (
        compatible_glorot_uniform_init
    )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    return model


def validate_sequence(sequence: list[list[float]]) -> np.ndarray:
    """
    Validate a 40-row sequence containing 11 features.
    """
    if not isinstance(sequence, list) or len(sequence) != SEQUENCE_LENGTH:
        raise ValueError(
            f"sequence must contain exactly {SEQUENCE_LENGTH} rows"
        )

    values = []

    for row_index, row in enumerate(sequence):
        if not isinstance(row, list) or len(row) != len(FEATURES):
            raise ValueError(
                f"row {row_index} must contain exactly "
                f"{len(FEATURES)} values"
            )

        try:
            values.append(
                [float(value) for value in row]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"row {row_index} contains a non-numeric value"
            ) from exc

    array = np.asarray(
        values,
        dtype=np.float32,
    )

    if not np.isfinite(array).all():
        raise ValueError(
            "sequence contains NaN or infinite values"
        )

    return array


def predict_sequences(
    sequences: list[np.ndarray],
    threshold: float,
) -> list[dict[str, Any]]:
    """
    Run batch inference using the LSTM Autoencoder.

    Accepts multiple 40-row windows in one batch.
    """
    loaded_model = load_model()

    batch = np.asarray(
        sequences,
        dtype=np.float32,
    )

    reconstructed = loaded_model.predict(
        batch,
        verbose=0,
    )

    flat_input = batch.reshape(
        (batch.shape[0], -1)
    )

    mse = np.mean(
        np.square(reconstructed - flat_input),
        axis=1,
    )

    predictions = (
        mse > threshold
    ).astype(int)

    return [
        {
            "mse": float(score),
            "threshold": float(threshold),
            "prediction": (
                "Anomaly" if int(label) else "Normal"
            ),
            "is_anomaly": bool(int(label)),
        }
        for score, label in zip(mse, predictions)
    ]


# ============================================================
# INCIDENT API - ML FUNCTION REGISTRATION
# ============================================================

set_prediction_function(
    predict_sequences,
    DEFAULT_THRESHOLD,
)


# ============================================================
# EXISTING FRONTEND
# ============================================================

@app.get("/")
def index():
    return FileResponse(
        BASE_DIR / "templates" / "index.html"
    )


# ============================================================
# EXISTING ML API
# ============================================================

@app.get("/api/schema")
def schema():
    return {
        "features": FEATURES,
        "sequence_length": SEQUENCE_LENGTH,
        "input_shape": [
            SEQUENCE_LENGTH,
            len(FEATURES),
        ],
        "default_threshold": DEFAULT_THRESHOLD,
        "model_output_shape": [
            SEQUENCE_LENGTH * len(FEATURES)
        ],
        "prediction": (
            "is_anomaly = mean("
            "(reconstruction - sequence.flatten())^2"
            ") > threshold"
        ),
        "csv_columns": FEATURES + [
            "timestamp",
            "label",
        ],
    }


@app.post("/api/predict")
def predict_json(payload: PredictionRequest):
    try:
        threshold = float(
            payload.threshold
            if payload.threshold is not None
            else DEFAULT_THRESHOLD
        )

        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError(
                "threshold must be a non-negative finite number"
            )

        array = validate_sequence(
            payload.sequence
        )

        result = predict_sequences(
            [array],
            threshold,
        )[0]

        return {
            "results": [result],
            "sequence_count": 1,
        }

    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={"error": str(exc)},
        )

    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            status_code=500,
            content={
                "error": f"Prediction failed: {exc}"
            },
        )


@app.post("/api/predict-upload")
def predict_upload(
    file: UploadFile = File(...),  # noqa: B008
    step: int = Form(10),
    threshold: float = Form(DEFAULT_THRESHOLD),
):
    try:
        if step < 1:
            raise ValueError(
                "step must be at least 1"
            )

        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError(
                "threshold must be a non-negative finite number"
            )

        text = file.file.read().decode(
            "utf-8-sig"
        )

        frame = pd.read_csv(
            io.StringIO(text)
        )

        missing = [
            feature
            for feature in FEATURES
            if feature not in frame.columns
        ]

        if missing:
            raise ValueError(
                "Missing required CSV columns: "
                + ", ".join(missing)
            )

        rows = (
            frame[FEATURES]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float32)
        )

        if len(rows) < SEQUENCE_LENGTH:
            raise ValueError(
                f"CSV must contain at least "
                f"{SEQUENCE_LENGTH} rows; got {len(rows)}"
            )

        if not np.isfinite(rows).all():
            raise ValueError(
                "CSV contains NaN or non-numeric feature values"
            )

        possible_starts = list(
            range(
                0,
                len(rows) - SEQUENCE_LENGTH + 1,
                step,
            )
        )

        starts = possible_starts[:500]

        sequences = [
            rows[start:start + SEQUENCE_LENGTH]
            for start in starts
        ]

        results = predict_sequences(
            sequences,
            threshold,
        )

        for start, result in zip(starts, results):
            result["start_row"] = int(start)
            result["end_row"] = int(
                start + SEQUENCE_LENGTH - 1
            )

        return {
            "results": results,
            "sequence_count": len(results),
            "step": step,
            "truncated": len(possible_starts) > 500,
        }

    except (
        UnicodeDecodeError,
        pd.errors.ParserError,
        ValueError,
    ) as exc:
        return JSONResponse(
            status_code=400,
            content={"error": str(exc)},
        )

    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            status_code=500,
            content={
                "error": f"Prediction failed: {exc}"
            },
        )


@app.get("/api/sample")
def sample():
    sample_path = (
        BASE_DIR
        / "data"
        / "mac-1-1_filtered-test.csv"
    )

    if not sample_path.exists():
        return JSONResponse(
            status_code=404,
            content={
                "error": "Sample CSV was not found"
            },
        )

    frame = pd.read_csv(sample_path)

    return {
        "features": FEATURES,
        "sequence": (
            frame.iloc[:SEQUENCE_LENGTH][FEATURES]
            .to_numpy()
            .tolist()
        ),
    }


@app.get("/api/random-text")
def random_text():
    text_path = (
        BASE_DIR
        / "data"
        / "random_40_rows.txt"
    )

    if not text_path.exists():
        return JSONResponse(
            status_code=404,
            content={
                "error": "Random 40-row text file was not found"
            },
        )

    try:
        sequence = [
            [
                float(value)
                for value in line.split(",")
            ]
            for line in text_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if len(sequence) != SEQUENCE_LENGTH:
            raise ValueError(
                f"Random text file must contain "
                f"{SEQUENCE_LENGTH} rows"
            )

        if any(
            len(row) != len(FEATURES)
            for row in sequence
        ):
            raise ValueError(
                f"Each random text row must contain "
                f"{len(FEATURES)} values"
            )

        if not np.isfinite(
            np.asarray(sequence, dtype=np.float32)
        ).all():
            raise ValueError(
                "Random text file contains NaN or infinite values"
            )

    except (
        UnicodeDecodeError,
        ValueError,
    ) as exc:
        return JSONResponse(
            status_code=400,
            content={"error": str(exc)},
        )

    return {
        "features": FEATURES,
        "sequence": sequence,
    }


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        reload=False,
    )
