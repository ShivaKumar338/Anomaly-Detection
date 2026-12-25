
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PredictionAPIError(RuntimeError):
    """Raised when communication with the ML prediction API fails."""


class PredictionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mse: float = Field(ge=0)
    threshold: float = Field(gt=0)
    prediction: Literal["Normal", "Anomaly"]
    is_anomaly: bool

    @model_validator(mode="after")
    def validate_prediction_consistency(self):
        if self.is_anomaly != (self.prediction == "Anomaly"):
            raise ValueError("prediction and is_anomaly are inconsistent")

        if self.is_anomaly != (self.mse > self.threshold):
            raise ValueError("prediction does not match MSE and threshold")

        return self


class PredictionAPIResponse(BaseModel):
    """Response format returned by the existing ML prediction API."""

    model_config = ConfigDict(extra="forbid")

    results: list[PredictionResult] = Field(min_length=1)
    sequence_count: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_response_consistency(self):
        if self.sequence_count != len(self.results):
            raise ValueError(
                "sequence_count does not match the number of results"
            )
        return self


class PredictionAPIClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:5000",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ):
        self._owns_client = client is None

        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
        )

    def predict(
        self,
        sequence: list[list[float]],
        threshold: float | None = None,
    ) -> PredictionResult:
        payload = {"sequence": sequence}

        if threshold is not None:
            payload["threshold"] = threshold

        try:
            response = self._client.post(
                "/api/predict",
                json=payload,
            )
            response.raise_for_status()

            api_response = PredictionAPIResponse.model_validate(
                response.json()
            )

            if len(api_response.results) != 1:
                raise ValueError(
                    "Expected exactly one prediction for one sequence"
                )

            return api_response.results[0]

        except httpx.HTTPStatusError as exc:
            raise PredictionAPIError(
                f"ML API returned HTTP {exc.response.status_code}: "
                f"{exc.response.text[:500]}"
            ) from exc

        except httpx.RequestError as exc:
            raise PredictionAPIError(
                f"Could not communicate with ML API: {exc}"
            ) from exc

        except ValueError as exc:
            raise PredictionAPIError(
                f"ML API returned an invalid response: {exc}"
            ) from exc

    def close(self):
        if self._owns_client:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
