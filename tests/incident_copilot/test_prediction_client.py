
import httpx
import pytest

from incident_copilot.ingestion.prediction_client import (
    PredictionAPIClient,
    PredictionAPIError,
)


def make_response(
    mse=0.001,
    threshold=0.00035,
    prediction="Anomaly",
    is_anomaly=True,
):
    return {
        "results": [
            {
                "mse": mse,
                "threshold": threshold,
                "prediction": prediction,
                "is_anomaly": is_anomaly,
            }
        ],
        "sequence_count": 1,
    }


def make_client(handler):
    mock_transport = httpx.MockTransport(handler)

    http_client = httpx.Client(
        transport=mock_transport,
        base_url="http://test",
    )

    return PredictionAPIClient(client=http_client)


def test_successful_anomaly_prediction():
    def handler(request):
        return httpx.Response(
            200,
            json=make_response(),
        )

    client = make_client(handler)

    try:
        result = client.predict([[0.1] * 11 for _ in range(40)])

        assert result.is_anomaly is True
        assert result.prediction == "Anomaly"
        assert result.mse == 0.001
    finally:
        client._client.close()


def test_successful_normal_prediction():
    def handler(request):
        return httpx.Response(
            200,
            json=make_response(
                mse=0.0001,
                prediction="Normal",
                is_anomaly=False,
            ),
        )

    client = make_client(handler)

    try:
        result = client.predict([[0.1] * 11 for _ in range(40)])

        assert result.is_anomaly is False
        assert result.prediction == "Normal"
    finally:
        client._client.close()


def test_threshold_is_sent_when_provided():
    captured_payload = {}

    def handler(request):
        import json

        captured_payload.update(json.loads(request.content))

        return httpx.Response(
            200,
            json=make_response(),
        )

    client = make_client(handler)

    try:
        client.predict(
            [[0.1] * 11 for _ in range(40)],
            threshold=0.002,
        )

        assert captured_payload["threshold"] == 0.002
    finally:
        client._client.close()


def test_reject_inconsistent_prediction():
    def handler(request):
        return httpx.Response(
            200,
            json=make_response(
                mse=0.001,
                threshold=0.00035,
                prediction="Normal",
                is_anomaly=False,
            ),
        )

    client = make_client(handler)

    try:
        with pytest.raises(PredictionAPIError):
            client.predict([[0.1] * 11 for _ in range(40)])
    finally:
        client._client.close()


def test_reject_multiple_results_for_single_sequence():
    def handler(request):
        response = make_response()
        response["results"].append(response["results"][0])
        response["sequence_count"] = 2

        return httpx.Response(200, json=response)

    client = make_client(handler)

    try:
        with pytest.raises(PredictionAPIError):
            client.predict([[0.1] * 11 for _ in range(40)])
    finally:
        client._client.close()


def test_api_http_error():
    def handler(request):
        return httpx.Response(
            500,
            text="Internal Server Error",
        )

    client = make_client(handler)

    try:
        with pytest.raises(PredictionAPIError):
            client.predict([[0.1] * 11 for _ in range(40)])
    finally:
        client._client.close()
