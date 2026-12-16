"""Predict the remaining flights (RUL) of one engine from its history.

The model is a rul-release version from MLflow: a local folder inside the Docker image on the
edge (written by edge.fetch_model), or a models:/ address while testing on the Mac.
"""
import mlflow

from mlops.messages import messages_to_frame


class Predictor:
    def __init__(self, model_uri):
        self.model = mlflow.pyfunc.load_model(model_uri)

    def predict(self, page):
        """page: one engine's messages, oldest first. Returns flights left after the latest one."""
        df = messages_to_frame(page)
        return float(self.model.predict(df)[-1])
