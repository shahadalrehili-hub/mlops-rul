"""Ask the model: how many flights does this engine have left?

The model is the MLflow model that Jenkins promoted to 'production'. Here it is loaded from any
MLflow address: models:/rul-lightgbm@production while testing on the Mac, or a folder inside the
Docker image on the edge (so the edge never needs to reach MLflow).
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
