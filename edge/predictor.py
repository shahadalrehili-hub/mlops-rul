import mlflow

from mlops.messages import messages_to_frame


class Predictor:
    def __init__(self, model_uri):
        self.model = mlflow.pyfunc.load_model(model_uri)

    def predict(self, page):
        df = messages_to_frame(page)
        return float(self.model.predict(df)[-1])
