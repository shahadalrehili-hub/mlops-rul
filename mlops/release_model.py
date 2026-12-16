"""MLflow pyfunc wrapper for a release folder (model-from-code).

The release folder holds deployed.json, the model file (LightGBM or XGBoost) and its fitted
pipeline, plus the monitor. predict() takes sensor messages as a table and returns RUL per row.
"""
import mlflow
import numpy as np
import pandas as pd


class ReleaseModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from p7 import models as M

        self.model = M.load_deployed(context.artifacts["release"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        df = model_input.sort_values(["unit", "cycle"])
        predictions = np.clip(self.model.predict_df(df), 0, None)
        return pd.Series(predictions, index=df.index).reindex(model_input.index).to_numpy()


mlflow.models.set_model(ReleaseModel())
