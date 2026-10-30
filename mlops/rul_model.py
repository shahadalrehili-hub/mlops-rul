"""One model version = the LightGBM booster + the preprocessing pipeline fitted with it.

MLflow stores both files as artifacts of one model, so they are always loaded, deployed
and rolled back together. MLflow logs this file as code ("models from code"), not as a pickle.
"""
import mlflow
import numpy as np
import pandas as pd


class RulModel(mlflow.pyfunc.PythonModel):
    """Predicts remaining useful life (flights) for every row of a sensor table."""

    def load_context(self, context):
        import joblib
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=context.artifacts["booster"])
        self.pipe = joblib.load(context.artifacts["pipeline"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        """model_input: columns unit, cycle, op1-op3, s1-s21; rows of one or more engines.
        The model needs each engine's earlier flights too (30-flight windows)."""
        from p7 import data as D

        ordered = model_input.sort_values(["unit", "cycle"], kind="stable")
        windows, _ = self.pipe.transform(ordered.reset_index(drop=True))
        pred = np.clip(self.booster.predict(D.window_features(windows)), 0, None)
        # return predictions in the caller's row order
        return pd.Series(pred, index=ordered.index).reindex(model_input.index).to_numpy()


mlflow.models.set_model(RulModel())
