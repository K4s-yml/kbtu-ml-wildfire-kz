"""MLflow pyfunc wrapper: registered model = calibrated LightGBM + risk thresholds."""
import joblib
import mlflow.pyfunc
import pandas as pd

from wildfire.model_utils import risk_level


class WildfirePyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        p = self.bundle.predict_proba(pd.DataFrame(model_input))
        return pd.DataFrame({"probability": p, "risk_level": risk_level(p, self.bundle.thresholds)})
