import joblib
import pandas as pd
import numpy as np
import os
from src.preprocessing import normalize_car_features


class CarPredictor:
    """
    Unified class to handle car price predictions.
    Bridges raw UI/API input and the trained XGBoost model using shared normalization.
    """
    def __init__(self, model_path='models/car_price_model.pkl', preprocessor_path='models/preprocessor.pkl'):
        if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
            raise FileNotFoundError(
                f"Critical artifacts missing: Check {model_path} or {preprocessor_path}. "
                "Ensure the training pipeline or model sync has completed successfully."
            )

        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)

    def predict(self, raw_input_dict):
        """
        Full inference cycle: Raw Input -> Shared Normalization -> Transformation -> Prediction -> Inverse Log.
        """
        df = pd.DataFrame([raw_input_dict])
        df = normalize_car_features(df)

        if 'extension' in df.columns:
            df.drop(columns=['extension'], inplace=True)

        try:
            processed_features = self.preprocessor.transform(df)
        except Exception as e:
            return {"error": f"Feature mismatch or Preprocessing failure: {str(e)}"}

        log_prediction = self.model.predict(processed_features)
        final_price = np.expm1(log_prediction)[0]

        return round(float(final_price), 2)


if __name__ == "__main__":
    sample_car = {
        "brand": "Toyota",
        "model_name": "Camry",
        "year": 2023,
        "mileage": "15,000 KM",
        "gear": "Automatic",
        "fuel": "Gasoline",
        "extension": "Full Option",
        "origin": "Saudi",
        "drivetrain": "FWD",
        "cylinders": "4",
        "engine_size": "2.5",
        "seats": 5,
        "condition": "used",
        "exterior_color": "White",
        "interior_color": "Beige"
    }

    try:
        predictor = CarPredictor()
        result = predictor.predict(sample_car)
        print(f"💰 Predicted Price: {result} SAR")
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
