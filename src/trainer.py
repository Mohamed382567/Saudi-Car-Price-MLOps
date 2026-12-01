import sqlite3
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import json
import os
import mlflow
import mlflow.xgboost
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from src.preprocessing import create_preprocessor, clean_dataframe, normalize_car_features, canonical_url
from pymongo import MongoClient

# Environment Setup
APP_ENV = os.getenv("APP_ENV", "local")
MONGO_URI = os.getenv("MONGO_URI")
DB_PATH = 'database/cars_warehouse.db'


def load_data_from_db():
    """
    Fetches ALL valid priced records cumulatively from MongoDB Atlas (Cloud) or SQLite (Local),
    applies the shared feature normalization pipeline, and deduplicates by canonical URL.
    """
    if APP_ENV == "cloud":
        print("🌐 Connecting to MongoDB Atlas for cumulative training data...")
        client = MongoClient(MONGO_URI)
        db = client.saudi_cars_db
        df = pd.DataFrame(list(db.cars.find({"price": {"$ne": None}})))
        if not df.empty and '_id' in df.columns:
            df = df.drop(columns=['_id'])
    else:
        print("🏠 Connecting to local SQLite for cumulative training data...")
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql("SELECT * FROM raw_cars WHERE price IS NOT NULL ORDER BY id ASC", conn)
        conn.close()

    if df.empty:
        return df

    df = normalize_car_features(df)

    if 'url' in df.columns:
        df['canonical_url'] = df['url'].apply(canonical_url)
        df = df.drop_duplicates(subset=['canonical_url'], keep='last').reset_index(drop=True)

    print(f"🎯 Loaded {len(df)} unique cumulative records with unified normalization.")
    return df


def get_all_metrics(y_train_real, y_train_pred, y_test_real, y_test_pred):
    return {
        'Train_R2_Score': r2_score(y_train_real, y_train_pred) * 100,
        'Test_R2_Score': r2_score(y_test_real, y_test_pred) * 100,
        'Train_MAE_SAR': mean_absolute_error(y_train_real, y_train_pred),
        'Test_MAE_SAR': mean_absolute_error(y_test_real, y_test_pred),
        'Train_RMSE_SAR': np.sqrt(mean_squared_error(y_train_real, y_train_pred)),
        'Test_RMSE_SAR': np.sqrt(mean_squared_error(y_test_real, y_test_pred))
    }


def run_trainer():
    print("🚀 Training Final Model (Cumulative + Leak-Free Group Split)...")

    dagshub_token = os.getenv("MLFLOW_TRACKING_PASSWORD")
    if dagshub_token:
        os.environ["DAGSHUB_USER_TOKEN"] = dagshub_token
        os.environ["DAGSHUB_CLIENT_TOKEN"] = dagshub_token
        print("🔑 DagsHub Token successfully injected into Trainer.")

    from src.tuning import setup_dagshub
    setup_dagshub()
    mlflow.set_experiment("Final_Model_Production")

    with mlflow.start_run(run_name="XGB_Cumulative_Clean_Pipeline"):
        raw_df = load_data_from_db()
        if raw_df.empty:
            print("😴 No data available for training. Exiting trainer.")
            return

        df = clean_dataframe(raw_df)
        print(f"🧹 Clean training dataset size: {len(df)} rows.")

        params = {
            'n_estimators': 2000,
            'learning_rate': 0.05,
            'max_depth': 4,
            'min_child_weight': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_lambda': 10,
            'random_state': 42,
            'tree_method': 'hist',
            'early_stopping_rounds': 50
        }

        params_path = 'models/best_params.json'
        optuna_params = {}
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                optuna_params = json.load(f)
                print(f"📝 Optimized parameters loaded from local cache: {params_path}")
        else:
            try:
                print("🔍 Querying DagsHub Model Registry to fetch current Production hyper-parameters...")
                from mlflow.tracking import MlflowClient
                client = MlflowClient()
                model_version = client.get_model_version_by_alias("Saudi_Car_Price_Predictor", "production")
                prod_run_data = client.get_run(model_version.run_id).data
                for k, v in prod_run_data.params.items():
                    if k in params:
                        optuna_params[k] = type(params[k])(v)
                if optuna_params:
                    print("🎯 Successfully retrieved optimized hyper-parameters from DagsHub Cloud!")
            except Exception as cloud_err:
                print(f"ℹ️ Cloud parameter fetch skipped or unavailable ({cloud_err}).")

        if optuna_params:
            params.update(optuna_params)

        groups = df['canonical_url'] if 'canonical_url' in df.columns else df.index.astype(str)

        drop_cols = ['id', 'url', 'canonical_url', 'price', 'full_text', 'scraped_at', 'is_trained', 'extension']
        X = df.drop(columns=drop_cols, errors='ignore')
        y = np.log1p(df['price'])

        # 1. Split 85% (Train + Val) vs 15% (Holdout Test) grouped by ad URL
        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        train_val_idx, test_idx = next(gss_test.split(X, y, groups=groups))

        X_train_val, y_train_val = X.iloc[train_val_idx], y.iloc[train_val_idx]
        groups_train_val = groups.iloc[train_val_idx]
        X_test_raw, y_test = X.iloc[test_idx], y.iloc[test_idx]

        # 2. Split Train (~70%) vs Val (~15%) for early stopping
        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
        train_idx, val_idx = next(gss_val.split(X_train_val, y_train_val, groups=groups_train_val))

        X_train_raw, y_train = X_train_val.iloc[train_idx], y_train_val.iloc[train_idx]
        X_val_raw, y_val = X_train_val.iloc[val_idx], y_train_val.iloc[val_idx]

        # Preprocessing fit ONLY on X_train
        preprocessor = create_preprocessor()
        X_train = preprocessor.fit_transform(X_train_raw)
        X_val = preprocessor.transform(X_val_raw)
        X_test = preprocessor.transform(X_test_raw)

        # Initialize and Fit using strictly separate X_val for early stopping
        final_model = xgb.XGBRegressor(**params)
        final_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        # Evaluation on completely unseen Holdout Test Set
        y_test_pred = np.expm1(final_model.predict(X_test))
        y_test_real = np.expm1(y_test)
        y_train_pred = np.expm1(final_model.predict(X_train))
        y_train_real = np.expm1(y_train)

        metrics = get_all_metrics(y_train_real, y_train_pred, y_test_real, y_test_pred)
        metrics['Total_Clean_Records'] = len(df)

        # --- [ARTIFACTS & REGISTRATION] ---
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        if not os.path.exists('models'):
            os.makedirs('models')
        joblib.dump(final_model, 'models/car_price_model.pkl')
        joblib.dump(preprocessor, 'models/preprocessor.pkl')

        mlflow.log_artifact("models/preprocessor.pkl", artifact_path="car_price_model_prod")
        mlflow.xgboost.log_model(
            xgb_model=final_model,
            artifact_path="car_price_model_prod",
            registered_model_name="Saudi_Car_Price_Predictor"
        )

        # --- [DB COUNTER UPDATE] ---
        trained_urls = df['url'].dropna().tolist() if 'url' in df.columns else []
        try:
            if APP_ENV == "cloud" and MONGO_URI and trained_urls:
                client = MongoClient(MONGO_URI)
                db = client.saudi_cars_db
                update_result = db.cars.update_many(
                    {
                        "url": {"$in": trained_urls},
                        "$or": [{"is_trained": 0}, {"is_trained": {"$exists": False}}]
                    },
                    {"$set": {"is_trained": 1}}
                )
                print(f"🌐 Cloud: Marked {update_result.modified_count} newly trained cars as trained.")
            elif trained_urls:
                conn = sqlite3.connect(DB_PATH)
                conn.executemany(
                    "UPDATE raw_cars SET is_trained = 1 WHERE url = ? AND is_trained = 0",
                    [(u,) for u in trained_urls]
                )
                conn.commit()
                conn.close()
                print("🏠 Local: Marked newly trained cars as trained in SQLite.")
        except Exception as e:
            print(f"⚠️ Database Update Warning: {e}")

        print("\n📊 Final Leak-Free Performance Report:")
        print(f"✅ Train R2 Score: {metrics['Train_R2_Score']:.2f}% | MAE: {metrics['Train_MAE_SAR']:,.0f} SAR")
        print(f"✅ Holdout Test R2 Score: {metrics['Test_R2_Score']:.2f}% | MAE: {metrics['Test_MAE_SAR']:,.0f} SAR")
        print(f"📉 Holdout Test RMSE: {metrics['Test_RMSE_SAR']:,.2f} SAR")


if __name__ == "__main__":
    run_trainer()
