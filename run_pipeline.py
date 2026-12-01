import asyncio
import os
import json
from pymongo import MongoClient
from database.db_manager import (
    init_db,
    migrate_csv_to_sql,
    is_db_empty,
    get_untrained_count,
    get_total_count
)
from scraper.engine import run_phase1, run_phase2
from src.tuning import run_tuner
from src.trainer import run_trainer

APP_ENV = os.getenv("APP_ENV", "local")
MONGO_URI = os.getenv("MONGO_URI")
TRAINING_THRESHOLD = 500
METADATA_PATH = 'models/pipeline_metadata.json'


def get_last_tuned_count_metadata():
    if APP_ENV == "cloud" and MONGO_URI:
        try:
            client = MongoClient(MONGO_URI)
            db = client.saudi_cars_db
            config = db.pipeline_config.find_one({"type": "tuning_state"})
            return config.get("last_tuned_count", 0) if config else 0
        except Exception as e:
            print(f"⚠️ Cloud Metadata Fetch Error: {e}")
            return 0
    else:
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, 'r') as f:
                metadata = json.load(f)
                return metadata.get("last_tuned_count", 0)
        return 0


def update_last_tuned_count_metadata(total_count):
    if APP_ENV == "cloud" and MONGO_URI:
        try:
            client = MongoClient(MONGO_URI)
            db = client.saudi_cars_db
            db.pipeline_config.update_one(
                {"type": "tuning_state"},
                {"$set": {"last_tuned_count": total_count}},
                upsert=True
            )
            print(f"📡 Cloud Metadata Updated: New base count is {total_count}")
        except Exception as e:
            print(f"⚠️ Cloud Metadata Update Error: {e}")
    else:
        if not os.path.exists('models'):
            os.makedirs('models')
        with open(METADATA_PATH, 'w') as f:
            json.dump({"last_tuned_count": total_count}, f)
        print(f"🏠 Local Metadata Updated: New base count is {total_count}")


async def start_mlops_pipeline():
    print("🛠️  Step 1: Initializing database...")
    init_db()

    csv_path = 'data/raw/final_cleaned_scraped_cars.csv'
    if is_db_empty() and os.path.exists(csv_path):
        print("📂 DB is empty. Migrating legacy CSV data...")
        migrate_csv_to_sql(csv_path)
    else:
        print("✅ Skipping migration: Database already populated.")

    print("🕷️ Step 3: Checking Syarah.com for new listings...")
    await run_phase1(pages=12)

    print("🔍 Step 4: Fetching technical details for new entries...")
    run_phase2()

    new_data_count = get_untrained_count()
    total_count = get_total_count()
    print(f"📊 New untrained records found: {new_data_count} (Total DB: {total_count})")

    if new_data_count >= TRAINING_THRESHOLD:
        print(f"🧪 Training threshold reached ({TRAINING_THRESHOLD}). Evaluating tuning trigger...")
        last_tuned_count = get_last_tuned_count_metadata()
        increase_ratio = (total_count - last_tuned_count) / last_tuned_count if last_tuned_count > 0 else 1.0

        if increase_ratio >= 0.5:
            print(f"📈 Growth of {increase_ratio:.1%} detected. Triggering Optuna Hyperparameter Tuner...")
            run_tuner()
            update_last_tuned_count_metadata(total_count)
        else:
            print(f"ℹ️ Growth ({increase_ratio:.1%}) is below 50%. Skipping Tuner, using stable baseline parameters.")

        run_trainer()
        print("🚀 Model successfully updated and logged to DagsHub/MLflow.")
    else:
        print(f"😴 Insufficient new data ({new_data_count}/{TRAINING_THRESHOLD}). Skipping training cycle.")

    print("🏁 Pipeline execution complete!")


if __name__ == "__main__":
    dagshub_token = os.getenv("MLFLOW_TRACKING_PASSWORD")
    if dagshub_token:
        os.environ["DAGSHUB_USER_TOKEN"] = dagshub_token
        os.environ["DAGSHUB_CLIENT_TOKEN"] = dagshub_token
        print("🔑 Globally injected DagsHub Tokens into environment before orchestrating pipeline.")

    asyncio.run(start_mlops_pipeline())
