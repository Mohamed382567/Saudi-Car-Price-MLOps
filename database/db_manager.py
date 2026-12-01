import sqlite3
import pandas as pd
import os
from pymongo import MongoClient
from dotenv import load_dotenv
from src.preprocessing import canonical_url, normalize_car_features

load_dotenv()
APP_ENV = os.getenv("APP_ENV", "local")
MONGO_URI = os.getenv("MONGO_URI")

DB_PATH = os.path.join('database', 'cars_warehouse.db')


def get_mongo_db():
    """Returns the MongoDB database object if in cloud mode."""
    if not MONGO_URI:
        raise ValueError("MONGO_URI environment variable is not set!")
    client = MongoClient(MONGO_URI)
    return client.saudi_cars_db


def init_db():
    """Initializes the SQLite database. (Used locally only)"""
    if APP_ENV == "cloud":
        print("ℹ️ Skipping SQLite init: Using MongoDB Atlas in the cloud.")
        return

    os.makedirs('database', exist_ok=True)
    schema_path = os.path.join('database', 'schema.sql')

    if not os.path.exists(schema_path):
        print(f"❌ Error: {schema_path} not found!")
        return

    with sqlite3.connect(DB_PATH) as conn:
        with open(schema_path, 'r') as f:
            conn.executescript(f.read())
    print("✅ Local SQLite database initialized successfully.")


def insert_stage1_data(all_data):
    """Inserts Phase 1 links. Deduplicates by canonical URL and injects is_trained=0 natively."""
    if APP_ENV == "cloud":
        db = get_mongo_db()
        for item in all_data:
            clean_link = canonical_url(item['Link'])
            if not clean_link:
                continue
            db.cars.update_one(
                {"url": clean_link},
                {"$setOnInsert": {
                    "price": item['Price'],
                    "full_text": item['Full_Text'],
                    "scraped_at": pd.Timestamp.now(),
                    "is_trained": 0
                }},
                upsert=True
            )
        print(f"✅ Cloud Phase 1: {len(all_data)} links processed via MongoDB.")
    else:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        for item in all_data:
            clean_link = canonical_url(item['Link'])
            if not clean_link:
                continue
            cursor.execute('''
                INSERT OR IGNORE INTO raw_cars (url, price, full_text, is_trained)
                VALUES (?, ?, ?, 0)
            ''', (clean_link, item['Price'], item['Full_Text']))
        conn.commit()
        conn.close()
        print(f"✅ Local Phase 1: {len(all_data)} links processed via SQLite.")


def get_links_to_scrape():
    """Returns URLs where brand info is missing."""
    if APP_ENV == "cloud":
        db = get_mongo_db()
        cursor = db.cars.find({"brand": {"$exists": False}}, {"url": 1})
        return [doc['url'] for doc in cursor]
    else:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT url FROM raw_cars WHERE brand IS NULL")
        links = [row[0] for row in cursor.fetchall()]
        conn.close()
        return links


def update_car_details(url, details):
    """Updates car record with full technical features."""
    if APP_ENV == "cloud":
        db = get_mongo_db()
        db.cars.update_one({"url": url}, {"$set": details})
    else:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        query = '''
            UPDATE raw_cars SET 
            brand = ?, model_name = ?, year = ?, exterior_color = ?, 
            interior_color = ?, origin = ?, fuel = ?, gear = ?, 
            cylinders = ?, condition = ?, engine_size = ?, mileage = ?, 
            drivetrain = ?, seats = ?, extension_clean = ?
            WHERE url = ?
        '''
        cursor.execute(query, (
            details.get('brand'), details.get('model_name'), details.get('year'),
            details.get('exterior_color'), details.get('interior_color'),
            details.get('origin'), details.get('fuel'), details.get('gear'),
            details.get('cylinders'), details.get('condition'), details.get('engine_size'),
            details.get('mileage'), details.get('drivetrain'), details.get('seats'),
            details.get('extension_clean'), url
        ))
        conn.commit()
        conn.close()


def migrate_csv_to_sql(csv_path):
    """Migrates legacy CSV data into the active database (SQLite or MongoDB)."""
    if not os.path.exists(csv_path):
        print(f"⚠️ Warning: {csv_path} not found. Skipping migration.")
        return

    df = pd.read_csv(csv_path)
    mapping = {
        'URL': 'url', 'Brand': 'brand', 'Model_Name': 'model_name', 'Year': 'year',
        'Exterior_Color': 'exterior_color', 'Interior_Color': 'interior_color',
        'Origin': 'origin', 'Fuel': 'fuel', 'Gear': 'gear', 'Cylinders': 'cylinders',
        'Condition': 'condition', 'Engine_Size': 'engine_size', 'Mileage': 'mileage',
        'Drivetrain': 'drivetrain', 'Seats': 'seats', 'Cash_Price': 'price',
        'Extension': 'extension_clean'
    }

    available_cols = [col for col in mapping.keys() if col in df.columns]
    df_refined = df[available_cols].rename(columns=mapping)

    if 'url' in df_refined.columns:
        df_refined['url'] = df_refined['url'].astype(str).apply(canonical_url)
        df_refined = df_refined.drop_duplicates(subset=['url'])

    df_refined = normalize_car_features(df_refined)
    df_refined['is_trained'] = 1

    if APP_ENV == "cloud":
        db = get_mongo_db()
        records = df_refined.to_dict(orient='records')
        if records:
            db.cars.insert_many(records)
            print(f"✅ Migrated {len(records)} records to MongoDB Atlas.")
    else:
        with sqlite3.connect(DB_PATH) as conn:
            df_refined.to_sql('raw_cars', conn, if_exists='append', index=False)
        print(f"✅ Migrated {len(df_refined)} records to Local SQLite.")


def get_untrained_count():
    """Returns the number of records where is_trained = 0 or missing."""
    if APP_ENV == "cloud":
        db = get_mongo_db()
        return db.cars.count_documents({
            "$or": [
                {"is_trained": 0},
                {"is_trained": {"$exists": False}}
            ]
        })
    else:
        if not os.path.exists(DB_PATH):
            return 0
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            return cursor.execute("SELECT COUNT(*) FROM raw_cars WHERE is_trained = 0").fetchone()[0]


def get_total_count():
    """Returns the total number of car records."""
    if APP_ENV == "cloud":
        db = get_mongo_db()
        return db.cars.count_documents({})
    else:
        if not os.path.exists(DB_PATH):
            return 0
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            return cursor.execute("SELECT COUNT(*) FROM raw_cars").fetchone()[0]


def is_db_empty():
    """Checks if the active database has no data."""
    return get_total_count() == 0


def mark_as_trained():
    """Marks only current untrained data as active after tuning phase."""
    if APP_ENV == "cloud":
        db = get_mongo_db()
        db.cars.update_many(
            {"$or": [{"is_trained": 0}, {"is_trained": {"$exists": False}}]},
            {"$set": {"is_trained": 1}}
        )
    else:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("UPDATE raw_cars SET is_trained = 1 WHERE is_trained = 0")
    print("✅ All target records safely marked as trained.")
