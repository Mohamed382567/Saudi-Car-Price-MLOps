import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()
db = MongoClient(os.getenv("MONGO_URI")).saudi_cars_db
docs = list(db.cars.find({}, {"_id": 1, "url": 1, "brand": 1}))

seen = set()
del_ids = []
# نعطي الأولوية للسجل المكتمل الذي يحتوي على brand
docs_sorted = sorted(docs, key=lambda x: 1 if x.get("brand") else 0, reverse=True)

for d in docs_sorted:
    clean_u = str(d.get("url", "")).split("#")[0].split("?")[0].strip()
    if clean_u in seen:
        del_ids.append(d["_id"])
    else:
        seen.add(clean_u)
        db.cars.update_one({"_id": d["_id"]}, {"$set": {"url": clean_u}})

res = db.cars.delete_many({"_id": {"$in": del_ids}})
print(f"Deleted {res.deleted_count} duplicates. Unique cars remaining: {len(seen)}")
