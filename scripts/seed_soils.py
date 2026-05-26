"""Seed Indian soil types into Supabase"""
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

SOILS = [
    {
        "name": "red_laterite",
        "name_local": "ಕೆಂಪು ಮಣ್ಣು / लाल मिट्टी",
        "states": ["Karnataka", "Tamil Nadu", "Kerala", "Goa", "Andhra Pradesh"],
        "texture": "Sandy to sandy loam",
        "ph_min": 5.5, "ph_max": 6.5,
        "nitrogen_status": "low", "phosphorus_status": "low",
        "potassium_status": "medium", "organic_carbon_status": "low",
        "organic_amendments": [
            "Lime 200 kg/acre every 3 years",
            "Green manure with Sunnhemp",
            "Rock phosphate 100 kg/acre",
            "Vermicompost 2.5 ton/acre"
        ],
        "water_management": "Well-drained. Contour bunding for moisture conservation.",
        "characteristics": "Acidic, rich in iron, poor water retention. Good for millets, groundnut, pulses."
    },
    {
        "name": "black_cotton",
        "name_local": "ಕಪ್ಪು ಮಣ್ಣು / काली मिट्टी",
        "states": ["Maharashtra", "Karnataka", "Madhya Pradesh", "Gujarat", "Telangana", "Rajasthan"],
        "texture": "Heavy clay",
        "ph_min": 7.5, "ph_max": 8.5,
        "nitrogen_status": "low", "phosphorus_status": "medium",
        "potassium_status": "high", "organic_carbon_status": "medium",
        "organic_amendments": [
            "FYM 5 ton/acre yearly",
            "Gypsum 500 kg/acre for sodic soils",
            "Green manure with Sunnhemp"
        ],
        "water_management": "Swells wet, cracks dry. Broad bed and furrow system recommended.",
        "characteristics": "Self-mulching, high water retention when wet. Best for cotton, jowar, soybean, sunflower."
    },
    {
        "name": "alluvial",
        "name_local": "जलोढ़ मिट्टी",
        "states": ["Punjab", "Haryana", "Uttar Pradesh", "Bihar", "West Bengal", "Assam"],
        "texture": "Sandy loam to clay loam",
        "ph_min": 7.0, "ph_max": 8.0,
        "nitrogen_status": "low", "phosphorus_status": "medium",
        "potassium_status": "high", "organic_carbon_status": "low",
        "organic_amendments": [
            "FYM 10 ton/acre",
            "Sesbania green manure before rice",
            "Azotobacter + PSB biofertilizers"
        ],
        "water_management": "Generally well irrigated. Canal/tubewell systems.",
        "characteristics": "Most fertile Indian soil. Found in Indo-Gangetic plains. Supports all crops."
    },
    {
        "name": "sandy",
        "name_local": "बालू / रेतीली मिट्टी",
        "states": ["Rajasthan", "Gujarat", "Haryana", "Punjab"],
        "texture": "Sandy",
        "ph_min": 7.0, "ph_max": 8.5,
        "nitrogen_status": "low", "phosphorus_status": "low",
        "potassium_status": "low", "organic_carbon_status": "very_low",
        "organic_amendments": [
            "FYM 10 ton/acre — critical for water retention",
            "Mulching essential — reduce evaporation",
            "Tank silt application 5 ton/acre"
        ],
        "water_management": "Very poor water retention. Drip irrigation essential. Mulch heavily.",
        "characteristics": "Low fertility, low water holding. Good for bajra, guar, moth bean, watermelon."
    },
    {
        "name": "coastal_saline",
        "name_local": "கடலோர உப்பு மண் / खारी मिट्टी",
        "states": ["Kerala", "Tamil Nadu", "West Bengal", "Gujarat", "Odisha"],
        "texture": "Clay to silty clay",
        "ph_min": 7.5, "ph_max": 9.0,
        "nitrogen_status": "low", "phosphorus_status": "low",
        "potassium_status": "medium", "organic_carbon_status": "medium",
        "organic_amendments": [
            "Gypsum 1 ton/acre to reduce salinity",
            "FYM 10 ton/acre to improve structure",
            "Green manure with Dhaincha"
        ],
        "water_management": "Drainage essential. Raised bed cultivation. Salt-tolerant varieties.",
        "characteristics": "High salt content. Requires reclamation. Good for coconut, rice, cashew."
    },
    {
        "name": "mountain",
        "name_local": "पहाड़ी मिट्टी",
        "states": ["Himachal Pradesh", "Uttarakhand", "Jammu and Kashmir", "Meghalaya", "Sikkim"],
        "texture": "Loamy to silty loam",
        "ph_min": 5.0, "ph_max": 6.5,
        "nitrogen_status": "medium", "phosphorus_status": "low",
        "potassium_status": "medium", "organic_carbon_status": "high",
        "organic_amendments": [
            "Lime 300 kg/acre for acid correction",
            "Rock phosphate 100 kg/acre",
            "Vermicompost 2 ton/acre"
        ],
        "water_management": "Terrace farming for erosion control. Spring-fed irrigation.",
        "characteristics": "Rich in organic matter but acidic. Good for apple, walnut, large cardamom, rice."
    },
]

def seed():
    print(f"Seeding {len(SOILS)} soil types...")
    for i, soil in enumerate(SOILS):
        try:
            supabase.table("soil_types").upsert(soil, on_conflict="name").execute()
            print(f"  [{i+1}/{len(SOILS)}] {soil['name']} ✓")
        except Exception as e:
            print(f"  [{i+1}/{len(SOILS)}] {soil['name']} ✗ — {str(e)[:80]}")
    print("Done!")

if __name__ == "__main__":
    seed()
