"""Seed input costs for ROI calculator"""
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

COSTS = [
    # Seeds (per kg)
    {"item_name": "Paddy seed", "category": "seed", "unit": "kg", "cost_per_unit": 45, "source": "market_survey"},
    {"item_name": "Wheat seed", "category": "seed", "unit": "kg", "cost_per_unit": 35, "source": "market_survey"},
    {"item_name": "Ragi seed", "category": "seed", "unit": "kg", "cost_per_unit": 60, "source": "market_survey"},
    {"item_name": "Maize seed", "category": "seed", "unit": "kg", "cost_per_unit": 120, "source": "market_survey"},
    {"item_name": "Groundnut seed", "category": "seed", "unit": "kg", "cost_per_unit": 80, "source": "market_survey"},
    {"item_name": "Soybean seed", "category": "seed", "unit": "kg", "cost_per_unit": 70, "source": "market_survey"},
    {"item_name": "Tomato seed", "category": "seed", "unit": "kg", "cost_per_unit": 3000, "source": "market_survey"},
    {"item_name": "Onion seed", "category": "seed", "unit": "kg", "cost_per_unit": 800, "source": "market_survey"},
    {"item_name": "Chilli seed", "category": "seed", "unit": "kg", "cost_per_unit": 2500, "source": "market_survey"},
    {"item_name": "Cotton seed (Bt)", "category": "seed", "unit": "kg", "cost_per_unit": 900, "source": "market_survey"},

    # Organic inputs
    {"item_name": "FYM (farmyard manure)", "category": "organic_input", "unit": "ton", "cost_per_unit": 300, "source": "market_survey"},
    {"item_name": "Vermicompost", "category": "organic_input", "unit": "ton", "cost_per_unit": 800, "source": "market_survey"},
    {"item_name": "Neem cake", "category": "organic_input", "unit": "kg", "cost_per_unit": 18, "source": "market_survey"},
    {"item_name": "Neem oil", "category": "organic_input", "unit": "liter", "cost_per_unit": 350, "source": "market_survey"},
    {"item_name": "Trichoderma viride", "category": "organic_input", "unit": "kg", "cost_per_unit": 100, "source": "market_survey"},
    {"item_name": "Pseudomonas fluorescens", "category": "organic_input", "unit": "kg", "cost_per_unit": 150, "source": "market_survey"},
    {"item_name": "Bt powder", "category": "organic_input", "unit": "kg", "cost_per_unit": 750, "source": "market_survey"},
    {"item_name": "Panchagavya materials", "category": "organic_input", "unit": "batch", "cost_per_unit": 300, "source": "estimate"},
    {"item_name": "Jeevamrut materials", "category": "organic_input", "unit": "batch", "cost_per_unit": 100, "source": "estimate"},
    {"item_name": "Rock phosphate", "category": "organic_input", "unit": "kg", "cost_per_unit": 8, "source": "market_survey"},
    {"item_name": "Gypsum", "category": "organic_input", "unit": "kg", "cost_per_unit": 5, "source": "govt_data"},
    {"item_name": "Lime (agricultural)", "category": "organic_input", "unit": "kg", "cost_per_unit": 6, "source": "market_survey"},
    {"item_name": "Rhizobium culture", "category": "organic_input", "unit": "packet", "cost_per_unit": 25, "source": "market_survey"},
    {"item_name": "Azotobacter culture", "category": "organic_input", "unit": "kg", "cost_per_unit": 50, "source": "market_survey"},
    {"item_name": "PSB culture", "category": "organic_input", "unit": "kg", "cost_per_unit": 50, "source": "market_survey"},
    {"item_name": "Pheromone traps", "category": "organic_input", "unit": "piece", "cost_per_unit": 50, "source": "market_survey"},
    {"item_name": "Yellow sticky traps", "category": "organic_input", "unit": "piece", "cost_per_unit": 8, "source": "market_survey"},
    {"item_name": "Beauveria bassiana", "category": "organic_input", "unit": "kg", "cost_per_unit": 400, "source": "market_survey"},

    # Chemical inputs
    {"item_name": "Urea", "category": "chemical_input", "unit": "kg", "cost_per_unit": 5.4, "source": "govt_data"},
    {"item_name": "DAP", "category": "chemical_input", "unit": "kg", "cost_per_unit": 27, "source": "govt_data"},
    {"item_name": "MOP (Muriate of Potash)", "category": "chemical_input", "unit": "kg", "cost_per_unit": 17, "source": "govt_data"},
    {"item_name": "SSP (Single Super Phosphate)", "category": "chemical_input", "unit": "kg", "cost_per_unit": 8, "source": "govt_data"},
    {"item_name": "NPK 19:19:19", "category": "chemical_input", "unit": "kg", "cost_per_unit": 28, "source": "market_survey"},
    {"item_name": "Imidacloprid", "category": "chemical_input", "unit": "liter", "cost_per_unit": 600, "source": "market_survey"},
    {"item_name": "Tricyclazole", "category": "chemical_input", "unit": "kg", "cost_per_unit": 900, "source": "market_survey"},
    {"item_name": "Spinosad 45 SC", "category": "chemical_input", "unit": "liter", "cost_per_unit": 2200, "source": "market_survey"},
    {"item_name": "Fipronil 5 SC", "category": "chemical_input", "unit": "liter", "cost_per_unit": 450, "source": "market_survey"},
    {"item_name": "Profenophos 50 EC", "category": "chemical_input", "unit": "liter", "cost_per_unit": 500, "source": "market_survey"},
    {"item_name": "Carbendazim", "category": "chemical_input", "unit": "kg", "cost_per_unit": 400, "source": "market_survey"},

    # Labor costs (per acre)
    {"item_name": "Land preparation", "category": "labor", "unit": "acre", "cost_per_unit": 2000, "source": "market_survey"},
    {"item_name": "Sowing/transplanting", "category": "labor", "unit": "acre", "cost_per_unit": 1500, "source": "market_survey"},
    {"item_name": "Weeding (per round)", "category": "labor", "unit": "acre", "cost_per_unit": 2000, "source": "market_survey"},
    {"item_name": "Spraying (per round)", "category": "labor", "unit": "acre", "cost_per_unit": 500, "source": "market_survey"},
    {"item_name": "Harvesting", "category": "labor", "unit": "acre", "cost_per_unit": 3000, "source": "market_survey"},
    {"item_name": "Irrigation (per season)", "category": "labor", "unit": "acre", "cost_per_unit": 2000, "source": "market_survey"},
    {"item_name": "Earthing up", "category": "labor", "unit": "acre", "cost_per_unit": 1000, "source": "market_survey"},
    {"item_name": "Staking/trellising", "category": "labor", "unit": "acre", "cost_per_unit": 3000, "source": "market_survey"},
]

def seed():
    print(f"Seeding {len(COSTS)} input costs...")
    for i, cost in enumerate(COSTS):
        try:
            supabase.table("input_costs").insert(cost).execute()
            print(f"  [{i+1}/{len(COSTS)}] {cost['item_name']} ✓")
        except Exception as e:
            print(f"  [{i+1}/{len(COSTS)}] {cost['item_name']} ✗ — {str(e)[:80]}")
    print("Done!")

if __name__ == "__main__":
    seed()
