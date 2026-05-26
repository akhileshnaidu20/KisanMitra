"""Seed organic remedies from ICAR/TNAU into Supabase"""
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

REMEDIES = [
    {
        "name": "Neem oil spray",
        "target_pests": ["aphids", "whitefly", "leaf_miner", "thrips", "mealybug", "jassids"],
        "preparation": "Mix 2-3 ml neem oil per liter water. Add 1 ml liquid soap as spreader. Mix well. Spray in evening.",
        "dosage_per_acre": "500 ml neem oil + 100 ml soap in 200 L water",
        "frequency": "Every 7-10 days during infestation",
        "cost_per_acre_inr": 350,
        "precautions": "Spray in evening. Avoid during flowering for bee-pollinated crops. Test on few leaves first.",
        "source": "ICAR/TNAU", "escalation_level": 1
    },
    {
        "name": "Neem Seed Kernel Extract (NSKE) 5%",
        "target_pests": ["fruit_borer", "pod_borer", "caterpillars", "beetles", "aphids"],
        "preparation": "Crush 500g neem seed kernels. Soak overnight in 10L water. Filter through muslin cloth. Add 5ml soap. Dilute to 5%.",
        "dosage_per_acre": "5 kg neem seeds → 200 L spray solution",
        "frequency": "Every 10-15 days",
        "cost_per_acre_inr": 200,
        "precautions": "Prepare fresh each time. Does not store well. Wear gloves.",
        "source": "ICAR", "escalation_level": 1
    },
    {
        "name": "Panchagavya",
        "target_pests": ["general_growth_promoter", "mild_pest_repellent", "soil_health"],
        "preparation": "Mix: 1 kg fresh cow dung + 1 L cow urine + 1 L cow milk + 500 ml curd + 200 ml ghee + 1 L sugarcane juice + 3 ripe bananas + 1 L tender coconut water. Ferment in plastic drum 15 days, stir daily.",
        "dosage_per_acre": "3 L in 100 L water for spray. 10 L in 200 L for soil drench.",
        "frequency": "Every 15 days spray, monthly drench",
        "cost_per_acre_inr": 150,
        "precautions": "Strong smell is normal. Use within 30 days. Do not use metal containers.",
        "source": "TNAU", "escalation_level": 1
    },
    {
        "name": "Trichoderma viride",
        "target_pests": ["fusarium_wilt", "root_rot", "damping_off", "collar_rot", "soil_borne_fungi"],
        "preparation": "Seed treatment: 4g per kg seed. Soil application: 2.5 kg Trichoderma mixed with 50 kg well-decomposed FYM, keep moist 7 days, then apply.",
        "dosage_per_acre": "2.5 kg Trichoderma + 50 kg FYM",
        "frequency": "Seed treatment once. Soil application at sowing.",
        "cost_per_acre_inr": 250,
        "precautions": "Do NOT mix with chemical fungicides. Apply in evening. Store in cool place.",
        "source": "ICAR", "escalation_level": 1
    },
    {
        "name": "Pseudomonas fluorescens",
        "target_pests": ["blast", "bacterial_wilt", "sheath_blight", "leaf_spot"],
        "preparation": "Dissolve 10g per liter water for foliar spray. For seed treatment: 10g per kg seed.",
        "dosage_per_acre": "2 kg in 200 L water for spray",
        "frequency": "Every 15 days during disease-prone period",
        "cost_per_acre_inr": 300,
        "precautions": "Do not mix with chemical pesticides. Store in cool dark place.",
        "source": "ICAR", "escalation_level": 1
    },
    {
        "name": "Chilli-garlic extract",
        "target_pests": ["aphids", "whitefly", "small_caterpillars", "mites"],
        "preparation": "Grind 500g green chillies + 500g garlic into paste. Soak overnight in 10L water. Filter. Add 10ml soap. Use 1L extract in 10L water.",
        "dosage_per_acre": "10 L concentrate → 200 L spray",
        "frequency": "Every 7 days during infestation",
        "cost_per_acre_inr": 100,
        "precautions": "Wear gloves. Test on few leaves first. Very effective for sucking pests.",
        "source": "TNAU", "escalation_level": 1
    },
    {
        "name": "Bacillus thuringiensis (Bt) spray",
        "target_pests": ["fruit_borer", "pod_borer", "diamond_back_moth", "caterpillars", "stem_borer"],
        "preparation": "Mix 2g Bt powder per liter of water. Add sticker agent if available.",
        "dosage_per_acre": "400g Bt powder in 200 L water",
        "frequency": "Every 7-10 days when caterpillar damage seen",
        "cost_per_acre_inr": 300,
        "precautions": "Spray in evening — UV degrades Bt. Most effective on young larvae. Safe for beneficial insects.",
        "source": "ICAR/NCIPM", "escalation_level": 2
    },
    {
        "name": "Jeevamrut",
        "target_pests": ["soil_health_improver", "growth_promoter", "root_zone_microbial_boost"],
        "preparation": "In 200L water: 10 kg fresh cow dung + 10L cow urine + 2 kg jaggery + 2 kg pulse flour (besan) + handful of soil from under a tree. Stir well. Ferment 48 hours, stirring twice daily.",
        "dosage_per_acre": "200 L per acre per application (soil drench)",
        "frequency": "Every 15 days",
        "cost_per_acre_inr": 100,
        "precautions": "Use within 7 days. Do not store. Apply in evening. Excellent soil conditioner.",
        "source": "ZBNF/Subhash Palekar", "escalation_level": 1
    },
    {
        "name": "Beauveria bassiana",
        "target_pests": ["thrips", "whitefly", "aphids", "beetles", "borers"],
        "preparation": "Mix 5g per liter of water. Add sticker. Spray in evening when humidity is high.",
        "dosage_per_acre": "1 kg in 200 L water",
        "frequency": "Every 10-15 days",
        "cost_per_acre_inr": 400,
        "precautions": "Bio-fungal agent — needs high humidity to work. Do not mix with chemical fungicides.",
        "source": "ICAR", "escalation_level": 2
    },
    {
        "name": "Pheromone traps",
        "target_pests": ["fruit_borer", "pod_borer", "diamond_back_moth", "fruit_fly"],
        "preparation": "Install traps at crop canopy height. Replace lures every 3-4 weeks.",
        "dosage_per_acre": "12 traps per hectare (5 per acre)",
        "frequency": "Install at crop establishment, monitor weekly",
        "cost_per_acre_inr": 250,
        "precautions": "Monitoring tool — use with other methods. High catch (>8 moths/trap/day) = time for Bt spray.",
        "source": "NCIPM", "escalation_level": 1
    },
    {
        "name": "Yellow/Blue sticky traps",
        "target_pests": ["whitefly", "aphids", "leaf_miners", "thrips", "fungus_gnats"],
        "preparation": "Install yellow traps for whitefly/aphids, blue for thrips. Place at crop height.",
        "dosage_per_acre": "20-25 traps per acre",
        "frequency": "Replace when covered, usually every 7-10 days",
        "cost_per_acre_inr": 200,
        "precautions": "Place before pest appears for early detection. Remove during flowering to protect pollinators.",
        "source": "ICAR/NCIPM", "escalation_level": 1
    },
    {
        "name": "Cow urine spray (Gomutra)",
        "target_pests": ["fungal_diseases", "mild_insect_repellent", "growth_promoter"],
        "preparation": "Ferment cow urine for 15 days in covered container. Dilute: 10% for spray (100 ml in 1L water).",
        "dosage_per_acre": "20 L fermented cow urine in 200 L water",
        "frequency": "Every 15 days",
        "cost_per_acre_inr": 50,
        "precautions": "Use aged/fermented urine, not fresh. Strong smell. Natural fungicide + nitrogen source.",
        "source": "Traditional/ZBNF", "escalation_level": 1
    },
]

def seed():
    print(f"Seeding {len(REMEDIES)} organic remedies...")
    for i, r in enumerate(REMEDIES):
        try:
            supabase.table("organic_remedies").insert(r).execute()
            print(f"  [{i+1}/{len(REMEDIES)}] {r['name']} ✓")
        except Exception as e:
            print(f"  [{i+1}/{len(REMEDIES)}] {r['name']} ✗ — {str(e)[:80]}")
    print("Done!")

if __name__ == "__main__":
    seed()
