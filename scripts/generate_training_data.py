"""
KisanMitra Training Data Generator v3
Target: 2000 examples (resumes from existing)
Languages: 12 Indian languages + English
Crops: 75 covering all Indian agricultural zones
States: 22 states, 60 districts
Templates: 120+ covering all 9 features
"""
import requests
import json
import random
import time
import sys
import os

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e4b"
OUTPUT_FILE = "data/training/kisanmitra_training_data.json"
NUM_EXAMPLES = 2000

SYSTEM = """You are KisanMitra, an AI farming advisor for Indian farmers.
Rules:
- Respond in the SAME language as the question
- Always recommend ORGANIC methods first, chemical only as last resort
- Give EXACT quantities per acre and costs in rupees
- Be warm and practical like an experienced farmer
- Keep answers concise (150-250 words)"""

# ============================================
# 75 CROPS — all major Indian crops
# ============================================
CROPS = [
    # Cereals (12)
    "paddy", "wheat", "ragi", "maize", "jowar", "bajra",
    "barley", "foxtail millet", "little millet", "kodo millet", "barnyard millet", "proso millet",
    # Pulses (10)
    "tur dal", "moong", "urad", "chana", "masoor",
    "rajma", "cowpea", "horsegram", "moth bean", "field pea",
    # Oilseeds (8)
    "groundnut", "soybean", "mustard", "sunflower",
    "sesame", "safflower", "castor", "linseed",
    # Vegetables (18)
    "tomato", "onion", "potato", "brinjal", "okra",
    "cabbage", "cauliflower", "green peas", "bottle gourd", "bitter gourd",
    "ridge gourd", "snake gourd", "pumpkin", "cucumber", "carrot",
    "beetroot", "radish", "spinach",
    # Fruits (10)
    "banana", "papaya", "watermelon", "mango", "guava",
    "pomegranate", "grape", "sapota", "lemon", "orange",
    # Spices (8)
    "red chilli", "turmeric", "ginger", "coriander",
    "cumin", "fenugreek", "garlic", "curry leaf",
    # Commercial & Plantation (9)
    "cotton", "sugarcane", "drumstick", "coconut",
    "arecanut", "coffee", "tea", "rubber", "jute",
]

# ============================================
# 22 STATES, 60 DISTRICTS
# ============================================
STATES = [
    # Karnataka (6)
    ("Karnataka", "Tumkur"), ("Karnataka", "Dharwad"), ("Karnataka", "Mysore"),
    ("Karnataka", "Belgaum"), ("Karnataka", "Hassan"), ("Karnataka", "Raichur"),
    # Tamil Nadu (5)
    ("Tamil Nadu", "Coimbatore"), ("Tamil Nadu", "Salem"), ("Tamil Nadu", "Madurai"),
    ("Tamil Nadu", "Thanjavur"), ("Tamil Nadu", "Tirunelveli"),
    # Maharashtra (5)
    ("Maharashtra", "Pune"), ("Maharashtra", "Nashik"), ("Maharashtra", "Nagpur"),
    ("Maharashtra", "Kolhapur"), ("Maharashtra", "Aurangabad"),
    # Madhya Pradesh (3)
    ("Madhya Pradesh", "Indore"), ("Madhya Pradesh", "Bhopal"), ("Madhya Pradesh", "Jabalpur"),
    # Uttar Pradesh (4)
    ("Uttar Pradesh", "Varanasi"), ("Uttar Pradesh", "Lucknow"),
    ("Uttar Pradesh", "Agra"), ("Uttar Pradesh", "Meerut"),
    # Rajasthan (3)
    ("Rajasthan", "Jaipur"), ("Rajasthan", "Jodhpur"), ("Rajasthan", "Udaipur"),
    # Gujarat (3)
    ("Gujarat", "Ahmedabad"), ("Gujarat", "Rajkot"), ("Gujarat", "Junagadh"),
    # Punjab (3)
    ("Punjab", "Ludhiana"), ("Punjab", "Amritsar"), ("Punjab", "Patiala"),
    # Haryana (2)
    ("Haryana", "Hisar"), ("Haryana", "Karnal"),
    # Telangana (3)
    ("Telangana", "Hyderabad"), ("Telangana", "Warangal"), ("Telangana", "Nizamabad"),
    # Andhra Pradesh (3)
    ("Andhra Pradesh", "Guntur"), ("Andhra Pradesh", "Kurnool"), ("Andhra Pradesh", "Anantapur"),
    # Bihar (2)
    ("Bihar", "Patna"), ("Bihar", "Muzaffarpur"),
    # West Bengal (3)
    ("West Bengal", "Murshidabad"), ("West Bengal", "Burdwan"), ("West Bengal", "Hooghly"),
    # Kerala (3)
    ("Kerala", "Thrissur"), ("Kerala", "Wayanad"), ("Kerala", "Palakkad"),
    # Odisha (2)
    ("Odisha", "Puri"), ("Odisha", "Cuttack"),
    # Assam (2)
    ("Assam", "Jorhat"), ("Assam", "Nagaon"),
    # Jharkhand (1)
    ("Jharkhand", "Ranchi"),
    # Chhattisgarh (2)
    ("Chhattisgarh", "Raipur"), ("Chhattisgarh", "Bilaspur"),
    # Uttarakhand (1)
    ("Uttarakhand", "Dehradun"),
    # Himachal Pradesh (1)
    ("Himachal Pradesh", "Shimla"),
    # Jammu & Kashmir (1)
    ("Jammu and Kashmir", "Srinagar"),
    # Meghalaya (1)
    ("Meghalaya", "Shillong"),
]

SOILS = [
    "red laterite", "black cotton", "alluvial", "sandy",
    "coastal saline", "mountain", "red sandy loam", "clay loam",
    "laterite gravelly", "peaty marshy", "desert sandy", "red clay"
]
SEASONS = ["kharif", "rabi", "zaid"]
SYMPTOMS = [
    "yellow", "brown spots", "curling upward", "wilting", "white powder",
    "black spots", "drying edges", "purple tinge", "holes in leaves", "stunted growth",
    "leaf dropping", "white cottony mass", "rust colored spots", "mosaic pattern"
]
COLORS = ["green", "black", "white", "brown", "tiny red", "yellow", "translucent", "grey"]
WATER = ["low", "medium", "high", "rainfed only", "drip irrigation only", "canal irrigated"]
PH_VALUES = ["4.5", "5.0", "5.5", "6.0", "6.5", "7.0", "7.5", "8.0", "8.5", "9.0"]

# ============================================
# 120+ TEMPLATES — ALL 9 FEATURES x 12 LANGUAGES
# ============================================

# F1: SMART CROP PLANNER
F1_TEMPLATES = [
    # English
    "I have {acres} acres of {soil} soil in {district}, {state}. What should I grow in {season} for maximum profit?",
    "Which crop gives best returns on {soil} soil with {water} water availability in {season}?",
    "I grew {crop} last year and prices crashed. What alternative should I grow this {season}?",
    "Can I grow {crop} and {crop2} together as intercrop on {acres} acres?",
    "I have {acres} acres in {district}. Suggest a 3-crop rotation plan for the whole year.",
    "Which {season} crops need least water? I only have borewell for {acres} acres.",
    "I want to grow a high-value crop on {acres} acres of {soil} soil. What are my options?",
    "What is the best cropping pattern for small farmers with {acres} acres in {state}?",
    # Hindi
    "मेरे पास {acres} एकड़ {soil} मिट्टी है {district}, {state} में। {season} में क्या उगाऊं?",
    "इस साल {season} में कौन सी फसल से सबसे ज्यादा मुनाफा होगा? मेरे पास {acres} एकड़ है।",
    "{crop} और {crop2} को एक साथ {acres} एकड़ में उगा सकते हैं क्या?",
    "कम पानी में {season} में कौन सी फसल अच्छी होगी?",
    # Kannada
    "{district} ನಲ್ಲಿ {acres} ಎಕರೆ {soil} ಮಣ್ಣಿನಲ್ಲಿ {season} ಸೀಸನ್ ಗೆ ಯಾವ ಬೆಳೆ ಬೆಳೆಯಬೇಕು?",
    "{acres} ಎಕರೆಯಲ್ಲಿ ಹೆಚ್ಚು ಲಾಭ ಬರುವ ಬೆಳೆ ಯಾವುದು?",
    # Tamil
    "{district} இல் {acres} ஏக்கர் {soil} மண்ணில் {season} பருவத்தில் என்ன பயிர் நடலாம்?",
    "{acres} ஏக்கரில் அதிக லாபம் தரும் பயிர் எது?",
    # Telugu
    "{district} లో {acres} ఎకరాల {soil} నేలలో {season} సీజన్‌కి ఏ పంట వేయాలి?",
    "{acres} ఎకరాలలో ఎక్కువ లాభం వచ్చే పంట ఏది?",
    # Marathi
    "{district} मध्ये {acres} एकर {soil} मातीत {season} हंगामात काय पिकवावे?",
    "{acres} एकर मध्ये सर्वात जास्त नफा कोणत्या पिकातून होतो?",
    # Bengali
    "{district} এ {acres} একর {soil} মাটিতে {season} মরসুমে কি চাষ করব?",
    "{acres} একরে সবচেয়ে বেশি লাভ কোন ফসলে?",
    # Gujarati
    "{district} માં {acres} વીઘા {soil} જમીનમાં {season} માં શું વાવવું?",
    # Punjabi
    "{district} ਵਿੱਚ {acres} ਏਕੜ {soil} ਮਿੱਟੀ ਵਿੱਚ {season} ਵਿੱਚ ਕੀ ਬੀਜਾਂ?",
    # Odia
    "{district} ରେ {acres} ଏକର {soil} ମାଟିରେ {season} ରେ କଣ ଚାଷ କରିବି?",
    # Assamese
    "{district} ত {acres} বিঘা {soil} মাটিত {season} ত কি খেতি কৰিম?",
    # Malayalam
    "{district} ൽ {acres} ഏക്കർ {soil} മണ്ണിൽ {season} സീസണിൽ എന്ത് കൃഷി ചെയ്യണം?",
]

# F2: ORGANIC FARMING ADVISOR
F2_TEMPLATES = [
    "How do I grow {crop} organically without any chemicals?",
    "What organic fertilizer schedule should I follow for {crop} on {acres} acres?",
    "I want to switch from chemical to organic farming for {crop}. Give me a step by step plan.",
    "What is the cost difference between organic and chemical farming for {crop} per acre?",
    "How to prepare jeevamrut and panchagavya at home for {crop}?",
    "What are the best green manure crops to grow before {crop}?",
    "How to make vermicompost at home? How much do I need for {acres} acres of {crop}?",
    "How long does it take to convert my {crop} farm to fully organic?",
    "What is the organic package of practice for {crop} recommended by ICAR?",
    "Which bio-fertilizers should I use for {crop}? Azotobacter or Rhizobium?",
    # Hindi
    "{crop} को जैविक खाद से कैसे उगाएं? पूरा तरीका बताएं।",
    "जीवामृत कैसे बनाएं? {crop} के लिए कितना डालें?",
    "वर्मीकम्पोस्ट कैसे बनाएं? {crop} के लिए कितना चाहिए?",
    "रासायनिक से जैविक खेती में कैसे बदलें?",
    # Kannada
    "{crop} ಗೆ ಸಾವಯವ ಗೊಬ್ಬರ ಯಾವುದು ಉತ್ತಮ?",
    "ಜೀವಾಮೃತ ಮತ್ತು ಪಂಚಗವ್ಯ ಹೇಗೆ ತಯಾರಿಸುವುದು?",
    # Tamil
    "{crop} க்கு இயற்கை உரம் எவ்வளவு போடணும்?",
    "ஜீவாமிர்தம் எப்படி தயாரிப்பது? {crop} க்கு எவ்வளவு தேவை?",
    # Telugu
    "{crop} కి సేంద్రియ ఎరువులు ఎలా వాడాలి?",
    "జీవామృతం ఎలా తయారు చేయాలి?",
    # Marathi
    "{crop} साठी सेंद्रिय खत कसे वापरावे?",
    "जीवामृत कसे बनवायचे?",
    # Bengali
    "{crop} জৈব পদ্ধতিতে কিভাবে চাষ করব?",
    # Gujarati
    "{crop} ને ઓર્ગેનિક રીતે કેવી રીતે ઉગાડવું?",
    # Punjabi
    "{crop} ਨੂੰ ਜੈਵਿਕ ਤਰੀਕੇ ਨਾਲ ਕਿਵੇਂ ਉਗਾਈਏ?",
    # Odia
    "{crop} ପାଇଁ ଜୈବିକ ସାର କେତେ ଦେବା ଉଚିତ?",
    # Malayalam
    "{crop} ഓർഗാനിക് ആയി എങ്ങനെ കൃഷി ചെയ്യാം?",
]

# F3: CROP HEALTH MONITOR
F3_TEMPLATES = [
    "My {crop} leaves are turning {symptom} at week {week} after sowing. What is wrong?",
    "I see {symptom} on my {crop} in {acres} acres. Is it a disease or nutrient deficiency?",
    "My {crop} is not growing well despite good watering. What could be the problem?",
    "My {crop} planted {week} weeks ago looks healthy but is not flowering. Why?",
    "{crop} leaves have {symptom} only on the lower leaves. Upper leaves are fine. What is this?",
    "Some of my {crop} plants are dying suddenly. The roots look brown. What happened?",
    "My {crop} has yellowing between leaf veins but veins stay green. Which nutrient is missing?",
    "Tips of my {crop} leaves are drying and curling. What is the cause?",
    # Hindi
    "{crop} की फसल में {symptom} दिख रहा है। क्या करूं?",
    "मेरी {crop} बुवाई के {week} हफ्ते बाद भी बढ़ नहीं रही। क्या समस्या है?",
    "{crop} की पत्तियां {symptom} हो रही हैं। कौन सा रोग है?",
    # Kannada
    "ನನ್ನ {crop} ಬೆಳೆಯಲ್ಲಿ {symptom} ಕಾಣಿಸುತ್ತಿದೆ. ಏನು ಮಾಡಲಿ?",
    "ನನ್ನ {crop} ಸರಿಯಾಗಿ ಬೆಳೆಯುತ್ತಿಲ್ಲ. ಕಾರಣ ಏನು?",
    # Tamil
    "என் {crop} இலைகள் {symptom} ஆகிறது. என்ன பிரச்சனை?",
    "என் {crop} நன்றாக வளரவில்லை. என்ன காரணம்?",
    # Telugu
    "నా {crop} ఆకులు {symptom} అవుతున్నాయి. ఏం చేయాలి?",
    "నా {crop} బాగా పెరగడం లేదు. ఏమిటి సమస్య?",
    # Marathi
    "माझ्या {crop} पिकाला {symptom} दिसतोय. काय करावे?",
    "माझे {crop} पीक वाढत नाही. काय कारण असेल?",
    # Bengali
    "আমার {crop} এর পাতা {symptom} হয়ে যাচ্ছে. কি করব?",
    # Gujarati
    "મારા {crop} ના પાન {symptom} થઈ રહ્યા છે. શું કરવું?",
    # Odia
    "ମୋ {crop} ର ପତ୍ର {symptom} ହେଉଛି. କଣ କରିବି?",
]

# F4: PEST IDENTIFIER
F4_TEMPLATES = [
    "I found small {color} insects on my {crop} leaves. What are they and how to remove organically?",
    "There are holes in my {crop} fruits. What pest is causing this and organic solution?",
    "White powdery substance on my {crop} leaves. What is this and how to treat without chemicals?",
    "Caterpillars are eating my {crop}. Organic remedy please.",
    "My {crop} has tiny white flies that fly when I shake the plant. How to control organically?",
    "Ants are farming aphids on my {crop}. How to stop both organically?",
    "Fruit fly is damaging my {crop}. What organic trap can I make at home?",
    "Stem borer has entered my {crop}. Can I save the plant organically?",
    # Hindi
    "मेरी {crop} में सफेद मक्खी लगी है। बिना रासायनिक दवा के कैसे ठीक करूं?",
    "मेरे {crop} में कीड़े लगे हैं। जैविक तरीके से कैसे ठीक करूं?",
    "{crop} में तना छेदक लगा है। क्या करें?",
    "{crop} में फल मक्खी का प्रकोप है। जैविक उपाय बताएं।",
    # Kannada
    "ನನ್ನ {crop} ಎಲೆಗಳಲ್ಲಿ {color} ಕೀಟಗಳು ಕಾಣಿಸುತ್ತಿವೆ. ಸಾವಯವ ಪರಿಹಾರ ಏನು?",
    # Tamil
    "என் {crop} இலைகளில் {color} பூச்சிகள் இருக்கு. இயற்கை முறையில் எப்படி நீக்குவது?",
    "என் {crop} இல் காய் புழு தாக்குதல். இயற்கை தீர்வு என்ன?",
    # Telugu
    "నా {crop} ఆకులపై {color} పురుగులు ఉన్నాయి. సేంద్రియ నివారణ ఏమిటి?",
    # Marathi
    "माझ्या {crop} वर {color} किडे लागले आहेत. सेंद्रिय उपाय सांगा.",
    # Bengali
    "আমার {crop} পাতায় {color} পোকা লেগেছে. জৈব উপায়ে কি করব?",
    # Gujarati
    "મારા {crop} પર {color} જીવાત લાગી છે. ઓર્ગેનિક ઉપાય શું?",
    # Punjabi
    "ਮੇਰੀ {crop} ਤੇ {color} ਕੀੜੇ ਲੱਗ ਗਏ ਨੇ. ਜੈਵਿਕ ਇਲਾਜ ਦੱਸੋ.",
]

# F5: MARKET INTELLIGENCE
F5_TEMPLATES = [
    "When is the best time to sell {crop} in {state} for maximum price?",
    "Should I store my {crop} or sell now? What are current prices in {district} mandi?",
    "What is the MSP for {crop} this year? Is mandi price better than MSP?",
    "{crop} prices are very low right now. Should I wait or sell? How long can I store?",
    "Which mandi near {district} gives best price for {crop}?",
    "Is it better to sell {crop} to government at MSP or in private mandi?",
    "How to get better price for my {crop}? Any value addition I can do at farm level?",
    # Hindi
    "{crop} का मंडी भाव आज क्या है {state} में?",
    "{crop} कब बेचना चाहिए ज्यादा दाम के लिए?",
    "{crop} का MSP इस साल कितना है?",
    # Kannada
    "{crop} ಮಾರಾಟ ಮಾಡಲು ಉತ್ತಮ ಸಮಯ ಯಾವಾಗ?",
    "{district} ಮಂಡಿಯಲ್ಲಿ {crop} ಬೆಲೆ ಎಷ್ಟಿದೆ?",
    # Tamil
    "{crop} விற்க சரியான நேரம் எது? {state} மண்டி விலை என்ன?",
    # Telugu
    "{crop} ఎప్పుడు అమ్మితే ఎక్కువ ధర వస్తుంది?",
    # Marathi
    "{crop} कधी विकावे म्हणजे चांगला भाव मिळेल?",
    # Bengali
    "{crop} কখন বিক্রি করলে ভালো দাম পাব?",
    # Gujarati
    "{crop} ક્યારે વેચવું જોઈએ? {state} ના ભાવ કેટલા છે?",
]

# F6: VIDEO FIELD AUDIT
F6_TEMPLATES = [
    "I walked through my {acres} acre {crop} field. Some plants look healthy, some are wilting in the corner near the borewell. What could be wrong?",
    "Half of my {crop} field has good growth but the other half near the road is stunted. What might cause this uneven growth?",
    "My {crop} field has patches where plants are dying in circular pattern. Rest of field looks fine. What is this?",
    "In my {crop} field, the plants near the boundary wall are taller than those in the center. Why?",
    "I noticed that one section of my {crop} field has more weeds than the rest. How should I handle this?",
    "The edge rows of my {crop} field are being damaged by something at night. What animal or pest could this be?",
    "After recent rain, water is logging in one part of my {crop} field. Plants there are turning yellow. What to do?",
    "My {crop} field has 3 different soil colors — reddish, blackish and sandy patches. Should I grow different crops in each?",
]

# F7: ROI CALCULATOR
F7_TEMPLATES = [
    "What is the total cost to grow {crop} on {acres} acres organically vs chemical?",
    "Compare organic vs chemical profit for {crop} on {acres} acres with current prices.",
    "How much profit can I expect from {crop} on {acres} acres this {season}?",
    "If I invest Rs.50000 in {crop} farming on {acres} acres, what return can I expect?",
    "What is the break-even point for organic {crop} farming on {acres} acres?",
    "Is {crop} more profitable than {crop2} on {acres} acres of {soil} soil?",
    "What is per acre cost of growing {crop} including labor, seeds, and fertilizer?",
    # Hindi
    "{acres} एकड़ में {crop} से कितनी कमाई हो सकती है?",
    "{crop} और {crop2} में कौन ज्यादा फायदेमंद है {acres} एकड़ के लिए?",
    "जैविक {crop} और रासायनिक {crop} में लागत का फर्क कितना है?",
    # Kannada
    "ನನ್ನ {acres} ಎಕರೆ {crop} ಸಾವಯವ vs ರಾಸಾಯನಿಕ ವೆಚ್ಚ ಹೋಲಿಕೆ ಮಾಡಿ.",
    "{acres} ಎಕರೆ {crop} ಬೆಳೆಯಲ್ಲಿ ಎಷ್ಟು ಲಾಭ ಬರಬಹುದು?",
    # Tamil
    "{acres} ஏக்கர் {crop} சாகுபடி செலவு எவ்வளவு? லாபம் என்ன?",
    # Telugu
    "{acres} ఎకరాల {crop} సాగుకు ఖర్చు, ఆదాయం ఎంత?",
    # Marathi
    "{acres} एकर {crop} शेतीचा खर्च आणि नफा किती?",
    # Bengali
    "{acres} একর {crop} চাষে খরচ ও লাভ কত?",
    # Gujarati
    "{acres} વીઘા {crop} ની ખેતીમાં ખર્ચ અને નફો કેટલો?",
]

# F8: SOIL HEALTH CARD READER
F8_TEMPLATES = [
    "My soil health card shows pH {ph}, nitrogen low, phosphorus low. What crops should I grow?",
    "How to improve organic carbon in {soil} soil from 0.3% to 0.8%?",
    "My soil test shows pH {ph} and high potassium but low nitrogen. What does this mean for {crop}?",
    "Soil health card says my soil is {soil} with EC 2.5. Is this normal? What crops suit this?",
    "My soil pH is {ph}. Should I add lime or gypsum? How much per acre?",
    "How to reduce soil salinity naturally without chemicals?",
    "My soil organic carbon is only 0.2%. How to increase it for {crop} farming?",
    "My soil is very hard and compact. How to improve its structure for {crop}?",
    # Hindi
    "मेरे सॉइल हेल्थ कार्ड में pH {ph} है और नाइट्रोजन कम है। क्या करूं?",
    "मिट्टी का जैविक कार्बन कैसे बढ़ाएं? अभी 0.3% है।",
    "मिट्टी बहुत सख्त हो गई है। कैसे सुधारूं?",
    # Kannada
    "ನನ್ನ ಮಣ್ಣಿನ pH {ph} ಇದೆ. ಯಾವ ಬೆಳೆ ಸೂಕ್ತ?",
    "ಮಣ್ಣಿನ ಸಾವಯವ ಇಂಗಾಲ ಹೆಚ್ಚಿಸುವುದು ಹೇಗೆ?",
    # Tamil
    "என் மண் pH {ph}. எந்த பயிர் சரியானது?",
    # Telugu
    "నా మట్టి pH {ph}. ఏ పంటకు సరిపోతుంది?",
    # Bengali
    "আমার মাটির pH {ph}. কোন ফসল ভালো হবে?",
]

# F9: WEATHER ALERTS
F9_TEMPLATES = [
    "Rain is expected in 2 days. Can I spray neem oil on my {crop} today?",
    "It hasn't rained for 15 days. How do I save my {crop} with limited water?",
    "Monsoon is delayed this year. Should I still sow {crop} now or wait?",
    "Heavy rain warning for next 3 days. My {crop} is ready to harvest. What should I do?",
    "Temperature is above 40°C. How do I protect my {crop} from heat stress?",
    "There was hailstorm damage to my {crop}. What should I do now?",
    "Fog is expected for the next week. How will this affect my {crop}?",
    "Cold wave warning. Temperature dropping below 5°C. How to protect my {crop}?",
    "Very high humidity this week. Will my {crop} get fungal disease? How to prevent?",
    # Hindi
    "बारिश आने वाली है। क्या आज {crop} पर स्प्रे कर सकता हूं?",
    "नीम का तेल {crop} पर कब और कैसे छिड़कें?",
    "15 दिन से बारिश नहीं हुई। {crop} कैसे बचाऊं?",
    "ओले से मेरी {crop} खराब हो गई। अब क्या करूं?",
    "भीषण गर्मी में {crop} को कैसे बचाएं?",
    # Kannada
    "ಮಳೆ ಬರುತ್ತಿದೆ. ಇಂದು {crop} ಗೆ ಸಿಂಪಡಣೆ ಮಾಡಬಹುದೇ?",
    "15 ದಿನ ಮಳೆ ಬಂದಿಲ್ಲ. ನನ್ನ {crop} ಹೇಗೆ ಉಳಿಸುವುದು?",
    # Tamil
    "மழை வரும், இன்று {crop} க்கு ஸ்ப்ரே செய்யலாமா?",
    "15 நாள் மழை இல்லை. {crop} எப்படி காப்பாற்றுவது?",
    # Telugu
    "వర్షం వస్తుంది. ఈరోజు {crop} కి స్ప్రే చేయవచ్చా?",
    "15 రోజులుగా వర్షం లేదు. {crop} ఎలా కాపాడాలి?",
    # Marathi
    "पाऊस येतोय. आज {crop} वर फवारणी करू शकतो का?",
    "15 दिवस पाऊस नाही. {crop} कसे वाचवू?",
    # Bengali
    "বৃষ্টি আসছে. আজ {crop} তে স্প্রে করা যাবে?",
    # Gujarati
    "વરસાદ આવે છે. આજે {crop} પર સ્પ્રે કરી શકાય?",
    # Punjabi
    "ਬਾਰਿਸ਼ ਆਉਣ ਵਾਲੀ ਹੈ. ਅੱਜ {crop} ਤੇ ਸਪਰੇ ਕਰ ਸਕਦੇ ਹਾਂ?",
    # Odia
    "ବର୍ଷା ଆସୁଛି. ଆଜି {crop} ରେ ସ୍ପ୍ରେ କରିବି କି?",
    # Malayalam
    "മഴ വരുന്നു. ഇന്ന് {crop} ക്ക് സ്പ്രേ ചെയ്യാമോ?",
]

# GENERAL KNOWLEDGE
GENERAL_TEMPLATES = [
    "What government schemes are available for {crop} farmers in {state}?",
    "How to get organic certification for my {crop} farm in {state}?",
    "What is crop rotation plan for {crop} in {soil} soil?",
    "How much water does {crop} need per week during {season}?",
    "What is the best spacing for {crop} plants?",
    "When exactly should I sow {crop} in {district} this {season}?",
    "My {crop} seeds are not germinating well. What could be wrong?",
    "How to store {crop} seeds properly for next season?",
    "What companion plants work well with {crop}?",
    "How to reduce post-harvest losses for {crop}?",
    "Is drip irrigation good for {crop}? How much does it cost per acre?",
    "How to get Kisan Credit Card in {state}?",
    "What is the Fasal Bima Yojana coverage for {crop} in {state}?",
    "How to sell {crop} directly to consumers without middlemen?",
    "What FPO or farmer producer organization is near {district}?",
    # Hindi
    "{state} में {crop} किसानों के लिए कौन सी सरकारी योजनाएं हैं?",
    "फसल बीमा योजना में {crop} के लिए कैसे रजिस्टर करें?",
    "किसान क्रेडिट कार्ड कैसे बनवाएं {state} में?",
]

ALL_TEMPLATES = (
    F1_TEMPLATES + F2_TEMPLATES + F3_TEMPLATES +
    F4_TEMPLATES + F5_TEMPLATES + F6_TEMPLATES +
    F7_TEMPLATES + F8_TEMPLATES + F9_TEMPLATES +
    GENERAL_TEMPLATES
)


def generate_question():
    """Generate a random farming question from templates"""
    template = random.choice(ALL_TEMPLATES)
    state, district = random.choice(STATES)
    crop1 = random.choice(CROPS)
    crop2 = random.choice([c for c in CROPS if c != crop1])

    values = {
        "acres": random.choice([0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20]),
        "soil": random.choice(SOILS),
        "district": district,
        "state": state,
        "season": random.choice(SEASONS),
        "crop": crop1,
        "crop2": crop2,
        "symptom": random.choice(SYMPTOMS),
        "week": random.randint(1, 20),
        "color": random.choice(COLORS),
        "water": random.choice(WATER),
        "ph": random.choice(PH_VALUES),
    }

    result = template
    for key, val in values.items():
        result = result.replace("{" + key + "}", str(val))
    return result


def warmup_ollama():
    """Load model into GPU memory"""
    print("Warming up Ollama...")
    resp = None
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say OK"}],
            "stream": False,
            "options": {"num_predict": 10, "num_ctx": 512}
        }, timeout=180)
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        print(f"Warmup done! Response: {content[:30]}\n")
        return True
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        return False


def get_response(question):
    """Send question to Ollama and get response"""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question}
        ],
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_ctx": 4096,
            "num_predict": 1500
        }
    }

    resp = None
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message", {})
        content = msg.get("content", "")

        if not content:
            thinking = msg.get("thinking", "")
            eval_count = data.get("eval_count", 0)
            if thinking:
                print(f"  THINKING ONLY: Used all {eval_count} tokens on thinking")
            else:
                print(f"  EMPTY: No content. eval_count={eval_count}")
            return None

        return content

    except requests.exceptions.Timeout:
        print(f"  TIMEOUT: >300 seconds")
        return None
    except requests.exceptions.ConnectionError:
        print(f"  CONNECTION ERROR: Ollama unreachable")
        return None
    except Exception as e:
        print(f"  ERROR: {type(e).__name__}: {e}")
        if resp is not None:
            print(f"  HTTP {resp.status_code}: {resp.text[:200]}")
        return None


def save_progress(completed, verbose=False):
    """Save progress to JSON"""
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(completed, f, ensure_ascii=False, indent=2)
    if verbose:
        size_kb = os.path.getsize(OUTPUT_FILE) / 1024
        print(f"  Saved {len(completed)} examples ({size_kb:.0f} KB)")


def main():
    # Load existing progress
    completed = []
    try:
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            completed = json.load(f)
        if completed:
            print(f"Resuming from {len(completed)} existing examples.\n")
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    remaining = NUM_EXAMPLES - len(completed)
    if remaining <= 0:
        print(f"Already have {len(completed)} examples. Target of {NUM_EXAMPLES} reached!")
        return

    if not warmup_ollama():
        sys.exit(1)

    # Count templates per feature
    feature_counts = {
        "F1 Crop Planner": len(F1_TEMPLATES),
        "F2 Organic Advisor": len(F2_TEMPLATES),
        "F3 Crop Health": len(F3_TEMPLATES),
        "F4 Pest ID": len(F4_TEMPLATES),
        "F5 Market Intel": len(F5_TEMPLATES),
        "F6 Video Audit": len(F6_TEMPLATES),
        "F7 ROI Calc": len(F7_TEMPLATES),
        "F8 Soil Card": len(F8_TEMPLATES),
        "F9 Weather": len(F9_TEMPLATES),
        "General": len(GENERAL_TEMPLATES),
    }

    print(f"Target: {NUM_EXAMPLES} examples ({len(completed)} done, {remaining} to go)")
    print(f"Templates: {len(ALL_TEMPLATES)} total across {len(feature_counts)} categories")
    for feat, count in feature_counts.items():
        print(f"  {feat}: {count} templates")
    print(f"Crops: {len(CROPS)} | States/Districts: {len(STATES)} | Soils: {len(SOILS)}")
    print(f"Languages: EN, HI, KN, TA, TE, MR, BN, GU, PA, OD, AS, ML")
    print(f"Output: {OUTPUT_FILE}")
    print(f"{'='*60}\n")

    consecutive_errors = 0
    total_generated = 0
    start_time = time.time()

    for i in range(remaining):
        current_num = len(completed) + 1
        question = generate_question()

        short_q = question[:75].replace("\n", " ")
        print(f"[{current_num}/{NUM_EXAMPLES}] Q: {short_q}...")

        response = get_response(question)

        if response:
            example = {
                "text": (
                    f"<start_of_turn>system\n"
                    f"{SYSTEM}\n"
                    f"<end_of_turn>\n"
                    f"<start_of_turn>user\n"
                    f"{question}\n"
                    f"<end_of_turn>\n"
                    f"<start_of_turn>model\n"
                    f"{response}\n"
                    f"<end_of_turn>"
                )
            }
            completed.append(example)
            total_generated += 1
            consecutive_errors = 0

            short_a = response[:80].replace("\n", " ")
            print(f"         A: {short_a}...")
        else:
            consecutive_errors += 1
            print(f"         SKIPPED ({consecutive_errors}/5 consecutive errors)")

            if consecutive_errors >= 5:
                print(f"\nSTOPPING: 5 consecutive errors. Saving progress.")
                save_progress(completed, verbose=True)
                print(f"Run the script again to resume from {len(completed)} examples.")
                sys.exit(1)

        # Save every 20 examples
        if total_generated > 0 and total_generated % 20 == 0:
            save_progress(completed)
            elapsed = time.time() - start_time
            rate = total_generated / (elapsed / 60) if elapsed > 0 else 0
            remaining_count = NUM_EXAMPLES - len(completed)
            eta = remaining_count / rate if rate > 0 else 0
            print(f"\n  {'='*50}")
            print(f"  CHECKPOINT: {len(completed)}/{NUM_EXAMPLES} | "
                  f"{rate:.1f}/min | ETA: {eta:.0f} min ({eta/60:.1f} hrs)")
            print(f"  {'='*50}\n")

        time.sleep(0.5)

    # Final save
    save_progress(completed, verbose=True)

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"COMPLETE!")
    print(f"  Total examples: {len(completed)}")
    print(f"  Generated this run: {total_generated}")
    print(f"  Time: {elapsed/60:.1f} minutes ({elapsed/3600:.1f} hours)")
    if elapsed > 0 and total_generated > 0:
        print(f"  Speed: {total_generated/(elapsed/60):.1f} examples/min")
    print(f"  File: {OUTPUT_FILE}")
    size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"  Size: {size_mb:.1f} MB")
    print(f"{'='*60}")

    if completed:
        print(f"\nSample preview:")
        print(completed[-1]["text"][:400])
        print("...")


if __name__ == "__main__":
    main()