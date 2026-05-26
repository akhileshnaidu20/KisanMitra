#!/bin/bash
MODEL=$1
echo "===== BENCHMARKING: $MODEL ====="
echo ""

queries=(
  "मेरी गेहूं की फसल में पीले पत्ते हो रहे हैं, क्या करूं?"
  "टमाटर में कौन सी खाद डालें और कितनी मात्रा में?"
  "धान की रोपाई का सही समय क्या है?"
  "प्याज में बैंगनी धब्बा रोग का इलाज बताएं"
  "सरसों की फसल में कीट नाशक कब डालें?"
)

total_time=0
count=0

for q in "${queries[@]}"; do
  echo "Q: $q"
  start=$(date +%s%N)
  response=$(ollama run $MODEL "$q" 2>/dev/null)
  end=$(date +%s%N)
  elapsed=$(( (end - start) / 1000000 ))
  total_time=$((total_time + elapsed))
  count=$((count + 1))
  echo "A: $response"
  echo "Time: ${elapsed}ms"
  echo "---"
done

avg=$((total_time / count))
echo ""
echo "===== RESULTS for $MODEL ====="
echo "Total queries : $count"
echo "Total time    : ${total_time}ms"
echo "Avg per query : ${avg}ms"
