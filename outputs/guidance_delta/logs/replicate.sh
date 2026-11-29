#!/bin/zsh
# After the window regeneration: replicate the mechanistic causal tests on seeds 32-47, then (if before 08:45) the same full adaLN
# removal in the late blocks 16-23 on seeds 16-31. Light embedding after each. Stops starting new jobs at 08:45.
cd "$(dirname "$0")/../../.."  # project root (this file is in outputs/guidance_delta/logs)
O=outputs/guidance_delta; PY=.venv/bin/python
T=$O/SiT-L_2_16seeds/analysis/intervention_tables.npz; TT=$O/SiT-L_2_tokens/analysis/token_tables.npz
W=pretrained_models/SiT-L-2-256_BiliSakura_2f02393/transformer.safetensors
LATE=$(date -j -f "%Y-%m-%d %H:%M" "2026-11-29 08:45" +%s)
while ! grep -q "REGEN_DONE" $O/logs/regen.log 2>/dev/null; do sleep 60; done
C="mcond_1.3333+mafter_1+mfrom_8+mto_15 mcond_1.3333+mafter_1+mchunks_9+mfrom_8+mto_15 tfeat_0+tfeatlate_1.3333 tfeatwrong_0+tfeatlate_1.3333"
$PY bench/guidance_intervene.py --tables $T --token-tables $TT --weights $W --out $O/SiT-L_2_night --seeds $(seq 32 47) --conditions ${=C} >> $O/logs/replicate.log 2>&1
$PY bench/embed_light.py --run $O/SiT-L_2_night --conditions ${=C} >> $O/logs/replicate.log 2>&1
echo REPLICATE_DONE >> $O/logs/replicate.log
if [ $(date +%s) -lt $LATE ]; then
  C2="mcond_1.3333+mafter_1+mfrom_16+mto_23"
  $PY bench/guidance_intervene.py --tables $T --token-tables $TT --weights $W --out $O/SiT-L_2_night --seeds $(seq 16 31) --conditions $C2 >> $O/logs/replicate.log 2>&1
  $PY bench/embed_light.py --run $O/SiT-L_2_night --conditions $C2 >> $O/logs/replicate.log 2>&1
  echo LATEBLOCKS_DONE >> $O/logs/replicate.log
fi
