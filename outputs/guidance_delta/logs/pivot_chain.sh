#!/bin/zsh
# Pivot experiments, one GPU job at a time (~4 GB each): real-image inversion (images 0-23 per class), light embedding, then the
# plain-w family on seeds 16-47 and its light embedding. Each step logs DONE <step> to pivot_progress.log.
cd "$(dirname "$0")/../../.."  # project root (this file is in outputs/guidance_delta/logs)
O=outputs/guidance_delta; PY=.venv/bin/python; L=$O/logs/pivot_progress.log
W=pretrained_models/SiT-L-2-256_BiliSakura_2f02393/transformer.safetensors
T=$O/SiT-L_2_16seeds/analysis/intervention_tables.npz; TT=$O/SiT-L_2_tokens/analysis/token_tables.npz
step() { echo "$(date +%H:%M:%S) DONE $1" >> $L }
$PY bench/invert_real.py --weights $W --out $O/SiT-L_2_invert --images $(seq 1 23) >> $O/logs/invert.log 2>&1 && step invert
/usr/bin/time -l $PY bench/embed_light.py --run $O/SiT-L_2_invert >> $O/logs/invert_embed.log 2>&1 && step invert_embed
$PY bench/guidance_intervene.py --tables $T --token-tables $TT --weights $W --out $O/SiT-L_2_night --seeds $(seq 16 47) --conditions wall_1.5 wall_2 wall_2.5 wall_3.5 wall_5 >> $O/logs/wfamily.log 2>&1 && step wfamily
$PY bench/embed_light.py --run $O/SiT-L_2_night --conditions wall_1.5 wall_2 wall_2.5 wall_3.5 wall_5 >> $O/logs/wfamily_embed.log 2>&1 && step wfamily_embed
