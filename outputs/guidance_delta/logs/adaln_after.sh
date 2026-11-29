#!/bin/zsh
# After the late shared-code test: remove the class dependence of adaLN modulation in blocks 8-15 only after s_t = 0.3, shifts only
# (mchunks_9 = shift_msa + shift_mlp) and all six chunks, seeds 16-31; then embed (light).
cd "$(dirname "$0")/../../.."  # project root (this file is in outputs/guidance_delta/logs)
O=outputs/guidance_delta; PY=.venv/bin/python
while ! grep -q "LATECODE_DONE" $O/logs/latecode.log; do sleep 60; done
C1="mcond_1.3333+mafter_1+mchunks_9+mfrom_8+mto_15"; C2="mcond_1.3333+mafter_1+mfrom_8+mto_15"
$PY bench/guidance_intervene.py --tables $O/SiT-L_2_16seeds/analysis/intervention_tables.npz --token-tables $O/SiT-L_2_tokens/analysis/token_tables.npz --weights pretrained_models/SiT-L-2-256_BiliSakura_2f02393/transformer.safetensors --out $O/SiT-L_2_night --seeds $(seq 16 31) --conditions $C1 $C2 >> $O/logs/adaln_after.log 2>&1
$PY bench/embed_light.py --run $O/SiT-L_2_night --conditions $C1 $C2 >> $O/logs/adaln_after.log 2>&1
echo ADALN_DONE >> $O/logs/adaln_after.log
