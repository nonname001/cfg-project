#!/bin/zsh
# After the adaLN test: regenerate the inverted real images with guidance in one window only, then embed (light).
cd "$(dirname "$0")/../../.."  # project root (this file is in outputs/guidance_delta/logs)
O=outputs/guidance_delta; PY=.venv/bin/python
while ! grep -q "ADALN_DONE" $O/logs/adaln_after.log 2>/dev/null; do sleep 60; done
$PY bench/invert_regen.py --weights pretrained_models/SiT-L-2-256_BiliSakura_2f02393/transformer.safetensors --out $O/SiT-L_2_invert --images $(seq 0 23) >> $O/logs/regen.log 2>&1
$PY bench/embed_light.py --run $O/SiT-L_2_invert --conditions inv_after0.3 inv_after0.12 inv_before0.3 >> $O/logs/regen.log 2>&1
echo REGEN_DONE >> $O/logs/regen.log
