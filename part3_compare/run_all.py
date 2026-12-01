"""The whole ImageNet comparison in one resumable command: python run_all.py

  1. tune   CFG sweep + every setting in tuning.GRID, 1000 images each (1 per class)   -> runs/fid/tuning_1000.csv
  2. pick   one setting per method by tuning.choose (gain over CFG at the same IS)    -> runs/fid/chosen.json
  3. final  CFG sweep + the picked settings, 3000 images each (3 per class)            -> runs/fid/metrics_3000.csv
  4. sweep  Score at w = 2, 3, 4 (tuning.SWEEP), 3000 images each, vs the CFG curve    -> runs/fid/sweep_3000.csv
  5. sweep  every other method at w = 3, 4, 6 (tuning.METHOD_SWEEP)                    -> runs/fid/sweep_methods_3000.csv

Every image of a method is reused by later stages (the first 1000 images are the same in 1 and 3), and finished
shards are skipped, so stopping and rerunning continues where it left off.
Time from scratch on an RTX 5070 Ti Laptop GPU (1000 images = 12 min): tuning 29 x 12 min = 5.8 h, final
15 x 2 more shards = 6 h, sweep 4 x 3 shards = 2.4 h, features and metrics about 30 min; about 15 h in total.
"""
import json

import fid_eval
import tuning
from common import write_csv
from fid_sample import OUT, load_generator, sample_method

N_TUNE, N_FINAL = 1000, 3000


def main():
    generator = load_generator()
    tune = tuning.CFG + [s for specs in tuning.GRID.values() for s in specs]
    for spec in tune:
        sample_method(generator, spec, N_TUNE)
    chosen, rows = tuning.choose(fid_eval.evaluate(tune, N_TUNE))
    write_csv(rows, OUT / f"tuning_{N_TUNE}.csv")
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=2))
    print("chosen:", json.dumps(chosen, indent=2), flush=True)

    final = tuning.CFG + list(chosen.values())
    for spec in final:
        sample_method(generator, spec, N_FINAL)
    fid_eval.evaluate(final, N_FINAL)

    sweep = [s for specs in tuning.SWEEP.values() for s in specs]
    for spec in sweep:
        sample_method(generator, spec, N_FINAL)
    fid_eval.evaluate(tuning.CFG + sweep, N_FINAL, out=OUT / f"sweep_{N_FINAL}.csv")

    others = [s for specs in tuning.METHOD_SWEEP.values() for s in specs]
    for spec in others:
        sample_method(generator, spec, N_FINAL)
    fid_eval.evaluate(tuning.CFG + others, N_FINAL, out=OUT / f"sweep_methods_{N_FINAL}.csv")


if __name__ == "__main__":
    main()
