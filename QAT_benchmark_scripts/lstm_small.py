import sys, numpy as np
sys.path.insert(0,'/home/claude')
import lstm_head_test as L
for tg in ['zero_mean','unit_interval','offset_5']:
    print(f'\n### target = {tg} (val MSE, mean over 6 seeds)', flush=True)
    print(f'  {"init":<20}{"init pred std":>14}{"val@ep1":>9}{"val@ep5":>9}{"val@ep20":>10}', flush=True)
    for kd in ['sketch_g1_small','sketch_spec_g1_small']:
        R=[L.run(kd,tg,s) for s in range(6)]
        g=lambda e: np.mean([[c for c in r['curve'] if c[0]==e][0][2] for r in R])
        print(f'  {kd:<20}{np.mean([r["init_pred_std"] for r in R]):>14.3f}{g(1):>9.3f}{g(5):>9.3f}{g(20):>10.3f}', flush=True)
