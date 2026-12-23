import sys, numpy as np
sys.path.insert(0, '/home/claude')
import lstm_head_test as L
for tg in ['offset_5', 'unit_interval']:
    print(f'\n### target = {tg} (val MSE, mean over 4 seeds)', flush=True)
    print(f'  {"setting":<22}{"val@ep1":>9}{"val@ep5":>9}{"val@ep20":>10}', flush=True)
    for label, kind, lr in [('geo  lr=5e-3', 'geo', 5e-3), ('glorot lr=5e-3', 'glorot', 5e-3),
                            ('glorot lr=1.5e-2', 'glorot', 1.5e-2), ('glorot lr=5e-2', 'glorot', 5e-2)]:
        L.LR = lr
        R = [L.run(kind, tg, s) for s in range(4)]
        g = lambda e: np.mean([[c for c in r['curve'] if c[0] == e][0][2] for r in R])
        print(f'  {label:<22}{g(1):>9.3f}{g(5):>9.3f}{g(20):>10.3f}', flush=True)
