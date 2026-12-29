"""
simulate.py
-----------
Runs the analyses in Case_Comparison/ that the paper is based on (about 9 minutes on 4 cores).
Every figure is kept as an object in Results_Case_Comparison/paper/raw/, so that figures.py can draw it in the
style of the paper. The printed numbers go to <name>.log in the same folder; they are the values in the tables.

    python Paper/simulate.py               # all
    python Paper/simulate.py strong_loss   # one
"""

import importlib
import os
import pickle
import subprocess
import sys
import time

from style import HERE, RAW, cc, plt

RUNS = {
    'picked_curve': 'Fig. 3, Fig. 2',
    'theory': 'Fig. 5, Fig. 7, Table 5',
    'picked_springs': 'Fig. 10, Table 10',
    'theory_equations': 'Fig. 9, Fig. 11, Table 9, Section 4.6',
    'law_study': 'Fig. 6 (first 24 cases)',
    'more_cases': 'other 12 cases of the parametric study',
    'three_links': 'Fig. 8, Table 8',
    'nonlinearity_law': 'Fig. 13',
    'bouncing_mass': 'Fig. 12, Table C2',
    'impact_laws': 'Appendix C',
    'strong_loss': 'Fig. B1, Table B1, Appendix B',
}


def keep(fig, _, name):
    with open(os.path.join(RAW, os.path.splitext(name)[0] + '.pkl'), 'wb') as file:
        pickle.dump(fig, file)
    plt.close(fig)


def run(name):
    cc.save = keep
    main = importlib.import_module(name).main
    main('dashpot') if name == 'theory_equations' else main()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--here']:
        run(sys.argv[2])
    else:
        for name in sys.argv[1:] or RUNS:
            start = time.time()
            with open(os.path.join(RAW, name + '.log'), 'w') as log:
                subprocess.run(
                    [sys.executable, os.path.join(HERE, 'simulate.py'), '--here', name], stdout=log, check=True
                )
            print(f'{name}: {time.time() - start:.0f} s   {RUNS.get(name, "")}', flush=True)
