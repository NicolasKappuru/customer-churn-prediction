"""W6 · Step 6: clinical evaluation, master table, ablations and fairness.

Scores every run in ``artifacts/predictions`` on test set C at operating points
chosen on ``tune``; see ``src/evaluate_medical.py``.

    python 06_evaluate_medical.py
"""

from src.evaluate_medical import main

if __name__ == "__main__":
    main()
