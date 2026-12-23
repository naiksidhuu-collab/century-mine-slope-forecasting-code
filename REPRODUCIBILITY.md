# Reproducibility
1. `pip install -r requirements.txt` (versions used are pinned there; Python 3.13).
2. `bash get_data.sh` (download and checksum).
3. `bash run_all.sh` (about one hour on a 4-core CPU; stops at the first failing stage). Writes work files to work/, CSV and
   markdown tables to results/, figures to figures/, and runs tests/test_pipeline.py and tests/test_bootstrap.py.
   writes the final manuscript and supplement sources with every generated number and table, and manuscript/NUMBERS_TO_UPDATE.csv.
Checked on 22 Dec 2026: a run from empty work and results folders reproduced all 73 result files and the figures.
Seeds: bootstrap SeedSequence([2026, horizon, regime]); models random_state=0; LSTM seeds 0–4.
