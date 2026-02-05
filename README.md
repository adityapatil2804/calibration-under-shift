\# Calibration Under Distribution Shift (CIFAR-10 -> CIFAR-10-C)



This project studies \*\*confidence calibration\*\* of deep classifiers under \*\*distribution shift\*\*.

We evaluate a ResNet-34 trained on CIFAR-10 and test it on CIFAR-10-C corruptions (5 severity levels).



We run three paper-style experiments:



1\. \*\*Experiment 1 (Baseline):\*\* Diagnose calibration breakdown under shift  

2\. \*\*Experiment 2 (Post-hoc):\*\* Temperature scaling (fit on ID validation, apply on all shifts)  

3\. \*\*Experiment 3 (Training-time):\*\* Label smoothing (ε = 0.1) with identical training setup



---



\## Key Outputs (What this project produces)



\- CSV logs for CIFAR-10-C evaluation across corruptions, severities, and seeds:

&nbsp; - `results/cifar10c\_all\_seeds.csv` (baseline)

&nbsp; - `results/cifar10c\_all\_seeds\_temp\_scaled.csv` (temperature scaled)

&nbsp; - `results/cifar10c\_all\_seeds\_ls.csv` (label smoothing)



\- Plots:

&nbsp; - Accuracy / ECE / Confident-Wrong vs severity (3-way comparison)

&nbsp; - Reliability diagrams (example corruption + severity)



\- Paper-ready tables (CSV + Markdown):

&nbsp; - Overall summary table, severity-wise table, per-corruption table, deltas, top-worst, top-improved

&nbsp; - Saved in: `results/tables/`



Metrics:

\- \*\*ACC\*\*: accuracy

\- \*\*ECE\*\*: expected calibration error

\- \*\*CW\*\*: confident-wrong rate (confidence > 0.9 and incorrect)



---



\## Environment Setup



Create venv and install dependencies:



```bash

python -m venv .venv

\# Windows PowerShell:

.\\.venv\\Scripts\\Activate.ps1

pip install -r requirements.txt



