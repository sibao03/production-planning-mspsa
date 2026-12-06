# Production Planning MSPSA

This repository accompanies Si Bao’s thesis and CISS '27 paper. It contains the simulation code and MSPSA experiment notebooks for a company production-scheduling case and a three-stage production-line benchmark.

## Repository structure

```text
thesis-simulation/
├── README.md
├── requirements.txt
├── 3_prod/
│   ├── New_dspsa_five_integer.ipynb
│   ├── mspsa_hyperparameter_tuning_quick.ipynb
│   ├── mspsa_new_3prod.ipynb
│   └── tpmax_des.py
└── company_case/
    ├── FactoryDataInput1.xlsx
    ├── MSPSA_Main.ipynb
    ├── MSPSA_Main_same_pert.ipynb
    ├── Main_same_pert_4000.ipynb
    └── helper_module/
```

## Three-stage production-line benchmark

This folder contains the simulator and notebooks for the three-stage production-line benchmark used in the CISS paper. The experiments first apply DSPSA to the original all-integer problem, then use MSPSA to jointly choose continuous service rates and integer buffer capacities.

| File | Purpose |
| --- | --- |
| [`tpmax_des.py`](3_prod/tpmax_des.py) | Python implementation of the TpMax discrete-event simulator used to estimate throughput. |
| [`New_dspsa_five_integer.ipynb`](3_prod/New_dspsa_five_integer.ipynb) | Runs the DSPSA baseline for the original problem, where all five decision variables are integers. |
| [`mspsa_hyperparameter_tuning_quick.ipynb`](3_prod/mspsa_hyperparameter_tuning_quick.ipynb) | Tunes the MSPSA gain coefficients in preliminary runs. |
| [`mspsa_new_3prod.ipynb`](3_prod/mspsa_new_3prod.ipynb) | Runs the 200- and 2,000-iteration MSPSA experiments and reports throughput, sensitivity to the starting design, and buffer allocation recovery across random seeds. |

All three notebooks import `five_variable_mspsa_tpmax.py`. To rerun them, place that module in `3_prod/` alongside the notebooks and `tpmax_des.py`.

## Company case

The company-case notebooks evaluate production-scheduling decisions under a hard operation continuity constraint. [`FactoryDataInput1.xlsx`](company_case/FactoryDataInput1.xlsx) contains the simulation inputs, and [`helper_module/`](company_case/helper_module/) contains the baseline runner and supporting simulation modules.

| Notebook | MSPSA configuration |
| --- | --- |
| [`MSPSA_Main.ipynb`](company_case/MSPSA_Main.ipynb) | Perturbation averaging, 2,000 iterations |
| [`MSPSA_Main_same_pert.ipynb`](company_case/MSPSA_Main_same_pert.ipynb) | Replication averaging with a shared perturbation, 2,000 iterations |
| [`Main_same_pert_4000.ipynb`](company_case/Main_same_pert_4000.ipynb) | Replication averaging with a shared perturbation, 4,000 iterations |

## Running the notebooks

From the repository root, install the dependencies and start JupyterLab in the same Python environment.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

Open the notebook from its experiment folder. For the company case, verify that the first code cell locates `FactoryDataInput1.xlsx` beside the notebook and imports the Python modules from `helper_module/`. Restart the kernel and run all cells in order. Keep the notebook’s simulation settings and seeds to repeat the recorded experiment.
