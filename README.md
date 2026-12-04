# Production Planning MSPSA

This repository accompanies Si Bao’s thesis. It contains the simulation code and MSPSA experiment notebooks for a company production-scheduling case and a three-stage production-line benchmark.

## Repository structure

```text
thesis-simulation/
├── README.md
├── requirements.txt
├── 3_prod/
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

- [`tpmax_des.py`](3_prod/tpmax_des.py) implements the TpMax discrete-event simulation used to estimate throughput for a given allocation.
- [`mspsa_new_3prod.ipynb`](3_prod/mspsa_new_3prod.ipynb) applies MSPSA to the benchmark. Its saved outputs include throughput plots, validation results, sensitivity to the initial allocation, and final allocations for 20 random seeds.

To rerun the experiment, place the required `five_variable_mspsa_tpmax.py` optimizer module in `3_prod/` alongside the notebook and simulator.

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
