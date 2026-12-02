# thesis-simulation

This repository accompanies Si Bao’s thesis. It contains the notebooks, input workbook, and Python modules used to study production scheduling in a company case. The notebooks build a manufacturing simulation and evaluate scheduling decisions using MSPSA under a hard operation continuity constraint.

## Repository structure

```text
thesis-simulation/
├── README.md
├── requirements.txt
└── company_case/
    ├── FactoryDataInput1.xlsx
    ├── MSPSA_Main.ipynb
    ├── MSPSA_Main_same_pert.ipynb
    ├── Main_same_pert_4000.ipynb
    └── helper_module/
```

[`FactoryDataInput1.xlsx`](company_case/FactoryDataInput1.xlsx) contains the simulation inputs. [`helper_module/`](company_case/helper_module/) contains the baseline simulation runner and modules for orders and materials, machine production, inspection, warehousing, finished-goods inventory, outsourcing, and shipment.

## Experiment notebooks

| Notebook | MSPSA configuration |
| --- | --- |
| [`MSPSA_Main.ipynb`](company_case/MSPSA_Main.ipynb) | Perturbation averaging, 2,000 iterations |
| [`MSPSA_Main_same_pert.ipynb`](company_case/MSPSA_Main_same_pert.ipynb) | Replication averaging with the same perturbation seed, 2,000 iterations |
| [`Main_same_pert_4000.ipynb`](company_case/Main_same_pert_4000.ipynb) | Replication averaging with the same perturbation seed, 4,000 iterations |

## Running the company case

From the repository root, install the dependencies in the Python environment you use for JupyterLab.

```bash
python -m pip install -r requirements.txt jupyterlab
cd company_case
python -m jupyterlab
```

Open the notebook for the experiment you want to run. In the first code cell, check that the workbook path points to `company_case/FactoryDataInput1.xlsx` and that the module search path includes `company_case/helper_module/`. Then restart the kernel and run all cells in order. Keep the notebook’s simulation settings and random seeds when reproducing an experiment.
