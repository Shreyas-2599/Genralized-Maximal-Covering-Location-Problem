# Generalized Maximal Covering Location Problem (GMCLP)

This repository contains Python code for the GMCLP experiments.

## Files and folders

```text
GMCLP/
├── README.md
├── requirements.txt
├── run_orlib.py
├── run_t1.py
├── OR Instances/
│   └── pmed1.txt ... pmed40.txt
└── TESTSET_T1_instances_lowbudget/
    └── T1-NU-*.txt
```

Put the instance folders in the same folder as the Python files. Run the commands below from that folder.

## Setup

You need Python 3.10 or later and a working Gurobi license.

Install the Python packages:

```bash
python -m pip install -r requirements.txt
```

## Run the experiments

For the OR-Library instances:

```bash
python run_orlib.py
```

For the T1 instances with a facility budget of at most 10:

```bash
python run_t1.py
```

The OR-Library script uses the coverage radii listed in the code and alternating customer weights of +1 and -1. The T1 script reads the customer weights and coverage sets from the instance files.

## Methods

- **Gurobi:** Solves the original GMCLP formulation.
- **Lv-IDT:** Uses presolving, isomorphic aggregation, dominance reduction, and two-customer inequalities (2-CI).
- **Proposed-B&C:** Uses presolving, aggregate negative-customer constraints, violated disaggregate constraints, 2-CI, three-customer inequalities (3-CI), budget inequalities, and a primal heuristic.


Both scripts use a single Gurobi thread and a time limit of 7,200 seconds per solve. Other settings are in the Python files.
