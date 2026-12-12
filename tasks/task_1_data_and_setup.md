# Task 1: Data and Problem Setup

## File
- Notebook: `energy_hpo.ipynb`
- Notebook section: `Section 1: Data and Setup`
- Reads `building_energy.csv`.

## Objective
Prepare the data, model, and fitness function that all later tasks use. This is the first section of the shared notebook.

## Work
- Install and import the libraries, and define the global settings (number of runs, seeds, population size, evaluation budget, CV folds).
- Load the ready dataset and verify its shape, column names, data types, and target column (`energy_kwh`).
- Explore the data: summary statistics, missing values, target distribution, correlations.
- Split the data 80/20 (`random_state=42`) and apply median imputation fitted on the training set only.
- Define the Random Forest search space (5 hyperparameters) and the decoding of a solution into hyperparameters.
- Define the fitness function: mean 3-fold CV RMSE on the training set, with fixed folds and model seed.
- Evaluate a default Random Forest as the baseline.

## Deliverables
- Train/test sets, fitness function, baseline CV RMSE.

## Report section
Introduction, Problem Definition, Dataset Description, Model and Search Space.

## Done when
- The cells run from a clean kernel.
- The same solution always returns the same fitness.
- The test set is not used in the fitness function.
