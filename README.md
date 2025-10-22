# Multicollinearity Analysis and PCA

This project provides a Python script for analyzing multicollinearity in tabular datasets and visualizing principal components using PCA.

## Usage
Run the script from the command line:
```bash
python multicollinearity_analysis.py [options]
```
## Requirements

- Python 3.12+
- Dependencies are declared in `pyproject.toml`

## Setup

Install uv(if needed) and sync dependencies:

```
git clone https://github.com/tywin812/DA-3-06.git
cd DA-3-06

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc

# Create .venv and install project deps
uv sync
source .venv/bin/activate

```

### Options
- `--data_source` (default: 'boston')
    - 'boston' to use the Boston Housing dataset
    - or path to your CSV file
- `--correlation_threshold` (default: 0.9)
    - Threshold for considering features as highly correlated
- `--n_components` (default: 2)
    - Number of PCA components to compute
- `--random_state` (default: 42)
    - Random seed for reproducibility
- `--output_dir` (default: './analysis_results')
    - Directory to save output plots

### Example
```bash
python multicollinearity_analysis.py --data_source boston --correlation_threshold 0.9 --n_components 2 --output_dir ./results
```

Or with your own CSV:
```bash
python multicollinearity_analysis.py --data_source path/to/your/data.csv --correlation_threshold 0.8 --n_components 2
```

## Output
- `correlation_matrix.png`: Heatmap of feature correlations
- `pca_analysis.png`: Scatter plot of first two PCA components and feature loadings
