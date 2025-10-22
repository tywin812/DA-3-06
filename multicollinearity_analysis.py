import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')


def load_data(source: str = 'boston') -> pd.DataFrame:
    """
    Loads a dataset from various sources.
    
    Parameters:
        source (str): Type of data source ('boston' or 'path/to/file.csv').
    
    Returns:
        pd.DataFrame: Loaded data.
    
    Raises:
        ValueError: If the source is not supported.
        FileNotFoundError: If the file is not found.
    """
    try:
        if source.lower() == 'boston':
            data_url = "http://lib.stat.cmu.edu/datasets/boston"
            raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)
            data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])  
            target = raw_df.values[1::2, 2]  
            full_data = np.column_stack([data, target])  
            feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS',
                             'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']
            dataset = pd.DataFrame(full_data, columns=feature_names)
        elif isinstance(source, str) and source.endswith('.csv'):
            dataset = pd.read_csv(source)
        else:
            raise ValueError(f"Unsupported source: {source}")
        
        print(f"Data loaded successfully. Shape: {dataset.shape}")
        return dataset
    
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        raise


def analyze_collinearity(
    dataset: pd.DataFrame,
    correlation_threshold: float = 0.9
) -> Dict:
    """
    Analyzes multicollinearity in the dataset.
    
    Parameters:
        dataset (pd.DataFrame): Input data.
        correlation_threshold (float): Correlation threshold (default 0.9).
    
    Returns:
        dict: Analysis results including:
            - correlation_matrix: Correlation matrix
            - high_corr_pairs: Pairs of features with high correlation
            - correlation_threshold: Used threshold
    """
    try:
        numeric_data = dataset.select_dtypes(include=[np.number])

        if numeric_data.shape[1] < 2:
            raise ValueError("Not enough numeric features for correlation analysis")

        corr_matrix = numeric_data.corr()

        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                corr_value = abs(corr_matrix.iloc[i, j])
                if corr_value > correlation_threshold:
                    high_corr_pairs.append((
                        corr_matrix.columns[i],
                        corr_matrix.columns[j],
                        corr_matrix.iloc[i, j]
                    ))

        high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

        results = {
            'correlation_matrix': corr_matrix,
            'high_corr_pairs': high_corr_pairs,
            'correlation_threshold': correlation_threshold,
            'numeric_columns': list(numeric_data.columns)
        }

        print(f"\n{'='*70}")
        print("STEP 1: CORRELATION ANALYSIS")
        print(f"{'='*70}")
        print(f"Found pairs with correlation > {correlation_threshold}: {len(high_corr_pairs)}")

        if high_corr_pairs:
            print("\nPairs of features with high correlation:")
            for feat1, feat2, corr_val in high_corr_pairs[:5]:
                print(f"  {feat1:12} <-> {feat2:12}: {corr_val:7.4f}")
            if len(high_corr_pairs) > 10:
                print(f"  ... and {len(high_corr_pairs) - 10} more pairs")

        return results

    except Exception as e:
        print(f"Error during correlation analysis: {str(e)}")
        raise


def remove_high_corr_features(
    dataset: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    correlation_threshold: float = 0.9,
    keep_target: Optional[str] = None
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Removes highly correlated features, keeping the more informative ones.
    
    Parameters:
        dataset (pd.DataFrame): Original data.
        corr_matrix (pd.DataFrame): Correlation matrix.
        correlation_threshold (float): Threshold value.
        keep_target (str): Name of the target feature (will not be removed).
    
    Returns:
        tuple: (Dataset with removed features, list of removed features)
    """
    try:
        to_drop = set()

        for i in range(len(corr_matrix.columns)):
            if corr_matrix.columns[i] in to_drop:
                continue

            for j in range(i + 1, len(corr_matrix.columns)):
                if corr_matrix.columns[j] in to_drop:
                    continue

                if abs(corr_matrix.iloc[i, j]) > correlation_threshold:
                    var_i = dataset[corr_matrix.columns[i]].var()
                    var_j = dataset[corr_matrix.columns[j]].var()

                    if keep_target and corr_matrix.columns[j] == keep_target:
                        to_drop.add(corr_matrix.columns[i])
                    elif keep_target and corr_matrix.columns[i] == keep_target:
                        to_drop.add(corr_matrix.columns[j])
                    elif var_i < var_j:
                        to_drop.add(corr_matrix.columns[i])
                    else:
                        to_drop.add(corr_matrix.columns[j])

        removed_features = list(to_drop)
        filtered_dataset = dataset.drop(columns=removed_features, errors='ignore')

        print(f"\n{'='*70}")
        print("STEP 2: REMOVING HIGHLY CORRELATED FEATURES")
        print(f"{'='*70}")
        print(f"Removed features: {len(removed_features)}")
        if removed_features:
            print(f"  Removed features: {', '.join(removed_features)}")
        print(f"Remaining features: {filtered_dataset.shape[1]}")

        return filtered_dataset, removed_features

    except Exception as e:
        print(f"Error while removing correlated features: {str(e)}")
        raise

def preprocess_and_pca(
    dataset: pd.DataFrame,
    n_components: int = 2,
    random_state: int = 42
) -> Dict:
    """
    Scales the data and applies PCA.
    
    Parameters:
        dataset (pd.DataFrame): Original data.
        n_components (int): Number of components for PCA.
        random_state (int): Random seed for reproducibility.
    
    Returns:
        dict: PCA results including:
            - X_scaled: Scaled data
            - X_pca: Data transformed by PCA
            - pca_model: Trained PCA model
            - scaler: Trained scaler
            - explained_variance_ratio: Explained variance
    """
    try:
        numeric_data = dataset.select_dtypes(include=[np.number])

        if numeric_data.shape[1] == 0:
            raise ValueError("No numeric data for PCA")

        n_features = numeric_data.shape[1]
        if n_components > n_features:
            print(f"Warning: Requested {n_components} components, but only {n_features} features available.")
            n_components = n_features

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(numeric_data)

        pca = PCA(n_components=n_components, random_state=random_state)
        X_pca = pca.fit_transform(X_scaled)

        print(f"\n{'='*70}")
        print("STEP 3: APPLYING PCA")
        print(f"{'='*70}")
        print(f"PCA applied successfully")
        print(f"  Original features: {numeric_data.shape[1]}")
        print(f"  Components after PCA: {n_components}")

        results = {
            'X_scaled': X_scaled,
            'X_pca': X_pca,
            'pca_model': pca,
            'scaler': scaler,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'feature_names': list(numeric_data.columns),
            'cumsum_variance': np.cumsum(pca.explained_variance_ratio_)
        }

        return results

    except Exception as e:
        print(f"Error during PCA: {str(e)}")
        raise


def visualize_pca_components(pca_results: Dict, output_dir: str = '.') -> None:
    """
    Visualizes the first 2 PCA components and explained variance.
    
    Parameters:
        pca_results (dict): PCA results.
        output_dir (str): Directory to save plots.
    """
    try:
        print(f"\n{'='*70}")
        print("STEP 4: PCA COMPONENTS VISUALIZATION")
        print(f"{'='*70}")

        X_pca = pca_results['X_pca']
        explained_var = pca_results['explained_variance_ratio']
        cumsum_var = pca_results['cumsum_variance']

        if X_pca.shape[1] < 2:
            print("Warning: Not enough components for visualization (need >= 2)")
            return

        fig = plt.figure(figsize=(8, 6))

        # Only plot the first 2 PCA components and feature loadings
        ax1 = plt.subplot(1, 2, 1)
        scatter = ax1.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6, c=range(len(X_pca)),
                    cmap='viridis', edgecolors='k', linewidth=0.5)
        ax1.set_xlabel(f'PC1 ({explained_var[0]:.2%} variance)', fontsize=11, fontweight='bold')
        ax1.set_ylabel(f'PC2 ({explained_var[1]:.2%} variance)', fontsize=11, fontweight='bold')
        ax1.set_title('Projection onto first 2 principal components', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax1, label='Sample index')

        ax2 = plt.subplot(1, 2, 2)
        pca_model = pca_results['pca_model']
        feature_names = pca_results['feature_names']
        n_features_shown = min(8, len(feature_names))

        loadings = pca_model.components_[:2, :n_features_shown].T
        x_pos = np.arange(n_features_shown)
        width = 0.35

        ax2.bar(x_pos - width/2, loadings[:, 0], width, label='PC1', alpha=0.7, color='steelblue', edgecolor='black')
        ax2.bar(x_pos + width/2, loadings[:, 1], width, label='PC2', alpha=0.7, color='coral', edgecolor='black')
        ax2.set_xlabel('Features', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Loading', fontsize=11, fontweight='bold')
        ax2.set_title('Feature loadings on PC1 and PC2', fontsize=12, fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(feature_names[:n_features_shown], rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.axhline(y=0, color='black', linewidth=0.8)

        plt.tight_layout()

        output_path = os.path.join(output_dir, 'pca_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved: {output_path}")
        plt.show()

    except Exception as e:
        print(f"Error during visualization: {str(e)}")
        raise


def visualize_correlation_matrix(corr_matrix: pd.DataFrame, output_dir: str = '.') -> None:
    """
    Visualizes the correlation matrix as a heatmap.
    
    Parameters:
        corr_matrix (pd.DataFrame): Correlation matrix.
        output_dir (str): Directory to save the plot.
    """
    try:
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   fmt='.2f', square=True, linewidths=0.5,
                   cbar_kws={"shrink": 0.8}, vmin=-1, vmax=1)
        plt.title('Feature correlation matrix', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()

        output_path = os.path.join(output_dir, 'correlation_matrix.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Correlation matrix saved: {output_path}")
        plt.show()

    except Exception as e:
        print(f"Error saving correlation matrix: {str(e)}")

def explain_variance_contribution(pca_results: Dict) -> None:
    """
    Prints a detailed explanation of the contribution of PCA components.
    
    Parameters:
        pca_results (dict): PCA results.
    """
    print(f"\n{'='*70}")
    print("STEP 5: EXPLAINING COMPONENT CONTRIBUTION")
    print(f"{'='*70}\n")
    
    explained_var = pca_results['explained_variance_ratio']
    cumsum_var = pca_results['cumsum_variance']
    pca_model = pca_results['pca_model']
    feature_names = pca_results['feature_names']
    
    print("EXPLAINED VARIANCE:\n")
    
    for i, (var, cumsum) in enumerate(zip(explained_var, cumsum_var)):
        print(f"  Component {i+1}: {var:.4f} ({var*100:.2f}%) | Cumulative: {cumsum:.4f} ({cumsum*100:.2f}%)")
    
    print(f"\nFEATURE LOADINGS (correlation with principal components):\n")
    
    n_components = min(2, len(explained_var))
    loadings = pca_model.components_[:n_components].T * np.sqrt(pca_model.explained_variance_[:n_components])
    
    for i in range(n_components):
        print(f"  Principal Component {i+1}:")
        sorted_idx = np.argsort(np.abs(loadings[:, i]))[::-1]
        for idx in sorted_idx[:5]: 
            loading_val = loadings[idx, i]
            print(f"    {feature_names[idx]:12}: {loading_val:7.4f}")
        print()
    
    print(f"INTERPRETATION:\n")
    
    total_variance_pc1_pc2 = cumsum_var[min(1, len(cumsum_var)-1)]
    print(f"  The first 2 components explain {total_variance_pc1_pc2*100:.2f}% of the variance")
    print(f"  This is a good representation of the original data in 2D space")

def main(
    data_source: str = 'boston',
    correlation_threshold: float = 0.9,
    n_components: int = 2,
    random_state: int = 42,
    output_dir: str = '.'
) -> Dict:
    """
    Performs a complete multicollinearity analysis and applies PCA.
    
    Parameters:
        data_source (str): Data source ('boston' or path to CSV file).
        correlation_threshold (float): Correlation threshold for feature removal.
        n_components (int): Number of PCA components.
        random_state (int): Random seed for reproducibility.
        output_dir (str): Directory to save results.
    
    Returns:
        dict: Full analysis results.
    """
    try:
        print("\n" + "="*70)
        print("COMPREHENSIVE MULTICOLLINEARITY ANALYSIS AND FEATURE SELECTION")
        print("="*70 + "\n")

        os.makedirs(output_dir, exist_ok=True)

        print("Loading data...")
        dataset = load_data(data_source)

        corr_results = analyze_collinearity(dataset, correlation_threshold)

        visualize_correlation_matrix(corr_results['correlation_matrix'], output_dir)

        filtered_dataset, removed_features = remove_high_corr_features(
            dataset,
            corr_results['correlation_matrix'],
            correlation_threshold
        )

        pca_results = preprocess_and_pca(filtered_dataset, n_components, random_state)

        visualize_pca_components(pca_results, output_dir)

        explain_variance_contribution(pca_results)

        print(f"\n{'='*70}")
        print("FINAL STATISTICS")
        print(f"{'='*70}")
        print(f"Original number of features: {dataset.shape[1]}")
        print(f"Removed features: {len(removed_features)}")
        print(f"Remaining features: {filtered_dataset.shape[1]}")
        print(f"Number of PCA components: {n_components}")
        print(f"Total explained variance: {np.sum(pca_results['explained_variance_ratio']):.4f} ({np.sum(pca_results['explained_variance_ratio'])*100:.2f}%)")
        print(f"Results saved in: {output_dir}")
        print(f"{'='*70}\n")

        return {
            'dataset': dataset,
            'filtered_dataset': filtered_dataset,
            'removed_features': removed_features,
            'correlation_results': corr_results,
            'pca_results': pca_results
        }

    except Exception as e:
        print(f"\nCritical error: {str(e)}")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multicollinearity analysis and PCA")
    parser.add_argument('--data_source', type=str, default='boston', help="Data source: 'boston' or path to CSV file")
    parser.add_argument('--correlation_threshold', type=float, default=0.9, help="Correlation threshold for feature removal")
    parser.add_argument('--n_components', type=int, default=2, help="Number of PCA components")
    parser.add_argument('--random_state', type=int, default=52, help="Random seed for reproducibility")
    parser.add_argument('--output_dir', type=str, default='./analysis_results', help="Directory to save results")

    args = parser.parse_args()

    results = main(
        data_source=args.data_source,
        correlation_threshold=args.correlation_threshold,
        n_components=args.n_components,
        random_state=args.random_state,
        output_dir=args.output_dir
    )
