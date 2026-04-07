import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os

# Set seed for reproducibility
np.random.seed(42)

# Parameters
n_neurons = 100
n_timepoints = 500
n_clusters = 4

def generate_data():
    print("Generating neural metadata...")
    # 1. Neuron Metadata (3D coordinates and types)
    neuron_ids = [f"N{i:03d}" for i in range(n_neurons)]
    
    # Create 3D clusters of neurons
    coords = []
    cell_types = []
    for i in range(n_clusters):
        center = np.random.uniform(0, 100, 3)
        cluster_coords = center + np.random.normal(0, 10, (n_neurons // n_clusters, 3))
        coords.append(cluster_coords)
        cell_types.extend(["Excitatory" if np.random.rand() > 0.2 else "Inhibitory"] * (n_neurons // n_clusters))
    
    coords = np.vstack(coords)
    df_metadata = pd.DataFrame({
        'neuron_id': neuron_ids,
        'x': coords[:, 0],
        'y': coords[:, 1],
        'z': coords[:, 2],
        'cell_type': cell_types
    })

    print("Generating neural activity...")
    # 2. Neural Activity (Spike trains and Calcium traces)
    # Simulate correlated activity within clusters
    activity = np.zeros((n_neurons, n_timepoints))
    time = np.linspace(0, 10, n_timepoints)
    
    for i in range(n_clusters):
        # Shared latent signal for the cluster
        latent = np.sin(time * np.random.uniform(0.5, 2.0)) + np.random.normal(0, 0.1, n_timepoints)
        start_idx = i * (n_neurons // n_clusters)
        end_idx = (i + 1) * (n_neurons // n_clusters)
        
        for j in range(start_idx, end_idx):
            # Individual neuron activity = latent + noise
            activity[j, :] = latent + np.random.normal(0, 0.5, n_timepoints)
            # Normalize to [0, 1]
            activity[j, :] = (activity[j, :] - activity[j, :].min()) / (activity[j, :].max() - activity[j, :].min())

    # Create a long-format dataframe for activity (better for some Dash plots)
    df_activity = pd.DataFrame(activity, index=neuron_ids, columns=[f"T{t:03d}" for t in range(n_timepoints)])
    
    print("Computing dimensionality reduction...")
    # 3. Dimensionality Reduction (PCA & t-SNE)
    pca = PCA(n_components=3)
    pca_results = pca.fit_transform(activity)
    
    tsne = TSNE(n_components=2, perplexity=30, max_iter=300)
    tsne_results = tsne.fit_transform(activity)
    
    df_metadata['pca_1'] = pca_results[:, 0]
    df_metadata['pca_2'] = pca_results[:, 1]
    df_metadata['pca_3'] = pca_results[:, 2]
    df_metadata['tsne_1'] = tsne_results[:, 0]
    df_metadata['tsne_2'] = tsne_results[:, 1]

    # Save files
    os.makedirs('data', exist_ok=True)
    df_metadata.to_csv('data/neuron_metadata.csv', index=False)
    df_activity.to_csv('data/neural_activity.csv')
    
    print(f"Successfully generated data for {n_neurons} neurons across {n_timepoints} timepoints.")
    print("Files saved in 'data/' directory.")

if __name__ == "__main__":
    generate_data()
