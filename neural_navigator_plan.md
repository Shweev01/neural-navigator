# The Neural Navigator: Project Plan

## 1. Data Strategy
Since real-world neural datasets (like Allen Institute's) are often massive (GBs/TBs) and require specialized libraries (`spikeinterface`, `zarr`), we will:
- **Generate a Synthetic Dataset**: Create a realistic "Neural Activity" dataset using Python. This ensures the dashboard is portable, fast, and demonstrates all requested features without requiring massive downloads or AWS S3 access.
- **Data Components**:
    - **Neuron Metadata**: IDs, 3D coordinates (x, y, z), and cell types (Excitatory, Inhibitory).
    - **Spike Trains**: Binary activity over time for each neuron.
    - **Calcium Traces**: Continuous activity signals (simulating calcium imaging).
    - **Connectivity Matrix**: Synaptic weights between neurons.

## 2. Dashboard Architecture (Plotly Dash)
- **Layout**: Multi-tab or sidebar-based navigation.
- **Features**:
    - **3D Neural Map**: Interactive 3D scatter plot of neurons. Users can click a neuron to see its specific activity.
    - **Activity Heatmap**: Time-series heatmap showing firing patterns across the population.
    - **Dimensionality Reduction**: PCA and t-SNE plots to visualize population dynamics in 2D/3D.
    - **Statistical Analysis**: Distribution of firing rates, connectivity histograms.

## 3. Tech Stack
- **Framework**: `dash`, `dash-bootstrap-components`
- **Visualization**: `plotly.graph_objects`, `plotly.express`
- **Data Processing**: `pandas`, `numpy`, `scikit-learn`
- **Styling**: Custom CSS for a "Neural/Dark Mode" aesthetic.

## 4. Implementation Steps
1. **Phase 2**: Script to generate `neural_data.csv` and `neuron_metadata.csv`.
2. **Phase 3**: Develop `app.py` with Dash layout and callbacks.
3. **Phase 4**: Add PCA/t-SNE computation and interactive 3D features.
4. **Phase 5**: Final polish and documentation.
