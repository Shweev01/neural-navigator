# 🧠 The Neural Navigator

The Neural Navigator is a powerful, interactive data analysis tool built with **Plotly Dash** for exploring complex neural datasets. It allows researchers to visualize spatial distributions, population activity patterns, and latent space dynamics in a single, cohesive interface.

## 🚀 Features

- **3D Neural Map**: Explore the spatial organization of neurons in 3D. Filter by cell type and click on individual neurons to see their specific activity.
- **Population Activity Heatmap**: Visualize the firing patterns of hundreds of neurons over time to identify synchronized activity or unique temporal signatures.
- **Latent Space Explorer**: Use dimensionality reduction (PCA and t-SNE) to uncover hidden structures in high-dimensional neural activity.
- **Single Neuron Trace**: Deep dive into the activity of a single neuron with interactive time-series plots.

## 🛠️ Tech Stack

- **Framework**: [Plotly Dash](https://dash.plotly.com/)
- **Styling**: [Dash Bootstrap Components](https://dash-bootstrap-components.opensource.faculty.ai/) (Cyborg Theme)
- **Data Processing**: Pandas, NumPy, Scikit-learn
- **Visualization**: Plotly Graph Objects & Plotly Express

## 📂 Project Structure

- `app.py`: The main Dash application code.
- `generate_neural_data.py`: Script to generate synthetic neural datasets for demonstration.
- `data/`: Directory containing the generated CSV files.
    - `neuron_metadata.csv`: Spatial coordinates and cell types.
    - `neural_activity.csv`: Time-series activity data.

## 🏃 How to Run

1. **Install Dependencies**:
   ```bash
   pip install dash dash-bootstrap-components pandas numpy scikit-learn plotly
   ```

2. **Generate Data**:
   ```bash
   python generate_neural_data.py
   ```

3. **Start the App**:
   ```bash
   python app.py
   ```
   The app will be available at `http://localhost:8051`.

## 🧠 About the Data
The tool is designed to work with standard neural data formats. The synthetic data simulates a population of 100 neurons with clustered spatial distributions and correlated firing patterns, mimicking real-world neural recordings.
