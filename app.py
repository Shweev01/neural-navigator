import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Load data
try:
    df_metadata = pd.read_csv('data/neuron_metadata.csv')
    df_activity = pd.read_csv('data/neural_activity.csv', index_col=0)
except FileNotFoundError:
    print("Data files not found. Please run generate_neural_data.py first.")
    exit()

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG])
app.title = "The Neural Navigator"

# Layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H1("The Neural Navigator", className="text-center text-primary mt-4 mb-4"), width=12)
    ]),
    
    dbc.Row([
        # Sidebar / Controls
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Controls"),
                dbc.CardBody([
                    html.Label("Select Cell Type:"),
                    dcc.Dropdown(
                        id='cell-type-filter',
                        options=[{'label': i, 'value': i} for i in df_metadata['cell_type'].unique()] + [{'label': 'All', 'value': 'All'}],
                        value='All',
                        clearable=False,
                        className="mb-3"
                    ),
                    html.Label("Dimensionality Reduction:"),
                    dcc.RadioItems(
                        id='dim-red-type',
                        options=[
                            {'label': ' PCA (3D)', 'value': 'PCA'},
                            {'label': ' t-SNE (2D)', 'value': 'TSNE'}
                        ],
                        value='PCA',
                        labelStyle={'display': 'block'},
                        className="mb-3"
                    ),
                    html.Hr(),
                    html.Div(id='neuron-info', children="Click a neuron in the 3D map to see details.")
                ])
            ], color="dark", outline=True)
        ], width=3),
        
        # Main Content
        dbc.Col([
            dbc.Tabs([
                dbc.Tab(label="3D Neural Map", children=[
                    dcc.Graph(id='3d-map', style={'height': '70vh'})
                ]),
                dbc.Tab(label="Population Activity", children=[
                    dcc.Graph(id='activity-heatmap', style={'height': '70vh'})
                ]),
                dbc.Tab(label="Latent Space", children=[
                    dcc.Graph(id='latent-plot', style={'height': '70vh'})
                ])
            ])
        ], width=9)
    ]),
    
    dbc.Row([
        dbc.Col([
            html.Hr(),
            html.H4("Single Neuron Activity Trace", className="text-secondary"),
            dcc.Graph(id='neuron-trace', style={'height': '30vh'})
        ], width=12)
    ])
], fluid=True)

# Callbacks
@app.callback(
    Output('3d-map', 'figure'),
    [Input('cell-type-filter', 'value')]
)
def update_3d_map(cell_type):
    filtered_df = df_metadata if cell_type == 'All' else df_metadata[df_metadata['cell_type'] == cell_type]
    
    fig = px.scatter_3d(
        filtered_df, x='x', y='y', z='z',
        color='cell_type',
        hover_name='neuron_id',
        title="3D Spatial Distribution of Neurons",
        template="plotly_dark"
    )
    fig.update_traces(marker=dict(size=5, opacity=0.8))
    return fig

@app.callback(
    Output('activity-heatmap', 'figure'),
    [Input('cell-type-filter', 'value')]
)
def update_heatmap(cell_type):
    if cell_type == 'All':
        data = df_activity.values
        ids = df_activity.index
    else:
        filtered_ids = df_metadata[df_metadata['cell_type'] == cell_type]['neuron_id']
        data = df_activity.loc[filtered_ids].values
        ids = filtered_ids
        
    fig = go.Figure(data=go.Heatmap(
        z=data,
        x=[f"T{i}" for i in range(data.shape[1])],
        y=ids,
        colorscale='Viridis'
    ))
    fig.update_layout(
        title="Population Firing Patterns",
        xaxis_title="Timepoints",
        yaxis_title="Neuron ID",
        template="plotly_dark"
    )
    return fig

@app.callback(
    Output('latent-plot', 'figure'),
    [Input('dim-red-type', 'value'),
     Input('cell-type-filter', 'value')]
)
def update_latent_plot(dim_type, cell_type):
    try:
        filtered_df = df_metadata if cell_type == 'All' else df_metadata[df_metadata['cell_type'] == cell_type]
        
        if dim_type == 'PCA':
            fig = px.scatter_3d(
                filtered_df, x='pca_1', y='pca_2', z='pca_3',
                color='cell_type', hover_name='neuron_id',
                title="PCA Latent Space (3D)",
                template="plotly_dark"
            )
        else:
            fig = px.scatter(
                filtered_df, x='tsne_1', y='tsne_2',
                color='cell_type', hover_name='neuron_id',
                title="t-SNE Latent Space (2D)",
                template="plotly_dark"
            )
        return fig
    except Exception as e:
        print(f"Error in update_latent_plot: {e}")
        return go.Figure().update_layout(title=f"Error: {e}", template="plotly_dark")

@app.callback(
    [Output('neuron-trace', 'figure'),
     Output('neuron-info', 'children')],
    [Input('3d-map', 'clickData')]
)
def update_trace(clickData):
    if clickData is None:
        # Default to first neuron
        neuron_id = df_metadata['neuron_id'].iloc[0]
    else:
        neuron_id = clickData['points'][0]['hovertext']
    
    trace = df_activity.loc[neuron_id]
    metadata = df_metadata[df_metadata['neuron_id'] == neuron_id].iloc[0]
    
    fig = px.line(
        x=np.arange(len(trace)), y=trace,
        title=f"Activity Trace for {neuron_id}",
        template="plotly_dark"
    )
    fig.update_layout(xaxis_title="Time", yaxis_title="Normalized Activity")
    
    info = html.Div([
        html.P(f"ID: {neuron_id}"),
        html.P(f"Type: {metadata['cell_type']}"),
        html.P(f"Coords: ({metadata['x']:.1f}, {metadata['y']:.1f}, {metadata['z']:.1f})")
    ])
    
    return fig, info

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8051)
