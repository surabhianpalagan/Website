import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import (
    norm, gamma, weibull_min, expon, lognorm, beta, uniform,
    chi2, pareto, cauchy, t, f, logistic, rayleigh, maxwell
)
import io

# Page configuration
st.set_page_config(
    page_title="Distribution Fitting Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📊 Distribution Fitting Tool</h1>', unsafe_allow_html=True)

# Available distributions with their names and scipy.stats objects
DISTRIBUTIONS = {
    'Normal': norm,
    'Gamma': gamma,
    'Weibull': weibull_min,
    'Exponential': expon,
    'Log-Normal': lognorm,
    'Beta': beta,
    'Uniform': uniform,
    'Chi-Squared': chi2,
    'Pareto': pareto,
    'Cauchy': cauchy,
    'Student t': t,
    'F-Distribution': f,
    'Logistic': logistic,
    'Rayleigh': rayleigh,
    'Maxwell': maxwell
}

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'selected_distribution' not in st.session_state:
    st.session_state.selected_distribution = 'Normal'
if 'fit_params' not in st.session_state:
    st.session_state.fit_params = None
if 'manual_mode' not in st.session_state:
    st.session_state.manual_mode = False

def parse_data_input(text_input):
    """Parse data from text input"""
    try:
        # Try comma-separated values
        data = [float(x.strip()) for x in text_input.replace('\n', ',').split(',') if x.strip()]
        return np.array(data)
    except:
        return None

def calculate_fit_quality(data, dist, params, bins=50):
    """Calculate quality metrics for the fit"""
    try:
        # Create histogram
        hist, bin_edges = np.histogram(data, bins=bins, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        # Calculate PDF values at bin centers
        pdf_values = dist.pdf(bin_centers)
        
        # Calculate errors
        errors = np.abs(hist - pdf_values)
        avg_error = np.mean(errors)
        max_error = np.max(errors)
        rmse = np.sqrt(np.mean((hist - pdf_values)**2))
        
        # Calculate R-squared
        ss_res = np.sum((hist - pdf_values)**2)
        ss_tot = np.sum((hist - np.mean(hist))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'average_error': avg_error,
            'max_error': max_error,
            'rmse': rmse,
            'r_squared': r_squared,
            'hist': hist,
            'bin_centers': bin_centers,
            'pdf_values': pdf_values
        }
    except Exception as e:
        st.error(f"Error calculating fit quality: {e}")
        return None

def get_distribution_param_names(dist_name):
    """Get parameter names for each distribution"""
    param_names = {
        'Normal': ['Mean (μ)', 'Std Dev (σ)'],
        'Gamma': ['Shape (a)', 'Scale', 'Location'],
        'Weibull': ['Shape (c)', 'Scale', 'Location'],
        'Exponential': ['Scale', 'Location'],
        'Log-Normal': ['Shape (s)', 'Scale', 'Location'],
        'Beta': ['Shape a', 'Shape b', 'Location', 'Scale'],
        'Uniform': ['Location', 'Scale'],
        'Chi-Squared': ['Degrees of Freedom', 'Location', 'Scale'],
        'Pareto': ['Shape (b)', 'Location', 'Scale'],
        'Cauchy': ['Location', 'Scale'],
        'Student t': ['Degrees of Freedom', 'Location', 'Scale'],
        'F-Distribution': ['df1', 'df2', 'Location', 'Scale'],
        'Logistic': ['Location', 'Scale'],
        'Rayleigh': ['Scale', 'Location'],
        'Maxwell': ['Location', 'Scale']
    }
    return param_names.get(dist_name, [])

def get_default_param_ranges(dist_name, data):
    """Get default parameter ranges for sliders based on data"""
    if data is None or len(data) == 0:
        return {}
    
    data_min, data_max = np.min(data), np.max(data)
    data_mean, data_std = np.mean(data), np.std(data)
    data_range = data_max - data_min
    
    ranges = {
        'Normal': {
            'Mean (μ)': (data_min, data_max, data_mean),
            'Std Dev (σ)': (0.1, data_range, data_std)
        },
        'Gamma': {
            'Shape (a)': (0.1, 20.0, 2.0),
            'Scale': (0.1, data_range, data_std),
            'Location': (data_min - data_range, data_max, data_min)
        },
        'Weibull': {
            'Shape (c)': (0.1, 10.0, 2.0),
            'Scale': (0.1, data_range, data_mean),
            'Location': (data_min - data_range, data_max, data_min)
        },
        'Exponential': {
            'Scale': (0.1, data_range, data_mean),
            'Location': (data_min - data_range, data_max, data_min)
        },
        'Log-Normal': {
            'Shape (s)': (0.1, 5.0, 1.0),
            'Scale': (0.1, data_range, np.exp(data_mean)),
            'Location': (data_min - data_range, data_max, data_min)
        },
        'Beta': {
            'Shape a': (0.1, 20.0, 2.0),
            'Shape b': (0.1, 20.0, 2.0),
            'Location': (data_min, data_max, data_min),
            'Scale': (0.1, data_range, data_range)
        },
        'Uniform': {
            'Location': (data_min - data_range, data_max, data_min),
            'Scale': (0.1, data_range, data_range)
        },
        'Chi-Squared': {
            'Degrees of Freedom': (1, 50, 5),
            'Location': (data_min - data_range, data_max, data_min),
            'Scale': (0.1, data_range, 1.0)
        },
        'Pareto': {
            'Shape (b)': (0.1, 10.0, 2.0),
            'Location': (0.1, data_max, data_min),
            'Scale': (0.1, data_range, 1.0)
        },
        'Cauchy': {
            'Location': (data_min, data_max, data_mean),
            'Scale': (0.1, data_range, data_std)
        },
        'Student t': {
            'Degrees of Freedom': (1, 50, 5),
            'Location': (data_min, data_max, data_mean),
            'Scale': (0.1, data_range, data_std)
        },
        'F-Distribution': {
            'df1': (1, 50, 5),
            'df2': (1, 50, 5),
            'Location': (data_min - data_range, data_max, data_min),
            'Scale': (0.1, data_range, 1.0)
        },
        'Logistic': {
            'Location': (data_min, data_max, data_mean),
            'Scale': (0.1, data_range, data_std)
        },
        'Rayleigh': {
            'Scale': (0.1, data_range, data_std),
            'Location': (data_min - data_range, data_max, data_min)
        },
        'Maxwell': {
            'Location': (data_min - data_range, data_max, data_min),
            'Scale': (0.1, data_range, data_std)
        }
    }
    return ranges.get(dist_name, {})

# Sidebar for data input
with st.sidebar:
    st.header("📥 Data Input")
    
    input_method = st.radio(
        "Choose input method:",
        ["Manual Entry", "CSV Upload"],
        key="input_method"
    )
    
    if input_method == "Manual Entry":
        st.subheader("Enter Data")
        data_text = st.text_area(
            "Enter data (comma or newline separated):",
            height=200,
            help="Enter numbers separated by commas or newlines"
        )
        
        if st.button("Load Data", type="primary"):
            parsed_data = parse_data_input(data_text)
            if parsed_data is not None and len(parsed_data) > 0:
                st.session_state.data = parsed_data
                st.success(f"✅ Loaded {len(parsed_data)} data points")
            else:
                st.error("❌ Invalid data format. Please enter numeric values.")
    
    else:  # CSV Upload
        st.subheader("Upload CSV File")
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="Upload a CSV file with your data"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write("Preview:")
                st.dataframe(df.head(), use_container_width=True)
                
                column_selector = st.selectbox(
                    "Select column to use:",
                    df.columns.tolist()
                )
                
                if st.button("Load Data", type="primary"):
                    data = df[column_selector].dropna().values
                    if len(data) > 0:
                        st.session_state.data = data.astype(float)
                        st.success(f"✅ Loaded {len(st.session_state.data)} data points")
                    else:
                        st.error("❌ Selected column contains no valid data.")
            except Exception as e:
                st.error(f"❌ Error reading CSV: {e}")
    
    # Display data summary
    if st.session_state.data is not None:
        st.divider()
        st.subheader("📊 Data Summary")
        data = st.session_state.data
        st.metric("Count", len(data))
        st.metric("Mean", f"{np.mean(data):.4f}")
        st.metric("Std Dev", f"{np.std(data):.4f}")
        st.metric("Min", f"{np.min(data):.4f}")
        st.metric("Max", f"{np.max(data):.4f}")

# Main content area
if st.session_state.data is None:
    st.info("👈 Please enter or upload data using the sidebar to get started.")
else:
    data = st.session_state.data
    
    # Create tabs for different sections
    tab1, tab2, tab3 = st.tabs(["🎯 Automatic Fitting", "🎚️ Manual Fitting", "📈 Data Visualization"])
    
    with tab1:
        st.header("Automatic Distribution Fitting")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Select Distribution")
            selected_dist = st.selectbox(
                "Choose a distribution:",
                options=list(DISTRIBUTIONS.keys()),
                key="dist_selector"
            )
            
            st.session_state.selected_distribution = selected_dist
            
            if st.button("Fit Distribution", type="primary", use_container_width=True):
                try:
                    dist_obj = DISTRIBUTIONS[selected_dist]
                    params = dist_obj.fit(data)
                    st.session_state.fit_params = params
                    st.session_state.manual_mode = False
                    st.success("✅ Distribution fitted successfully!")
                except Exception as e:
                    st.error(f"❌ Error fitting distribution: {e}")
                    st.session_state.fit_params = None
        
        with col2:
            if st.session_state.fit_params is not None and not st.session_state.manual_mode:
                st.subheader("Fitting Results")
                
                # Display parameters
                param_names = get_distribution_param_names(selected_dist)
                params = st.session_state.fit_params
                
                st.write("**Fitted Parameters:**")
                param_cols = st.columns(len(param_names))
                for i, (name, value) in enumerate(zip(param_names, params)):
                    with param_cols[i]:
                        st.metric(name, f"{value:.4f}")
                
                # Calculate and display quality metrics
                dist_obj = DISTRIBUTIONS[selected_dist]
                fitted_dist = dist_obj(*params)
                quality = calculate_fit_quality(data, fitted_dist, params)
                
                if quality:
                    st.divider()
                    st.write("**Fit Quality Metrics:**")
                    quality_cols = st.columns(4)
                    with quality_cols[0]:
                        st.metric("Avg Error", f"{quality['average_error']:.4f}")
                    with quality_cols[1]:
                        st.metric("Max Error", f"{quality['max_error']:.4f}")
                    with quality_cols[2]:
                        st.metric("RMSE", f"{quality['rmse']:.4f}")
                    with quality_cols[3]:
                        st.metric("R²", f"{quality['r_squared']:.4f}")
            else:
                st.info("👆 Select a distribution and click 'Fit Distribution' to see results.")
    
    with tab2:
        st.header("Manual Parameter Adjustment")
        
        if st.session_state.data is None:
            st.warning("Please load data first.")
        else:
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.subheader("Distribution & Parameters")
                manual_dist = st.selectbox(
                    "Choose a distribution:",
                    options=list(DISTRIBUTIONS.keys()),
                    key="manual_dist_selector"
                )
                
                # Get parameter ranges
                param_ranges = get_default_param_ranges(manual_dist, data)
                param_names = get_distribution_param_names(manual_dist)
                
                manual_params = []
                st.write("**Adjust Parameters:**")
                
                for name in param_names:
                    if name in param_ranges:
                        min_val, max_val, default_val = param_ranges[name]
                        value = st.slider(
                            name,
                            min_value=float(min_val),
                            max_value=float(max_val),
                            value=float(default_val),
                            step=0.01 if abs(max_val - min_val) < 10 else 0.1,
                            key=f"manual_{name}"
                        )
                        manual_params.append(value)
                    else:
                        # Default range if not specified
                        value = st.slider(
                            name,
                            min_value=-10.0,
                            max_value=10.0,
                            value=0.0,
                            step=0.01,
                            key=f"manual_{name}"
                        )
                        manual_params.append(value)
                
                if st.button("Apply Manual Fit", type="primary", use_container_width=True):
                    st.session_state.fit_params = tuple(manual_params)
                    st.session_state.selected_distribution = manual_dist
                    st.session_state.manual_mode = True
                    st.success("✅ Manual parameters applied!")
            
            with col2:
                if st.session_state.fit_params is not None and st.session_state.manual_mode:
                    st.subheader("Manual Fit Results")
                    
                    # Display parameters
                    st.write("**Current Parameters:**")
                    param_cols = st.columns(len(param_names))
                    for i, (name, value) in enumerate(zip(param_names, manual_params)):
                        with param_cols[i]:
                            st.metric(name, f"{value:.4f}")
                    
                    # Calculate quality metrics
                    dist_obj = DISTRIBUTIONS[manual_dist]
                    fitted_dist = dist_obj(*manual_params)
                    quality = calculate_fit_quality(data, fitted_dist, manual_params)
                    
                    if quality:
                        st.divider()
                        st.write("**Fit Quality Metrics:**")
                        quality_cols = st.columns(4)
                        with quality_cols[0]:
                            st.metric("Avg Error", f"{quality['average_error']:.4f}")
                        with quality_cols[1]:
                            st.metric("Max Error", f"{quality['max_error']:.4f}")
                        with quality_cols[2]:
                            st.metric("RMSE", f"{quality['rmse']:.4f}")
                        with quality_cols[3]:
                            st.metric("R²", f"{quality['r_squared']:.4f}")
                else:
                    st.info("👆 Adjust parameters and click 'Apply Manual Fit' to see results.")
    
    with tab3:
        st.header("Data Visualization")
        
        if st.session_state.fit_params is not None:
            dist_name = st.session_state.selected_distribution
            dist_obj = DISTRIBUTIONS[dist_name]
            params = st.session_state.fit_params
            fitted_dist = dist_obj(*params)
            
            # Visualization options
            col1, col2 = st.columns([3, 1])
            
            with col2:
                num_bins = st.slider("Number of Bins", 10, 100, 50, key="num_bins")
                show_hist = st.checkbox("Show Histogram", True, key="show_hist")
                show_pdf = st.checkbox("Show PDF Curve", True, key="show_pdf")
                show_data_points = st.checkbox("Show Data Points", False, key="show_points")
            
            with col1:
                # Create the plot
                fig, ax = plt.subplots(figsize=(10, 6))
                
                # Plot histogram
                if show_hist:
                    n, bins, patches = ax.hist(
                        data,
                        bins=num_bins,
                        density=True,
                        alpha=0.7,
                        color='steelblue',
                        edgecolor='black',
                        label='Data Histogram'
                    )
                
                # Plot PDF curve
                if show_pdf:
                    x_min, x_max = np.min(data), np.max(data)
                    x_range = x_max - x_min
                    x = np.linspace(x_min - 0.1*x_range, x_max + 0.1*x_range, 1000)
                    try:
                        pdf = fitted_dist.pdf(x)
                        ax.plot(x, pdf, 'r-', linewidth=2, label=f'{dist_name} PDF')
                    except:
                        st.warning("Could not plot PDF for this parameter combination.")
                
                # Plot data points (optional)
                if show_data_points:
                    y_points = np.random.uniform(0, 0.1 * np.max(data), len(data))
                    ax.plot(data, y_points, 'k.', alpha=0.3, markersize=2, label='Data Points')
                
                ax.set_xlabel('Value', fontsize=12)
                ax.set_ylabel('Density', fontsize=12)
                ax.set_title(f'{dist_name} Distribution Fit', fontsize=14, fontweight='bold')
                ax.legend(loc='best')
                ax.grid(True, alpha=0.3)
                
                st.pyplot(fig)
                plt.close(fig)
            
            # Additional statistics
            with st.expander("📊 Detailed Statistics", expanded=False):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.write("**Data Statistics:**")
                    st.write(f"Count: {len(data)}")
                    st.write(f"Mean: {np.mean(data):.4f}")
                    st.write(f"Median: {np.median(data):.4f}")
                    st.write(f"Std Dev: {np.std(data):.4f}")
                    st.write(f"Min: {np.min(data):.4f}")
                    st.write(f"Max: {np.max(data):.4f}")
                
                with col2:
                    st.write("**Distribution Parameters:**")
                    param_names = get_distribution_param_names(dist_name)
                    for name, value in zip(param_names, params):
                        st.write(f"{name}: {value:.4f}")
                
                with col3:
                    quality = calculate_fit_quality(data, fitted_dist, params, bins=num_bins)
                    if quality:
                        st.write("**Fit Quality:**")
                        st.write(f"Average Error: {quality['average_error']:.4f}")
                        st.write(f"Max Error: {quality['max_error']:.4f}")
                        st.write(f"RMSE: {quality['rmse']:.4f}")
                        st.write(f"R²: {quality['r_squared']:.4f}")
        else:
            st.info("👆 Please fit a distribution first to see the visualization.")

# Footer
st.divider()
st.markdown(
    "<div style='text-align: center; color: #666; padding: 1rem;'>"
    "Distribution Fitting Tool | Built with Streamlit & SciPy"
    "</div>",
    unsafe_allow_html=True
)

