import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

# Set page configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .feature-importance {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

class IrisClassifier:
    def __init__(self):
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.model = None
        self.model_name = ""
        
    def load_data(self):
        """Load and prepare Iris dataset"""
        iris = load_iris()
        self.data = pd.DataFrame(iris.data, columns=iris.feature_names)
        self.data['species'] = iris.target
        self.data['species_name'] = self.data['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        self.X = iris.data
        self.y = iris.target
        self.feature_names = iris.feature_names
        self.target_names = iris.target_names
        
        return self.data
    
    def preprocess_data(self, test_size=0.2, random_state=42):
        """Split and scale the data"""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def train_model(self, algorithm='random_forest', **kwargs):
        """Train the selected model with algorithm-specific parameters"""
        # Define algorithm-specific parameters
        if algorithm == 'random_forest':
            n_estimators = kwargs.get('n_estimators', 100)
            max_depth = kwargs.get('max_depth', None)
            self.model = RandomForestClassifier(
                n_estimators=n_estimators, 
                max_depth=max_depth, 
                random_state=42
            )
            
        elif algorithm == 'svm':
            kernel = kwargs.get('kernel', 'rbf')
            C = kwargs.get('C', 1.0)
            self.model = SVC(
                kernel=kernel, 
                C=C, 
                probability=True, 
                random_state=42
            )
            
        elif algorithm == 'logistic_regression':
            C = kwargs.get('C', 1.0)
            solver = kwargs.get('solver', 'liblinear')
            self.model = LogisticRegression(
                C=C, 
                solver=solver, 
                random_state=42
            )
            
        elif algorithm == 'knn':
            n_neighbors = kwargs.get('n_neighbors', 5)
            self.model = KNeighborsClassifier(n_neighbors=n_neighbors)
        
        else:
            # Default to Random Forest
            self.model = RandomForestClassifier(random_state=42)
        
        self.model_name = algorithm
        
        # Train the model
        self.model.fit(self.X_train_scaled, self.y_train)
        
        return self.model
    
    def evaluate_model(self):
        """Evaluate model performance"""
        y_pred = self.model.predict(self.X_test_scaled)
        
        # Handle models that don't have predict_proba
        try:
            y_pred_proba = self.model.predict_proba(self.X_test_scaled)
        except AttributeError:
            y_pred_proba = None
        
        accuracy = accuracy_score(self.y_test, y_pred)
        report = classification_report(self.y_test, y_pred, target_names=self.target_names, output_dict=True)
        cm = confusion_matrix(self.y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def predict_new(self, features):
        """Predict species for new input features"""
        features_scaled = self.scaler.transform([features])
        prediction = self.model.predict(features_scaled)[0]
        
        # Handle probability prediction
        try:
            probability = self.model.predict_proba(features_scaled)[0]
        except AttributeError:
            probability = None
        
        return {
            'species': self.target_names[prediction],
            'species_code': prediction,
            'probabilities': probability
        }
    
    def get_feature_importance(self):
        """Get feature importance if available"""
        if hasattr(self.model, 'feature_importances_'):
            return dict(zip(self.feature_names, self.model.feature_importances_))
        elif hasattr(self.model, 'coef_'):
            # For linear models, take mean absolute coefficient across classes
            if len(self.model.coef_.shape) > 1:
                importance = np.mean(np.abs(self.model.coef_), axis=0)
            else:
                importance = np.abs(self.model.coef_)
            return dict(zip(self.feature_names, importance))
        else:
            return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🌸 Iris Flower Classification System</h1>', unsafe_allow_html=True)
    
    # Initialize classifier
    if 'classifier' not in st.session_state:
        st.session_state.classifier = IrisClassifier()
        st.session_state.data_loaded = False
        st.session_state.model_trained = False
    
    classifier = st.session_state.classifier
    
    # Sidebar
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox("Choose Section", 
                                   ["Dataset Overview", "Model Training", "Live Prediction", "Model Analysis"])
    
    # Load data
    if not st.session_state.data_loaded:
        with st.spinner("Loading Iris dataset..."):
            data = classifier.load_data()
            classifier.preprocess_data()
            st.session_state.data_loaded = True
    
    if app_mode == "Dataset Overview":
        show_dataset_overview(classifier)
    elif app_mode == "Model Training":
        show_model_training(classifier)
    elif app_mode == "Live Prediction":
        show_live_prediction(classifier)
    elif app_mode == "Model Analysis":
        show_model_analysis(classifier)

def show_dataset_overview(classifier):
    st.header("📊 Dataset Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Information")
        st.write(f"**Number of samples:** {len(classifier.data)}")
        st.write(f"**Number of features:** {len(classifier.feature_names)}")
        st.write(f"**Number of classes:** {len(classifier.target_names)}")
        st.write(f"**Classes:** {', '.join(classifier.target_names)}")
        
        st.subheader("Features")
        for i, feature in enumerate(classifier.feature_names, 1):
            st.write(f"{i}. {feature}")
    
    with col2:
        st.subheader("First 10 Samples")
        st.dataframe(classifier.data.head(10), use_container_width=True)
    
    # Visualizations
    st.subheader("Data Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["Feature Distribution", "Feature Relationships", "Class Distribution"])
    
    with tab1:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.ravel()
        
        for i, feature in enumerate(classifier.feature_names):
            axes[i].hist(classifier.data[feature], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].set_title(f'Distribution of {feature}')
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel('Frequency')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with tab2:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create scatter plot with proper color mapping
        scatter = ax.scatter(
            classifier.data[classifier.feature_names[0]], 
            classifier.data[classifier.feature_names[1]], 
            c=classifier.data['species'], 
            cmap='viridis',
            s=60,
            alpha=0.7
        )
        
        ax.set_xlabel(classifier.feature_names[0])
        ax.set_ylabel(classifier.feature_names[1])
        ax.set_title(f'{classifier.feature_names[0]} vs {classifier.feature_names[1]}')
        
        # Create legend manually to avoid the array truth value error
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=plt.cm.viridis(0.), markersize=8, label='setosa'),
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=plt.cm.viridis(0.5), markersize=8, label='versicolor'),
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=plt.cm.viridis(1.), markersize=8, label='virginica')
        ]
        
        ax.legend(handles=legend_elements, title="Species")
        plt.colorbar(scatter, ax=ax, label='Species')
        st.pyplot(fig)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            species_counts = classifier.data['species_name'].value_counts()
            colors = ['#ff9999', '#66b3ff', '#99ff99']
            ax.pie(species_counts.values, labels=species_counts.index, autopct='%1.1f%%', 
                   colors=colors, startangle=90)
            ax.set_title('Class Distribution')
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 6))
            species_counts = classifier.data['species_name'].value_counts()
            colors = ['#ff9999', '#66b3ff', '#99ff99']
            bars = ax.bar(species_counts.index, species_counts.values, color=colors)
            ax.set_title('Class Distribution')
            ax.set_ylabel('Number of Samples')
            ax.set_xlabel('Species')
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                       f'{int(height)}', ha='center', va='bottom')
            
            st.pyplot(fig)

def show_model_training(classifier):
    st.header("🤖 Model Training")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Model Configuration")
        
        algorithm = st.selectbox(
            "Select Algorithm",
            ["random_forest", "svm", "logistic_regression", "knn"],
            format_func=lambda x: x.replace('_', ' ').title()
        )
        
        # Algorithm-specific parameters
        params = {}
        
        if algorithm == 'random_forest':
            st.subheader("Random Forest Parameters")
            n_estimators = st.slider("Number of Trees", 10, 200, 100, key="rf_trees")
            max_depth = st.slider("Max Depth", 2, 20, 10, key="rf_depth")
            params = {'n_estimators': n_estimators, 'max_depth': max_depth}
        
        elif algorithm == 'svm':
            st.subheader("SVM Parameters")
            kernel = st.selectbox("Kernel", ["linear", "rbf", "poly"], key="svm_kernel")
            C = st.slider("C (Regularization)", 0.1, 10.0, 1.0, key="svm_c")
            params = {'kernel': kernel, 'C': C}
        
        elif algorithm == 'logistic_regression':
            st.subheader("Logistic Regression Parameters")
            C = st.slider("C (Regularization)", 0.1, 10.0, 1.0, key="lr_c")
            solver = st.selectbox("Solver", ["liblinear", "lbfgs"], key="lr_solver")
            params = {'C': C, 'solver': solver}
        
        elif algorithm == 'knn':
            st.subheader("K-Nearest Neighbors Parameters")
            n_neighbors = st.slider("Number of Neighbors", 1, 15, 5, key="knn_neighbors")
            params = {'n_neighbors': n_neighbors}
        
        test_size = st.slider("Test Size Ratio", 0.1, 0.4, 0.2, key="test_size")
        
        if st.button("Train Model", type="primary", key="train_btn"):
            with st.spinner("Training model..."):
                try:
                    # Re-preprocess with selected test size
                    classifier.preprocess_data(test_size=test_size)
                    
                    # Train model
                    classifier.train_model(algorithm, **params)
                    
                    # Evaluate model
                    results = classifier.evaluate_model()
                    
                    st.session_state.model_trained = True
                    st.session_state.training_results = results
                    st.session_state.current_algorithm = algorithm
                    
                    st.success(f"Model trained successfully! Accuracy: {results['accuracy']:.4f}")
                    
                except Exception as e:
                    st.error(f"Error training model: {str(e)}")
    
    with col2:
        if st.session_state.model_trained:
            st.subheader("Training Results")
            results = st.session_state.training_results
            
            # Metrics
            col_metric1, col_metric2, col_metric3, col_metric4 = st.columns(4)
            
            with col_metric1:
                st.metric("Accuracy", f"{results['accuracy']:.4f}")
            
            with col_metric2:
                st.metric("Model", st.session_state.current_algorithm.replace('_', ' ').title())
            
            with col_metric3:
                st.metric("Test Samples", len(classifier.y_test))
                
            with col_metric4:
                st.metric("Training Samples", len(classifier.X_train))
            
            # Confusion Matrix
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                       xticklabels=classifier.target_names, yticklabels=classifier.target_names)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title('Confusion Matrix')
            st.pyplot(fig)
            
            # Classification Report
            st.subheader("Detailed Classification Report")
            report_df = pd.DataFrame(results['classification_report']).transpose()
            
            # Format only numeric columns
            numeric_columns = report_df.select_dtypes(include=[np.number]).columns
            formatted_df = report_df.copy()
            for col in numeric_columns:
                formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else x)
            
            st.dataframe(formatted_df, use_container_width=True)

def show_live_prediction(classifier):
    st.header("🔮 Live Prediction")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first in the 'Model Training' section.")
        return
    
    st.subheader("Enter Flower Measurements")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.5, 0.1)
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
    
    with col2:
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0, 0.1)
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3, 0.1)
    
    features = [sepal_length, sepal_width, petal_length, petal_width]
    
    # Display current feature values
    st.write("**Current Measurements:**")
    feature_df = pd.DataFrame({
        'Feature': classifier.feature_names,
        'Value': features
    })
    st.dataframe(feature_df, use_container_width=True)
    
    if st.button("Predict Species", type="primary"):
        try:
            prediction = classifier.predict_new(features)
            
            st.subheader("Prediction Result")
            
            # Display prediction with color coding
            species_colors = {
                'setosa': '#ff6b6b',
                'versicolor': '#4ecdc4', 
                'virginica': '#45b7d1'
            }
            
            color = species_colors.get(prediction['species'], '#666666')
            
            st.markdown(f"""
            <div style='background-color: {color}; padding: 2rem; border-radius: 10px; text-align: center; color: white;'>
                <h2 style='margin: 0; font-size: 2.5rem;'>Predicted Species: {prediction['species'].title()}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Display probabilities
            if prediction['probabilities'] is not None:
                st.subheader("Prediction Probabilities")
                
                prob_data = {
                    'Species': classifier.target_names,
                    'Probability': prediction['probabilities']
                }
                prob_df = pd.DataFrame(prob_data)
                
                # Create bar chart
                fig, ax = plt.subplots(figsize=(10, 4))
                colors = [species_colors.get(species, '#666666') for species in prob_df['Species']]
                bars = ax.bar(prob_df['Species'], prob_df['Probability'], color=colors)
                ax.set_ylabel('Probability')
                ax.set_ylim(0, 1)
                ax.set_title('Species Prediction Probabilities')
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom')
                
                st.pyplot(fig)
                
                # Display probabilities as table
                formatted_prob_df = prob_df.copy()
                formatted_prob_df['Probability'] = formatted_prob_df['Probability'].apply(lambda x: f"{x:.4f}")
                st.dataframe(formatted_prob_df, use_container_width=True)
            else:
                st.info("Probability scores not available for this model.")
                
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

def show_model_analysis(classifier):
    st.header("📈 Model Analysis")
    
    if not st.session_state.model_trained:
        st.warning("Please train a model first in the 'Model Training' section.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Feature Importance")
        feature_importance = classifier.get_feature_importance()
        
        if feature_importance:
            importance_df = pd.DataFrame({
                'Feature': list(feature_importance.keys()),
                'Importance': list(feature_importance.values())
            }).sort_values('Importance', ascending=True)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df)))
            ax.barh(importance_df['Feature'], importance_df['Importance'], color=colors)
            ax.set_xlabel('Importance Score')
            ax.set_title('Feature Importance')
            ax.grid(axis='x', alpha=0.3)
            st.pyplot(fig)
            
            # Display feature importance as table
            formatted_importance_df = importance_df.copy()
            formatted_importance_df['Importance'] = formatted_importance_df['Importance'].apply(lambda x: f"{x:.4f}")
            st.dataframe(formatted_importance_df.sort_values('Importance', ascending=False),
                        use_container_width=True)
        else:
            st.info("Feature importance not available for this model type.")
    
    with col2:
        st.subheader("Model Information")
        
        # Get model parameters
        model_params = classifier.model.get_params()
        important_params = {}
        
        # Filter important parameters based on model type
        if classifier.model_name == 'random_forest':
            important_params = {k: v for k, v in model_params.items() 
                              if k in ['n_estimators', 'max_depth', 'max_features', 'min_samples_split']}
        elif classifier.model_name == 'svm':
            important_params = {k: v for k, v in model_params.items() 
                              if k in ['C', 'kernel', 'gamma', 'degree']}
        elif classifier.model_name == 'logistic_regression':
            important_params = {k: v for k, v in model_params.items() 
                              if k in ['C', 'solver', 'max_iter', 'penalty']}
        elif classifier.model_name == 'knn':
            important_params = {k: v for k, v in model_params.items() 
                              if k in ['n_neighbors', 'weights', 'algorithm']}
        
        params_html = "".join([f"<li><strong>{k}:</strong> {v}</li>" for k, v in important_params.items()])
        
        st.markdown(f"""
        <div class="metric-card">
            <h4>Algorithm: {classifier.model_name.replace('_', ' ').title()}</h4>
            <p><strong>Training samples:</strong> {len(classifier.X_train)}</p>
            <p><strong>Test samples:</strong> {len(classifier.X_test)}</p>
            <p><strong>Number of features:</strong> {len(classifier.feature_names)}</p>
            <p><strong>Classes:</strong> {', '.join(classifier.target_names)}</p>
            <p><strong>Model Parameters:</strong></p>
            <ul>
                {params_html}
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Model comparison section
    st.subheader("Algorithm Comparison")
    
    if st.button("Compare All Algorithms"):
        with st.spinner("Training and comparing all algorithms..."):
            algorithms = ['random_forest', 'svm', 'logistic_regression', 'knn']
            comparison_results = []
            
            for algo in algorithms:
                try:
                    # Re-preprocess data
                    classifier.preprocess_data()
                    
                    # Train model with default parameters for comparison
                    if algo == 'random_forest':
                        classifier.train_model(algo, n_estimators=100, max_depth=None)
                    elif algo == 'svm':
                        classifier.train_model(algo, kernel='rbf', C=1.0)
                    elif algo == 'logistic_regression':
                        classifier.train_model(algo, C=1.0, solver='liblinear')
                    else:  # knn
                        classifier.train_model(algo, n_neighbors=5)
                    
                    # Evaluate
                    results = classifier.evaluate_model()
                    
                    comparison_results.append({
                        'Algorithm': algo.replace('_', ' ').title(),
                        'Accuracy': results['accuracy'],
                        'Precision': results['classification_report']['weighted avg']['precision'],
                        'Recall': results['classification_report']['weighted avg']['recall'],
                        'F1-Score': results['classification_report']['weighted avg']['f1-score']
                    })
                except Exception as e:
                    st.error(f"Error training {algo}: {str(e)}")
            
            if comparison_results:
                comparison_df = pd.DataFrame(comparison_results)
                
                # Display comparison table
                st.subheader("Algorithm Performance Comparison")
                
                # Format only numeric columns for display
                display_df = comparison_df.copy()
                numeric_columns = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
                for col in numeric_columns:
                    display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")
                
                # Create styled dataframe without using .style.format() to avoid the error
                st.dataframe(display_df, use_container_width=True)
                
                # Comparison chart
                fig, ax = plt.subplots(figsize=(12, 6))
                x = np.arange(len(comparison_df))
                width = 0.2
                
                metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
                colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
                
                for i, metric in enumerate(metrics):
                    ax.bar(x + i*width, comparison_df[metric], width, label=metric, 
                          color=colors[i], alpha=0.8)
                
                ax.set_xlabel('Algorithms')
                ax.set_ylabel('Scores')
                ax.set_title('Algorithm Performance Comparison')
                ax.set_xticks(x + 1.5*width)
                ax.set_xticklabels(comparison_df['Algorithm'], rotation=45)
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_ylim(0, 1)
                
                plt.tight_layout()
                st.pyplot(fig)

if __name__ == "__main__":
    main()