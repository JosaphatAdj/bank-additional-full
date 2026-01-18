import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuration
DATA_PATH = r'd:\PROGRAMME PYTHON\ML LEARNING\TEST1\bank-additional-full.csv'
OUTPUT_DIR = 'output'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

class DataLoader:
    def __init__(self, filepath):
        self.filepath = filepath
    
    def load(self):
        """Loads data from CSV file."""
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")
        
        # Detected separator is ';' based on view_file output
        df = pd.read_csv(self.filepath, sep=';')
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df

class ExploratoryAnalysis:
    def __init__(self, df):
        self.df = df
    
    def basic_info(self):
        """Prints basic information about the dataframe."""
        print("\n--- Basic Information ---")
        print(self.df.info())
        print("\n--- Missing Values ---")
        print(self.df.isnull().sum())
        print("\n--- Duplicates ---")
        print(f"Number of duplicate rows: {self.df.duplicated().sum()}")
    
    def target_distribution(self, target_col='y'):
        """Analyzes and plots the target variable distribution."""
        if target_col not in self.df.columns:
            print(f"Target column '{target_col}' not found.")
            return

        print(f"\n--- Target Distribution ({target_col}) ---")
        print(self.df[target_col].value_counts(normalize=True))
        
        plt.figure(figsize=(6, 4))
        sns.countplot(x=target_col, data=self.df)
        plt.title(f'Distribution of Target Variable ({target_col})')
        plt.savefig(os.path.join(OUTPUT_DIR, 'target_distribution.png'))
        print(f"Plot saved to {os.path.join(OUTPUT_DIR, 'target_distribution.png')}")
        plt.close()

    def feature_summary(self):
        """Summarizes numerical and categorical features."""
        print("\n--- Numerical Statistics ---")
        print(self.df.describe())
        print("\n--- Categorical Statistics ---")
        print(self.df.describe(include=['object']))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

class Preprocessor:
    def __init__(self, df):
        self.df = df
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
    
    def clean_data(self):
        """Performs initial data cleaning."""
        # Drop duplicates
        initial_rows = self.df.shape[0]
        self.df.drop_duplicates(inplace=True)
        print(f"Dropped {initial_rows - self.df.shape[0]} duplicate rows.")
        
        # Drop 'duration' to prevent data leakage (if relevant for the goal)
        # Note: 'duration' is not known before a call is performed.
        if 'duration' in self.df.columns:
            self.df.drop(columns=['duration'], inplace=True)
            print("Dropped 'duration' column to prevent data leakage.")
            
    def split_data(self, target='y', test_size=0.2, random_state=42):
        """Splits data into train and test sets."""
        X = self.df.drop(columns=[target])
        y = self.df[target]
        
        # Label Encode Target
        le = LabelEncoder()
        y = le.fit_transform(y)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        print(f"Data split. Train shape: {self.X_train.shape}, Test shape: {self.X_test.shape}")
        
    def build_pipeline(self):
        """Builds and fits the preprocessing pipeline."""
        # Identify columns
        numeric_features = self.X_train.select_dtypes(include=['int64', 'float64']).columns
        categorical_features = self.X_train.select_dtypes(include=['object']).columns
        
        print(f"Numeric features: {list(numeric_features)}")
        print(f"Categorical features: {list(categorical_features)}")
        
        # Numeric Transformer
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical Transformer
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        # Preprocessor
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )
        
        return preprocessor

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, RocCurveDisplay

class ModelTrainer:
    def __init__(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.models = {}
        self.results = {}
        
    def train_models(self):
        """Trains baseline and advanced models."""
        print("\n--- Training Models ---")
        
        # 1. Logistic Regression (Baseline)
        # Using class_weight='balanced' because of the imbalance
        lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
        lr.fit(self.X_train, self.y_train)
        self.models['Logistic Regression'] = lr
        print("Logistic Regression trained.")
        
        # 2. Random Forest
        rf = RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = rf
        print("Random Forest trained.")
        
        # 3. HistGradientBoosting (Pro/Advanced - similar to LightGBM)
        # It handles large datasets well and is generally better than standard GradientBoosting
        # Note: 'class_weight' parameter is not available in older versions, checking fit
        # We will use sample_weight if needed, but for now let's try default or manually weight
        # Actually HistGradientBoostingClassifier added class_weight in 1.2. 
        # If it fails, I'll fallback or catch error.
        try:
            hgb = HistGradientBoostingClassifier(class_weight='balanced', random_state=42)
            hgb.fit(self.X_train, self.y_train)
            self.models['HistGradientBoosting'] = hgb
            print("HistGradientBoosting trained.")
        except TypeError:
            print("HistGradientBoosting 'class_weight' not supported in this sklearn version. Training without explicit balance.")
            hgb = HistGradientBoostingClassifier(random_state=42)
            hgb.fit(self.X_train, self.y_train)
            self.models['HistGradientBoosting'] = hgb
            
    def evaluate_models(self):
        """Evaluates models on the test set."""
        print("\n--- Evaluation Results ---")
        
        for name, model in self.models.items():
            print(f"\nModel: {name}")
            y_pred = model.predict(self.X_test)
            y_proba = model.predict_proba(self.X_test)[:, 1]
            
            print(classification_report(self.y_test, y_pred))
            roc = roc_auc_score(self.y_test, y_proba)
            print(f"ROC AUC Score: {roc:.4f}")
            
            # Confusion Matrix
            cm = confusion_matrix(self.y_test, y_pred)
            print(f"Confusion Matrix:\n{cm}")
            
            # Save ROC Plot (optional for first pass)
            # RocCurveDisplay.from_estimator(model, self.X_test, self.y_test)
            # plt.title(f'ROC Curve - {name}')
            # plt.savefig(os.path.join(OUTPUT_DIR, f'roc_{name.replace(" ", "_").lower()}.png'))
            # plt.close()

if __name__ == "__main__":
    try:
        # Load
        loader = DataLoader(DATA_PATH)
        df = loader.load()
        
        # Preprocessing
        processor = Preprocessor(df)
        processor.clean_data()
        processor.split_data()
        
        pipeline = processor.build_pipeline()
        
        # Fit and Transform
        print("Preprocessing data...")
        X_train_processed = pipeline.fit_transform(processor.X_train)
        X_test_processed = pipeline.transform(processor.X_test)
        
        # Training
        trainer = ModelTrainer(X_train_processed, processor.y_train, X_test_processed, processor.y_test)
        trainer.train_models()
        trainer.evaluate_models()
        
        print("\nPipeline execution completed.")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"An error occurred: {e}")
