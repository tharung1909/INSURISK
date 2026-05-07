# ML Model for Risk Prediction
# This trains machine learning models to predict insurance risk

import pandas as pd
import numpy as np
import sqlite3
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
import pickle

def load_data_from_database():
    """Load all data from the database"""
    
    print("Loading data from database...")
    conn = sqlite3.connect('insurance_data.db')
    
    # SQL query to join all tables
    query = """
    SELECT 
        a.ROWID as id, a.name, a.age, a.gender, a.occupation, a.income, a.location, a.city_tier,
        h.bmi, h.smoker, h.diseases, h.hospital_visits, h.checkups,
        d.license_years, d.accidents, d.violations, d.dui, d.car_type
    FROM applicants a
    JOIN health_info h ON a.ROWID = h.applicant_id
    JOIN driving_info d ON a.ROWID = d.applicant_id
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    print(f"Loaded {len(df)} records")
    return df

def calculate_risk_score(df):
    """Calculate risk score based on different factors"""
    
    print("Calculating risk scores...")
    
    # Health risk - higher BMI, smoking, diseases increase risk
    health_risk = (
        (df['bmi'] - 25).clip(0) * 0.5 +  # BMI over 25
        (df['smoker'] == 'Yes') * 3 +      # Smoking adds 3 points
        df['diseases'] * 2 +                # Each disease adds 2 points
        df['hospital_visits'] * 1.5         # Each visit adds 1.5 points
    )
    
    # Driving risk - accidents and violations increase risk
    driving_risk = (
        df['accidents'] * 3 +               # Each accident adds 3 points
        df['violations'] * 2 +              # Each violation adds 2 points
        (df['dui'] == 'Yes') * 5           # DUI adds 5 points
    )
    
    # Age risk - younger and older are riskier
    age_risk = np.where(df['age'] < 25, 2, 
               np.where(df['age'] > 60, 2, 1))
    
    # Total risk score
    total_risk = health_risk + driving_risk + age_risk
    
    # Categorize into Low, Medium, High
    risk_category = pd.cut(total_risk, 
                          bins=[-1, 5, 10, 100],
                          labels=['Low', 'Medium', 'High'])
    
    return total_risk, risk_category

def prepare_data_for_ml(df):
    """Prepare data for machine learning"""
    
    print("Preparing data for ML...")
    
    # Convert text columns to numbers
    label_encoders = {}
    text_columns = ['gender', 'occupation', 'location', 'smoker', 'checkups', 'dui', 'car_type']
    
    df_encoded = df.copy()
    for col in text_columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    
    # Select features for ML
    feature_columns = ['age', 'income', 'city_tier', 'bmi', 'diseases', 
                      'hospital_visits', 'license_years', 'accidents', 'violations',
                      'gender', 'occupation', 'location', 'smoker', 'checkups', 'dui', 'car_type']
    
    X = df_encoded[feature_columns]
    
    return X, label_encoders

def train_models(df):
    """Train the machine learning models"""
    
    # Calculate risk scores
    risk_score, risk_category = calculate_risk_score(df)
    df['risk_score'] = risk_score
    df['risk_category'] = risk_category
    
    # Calculate premium based on risk
    base_premium = 10000  # Base premium in rupees (₹10,000)
    df['premium'] = base_premium + (risk_score * 1000)  # Add ₹1,000 per risk point
    
    # Prepare features
    X, label_encoders = prepare_data_for_ml(df)
    
    # Train risk classification model
    print("\nTraining risk classification model...")
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, risk_category, test_size=0.2, random_state=42
    )
    
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    print(f"Model accuracy: {accuracy*100:.1f}%")
    
    # Train clustering model for customer segmentation
    print("Training customer segmentation model...")
    cluster_model = KMeans(n_clusters=4, random_state=42)
    df['cluster'] = cluster_model.fit_predict(X)
    
    # Save models
    models = {
        'classifier': model,
        'clustering': cluster_model,
        'label_encoders': label_encoders,
        'feature_columns': X.columns.tolist()
    }
    
    with open('risk_model.pkl', 'wb') as f:
        pickle.dump(models, f)
    
    print("Models saved!")
    
    # Save predictions back to database
    save_predictions(df)
    
    return df

def save_predictions(df):
    """Save risk predictions to database"""
    
    print("Saving predictions to database...")
    conn = sqlite3.connect('insurance_data.db')
    
    # Create predictions table
    conn.execute('DROP TABLE IF EXISTS predictions')
    
    predictions = df[['id', 'risk_score', 'risk_category', 'premium', 'cluster']].copy()
    predictions.columns = ['applicant_id', 'risk_score', 'risk_category', 'premium', 'cluster']
    
    predictions.to_sql('predictions', conn, if_exists='replace', index=False)
    
    conn.close()
    print("Predictions saved!")

# Main execution
if __name__ == "__main__":
    print("=" * 50)
    print("Insurance Risk ML Model Training")
    print("=" * 50)
    
    # Load data
    data = load_data_from_database()
    
    # Train models
    data = train_models(data)
    
    # Show sample results
    print("\n" + "=" * 50)
    print("Sample Predictions:")
    print("=" * 50)
    print(data[['name', 'age', 'risk_score', 'risk_category', 'premium']].head(10))
    
    print("\n" + "=" * 50)
    print("Risk Distribution:")
    print(data['risk_category'].value_counts())
    print("=" * 50)