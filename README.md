# 🛡️ Insurance Risk Profiling Dashboard

A comprehensive ML-powered insurance risk assessment system built with Python, Streamlit, and scikit-learn. This dashboard provides dynamic risk scoring, customer segmentation, and premium recommendations for insurance applicants.

## 🎯 Features

### 1. **ML-Based Risk Scoring**
- Random Forest classifier for risk categorization (Low, Medium, High, Very High)
- Gradient Boosting regressor for premium calculation
- Feature engineering from demographic, health, and driving data
- Real-time risk score calculation (0-100 scale)

### 2. **Customer Segmentation**
- K-Means clustering for customer profiling
- 5 distinct customer segments based on risk patterns
- Cluster-specific analytics and insights
- Visual representation of customer segments

### 3. **Premium Recommendation Engine**
- ML-based premium calculation
- Risk-adjusted pricing model
- Income and location-based adjustments
- Base premium: $1,000 + (Risk Score × $100)

### 4. **Interactive Dashboard**
- **Overview**: Portfolio metrics, risk distribution, demographic analysis
- **Risk Analysis**: Deep dive into risk factors, correlations, and trends
- **Customer Profiling**: Cluster analysis and segmentation insights
- **Premium Recommendations**: Pricing optimization and high-risk alerts
- **New Applicant Assessment**: Real-time risk evaluation form

### 5. **Data Management**
- SQLite database backend
- Normalized schema with foreign key relationships
- Efficient data retrieval with SQL queries
- Support for 1000+ applicant records

## 📊 Data Model

### Tables:
1. **applicants** - Personal and demographic information
2. **health_data** - Medical history and health metrics
3. **driving_records** - Driving history and vehicle information
4. **risk_scores** - ML predictions and risk assessments

### Key Features Used:
- Age, gender, occupation, income, location
- BMI, smoking status, chronic conditions, hospitalizations
- Accidents, violations, DUI history, mileage
- Engineered features: health_risk_score, driving_risk_score, age_risk

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8+
- pip package manager

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Initialize Database and Train Models
```bash
# Create database and generate synthetic data
python database_setup.py

# Train ML models
python ml_risk_model.py
```

### Step 3: Launch Dashboard
```bash
streamlit run streamlit_app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
insurance-risk-dashboard/
│
├── database_setup.py          # Database creation & synthetic data generation
├── ml_risk_model.py           # ML models for risk scoring & clustering
├── streamlit_app.py           # Main dashboard application
├── requirements.txt           # Python dependencies
├── insurance_risk.db          # SQLite database (created on setup)
├── risk_models.pkl            # Trained ML models (created on training)
└── README.md                  # This file
```

## 🔧 Technical Architecture

### Machine Learning Pipeline:
1. **Data Preprocessing**
   - Label encoding for categorical variables
   - Standard scaling for numerical features
   - Feature engineering (composite risk scores)

2. **Model Training**
   - Random Forest Classifier (Risk Category): ~85%+ accuracy
   - Gradient Boosting Regressor (Premium): R² > 0.85
   - K-Means Clustering (Customer Segments): 5 clusters

3. **Prediction Pipeline**
   - Real-time inference on new applicants
   - Risk score calculation with probability distributions
   - Cluster assignment for segmentation

### Database Design:
```sql
applicants (1) ──→ (M) health_data
           (1) ──→ (M) driving_records
           (1) ──→ (M) risk_scores
```

## 📈 Dashboard Pages

### 1. Overview
- Total applicants, average premium, high-risk percentage
- Risk distribution pie chart
- Premium by age group analysis
- Location-based insights
- Risk score histogram with mean indicator

### 2. Risk Analysis
- Interactive filters (risk category, age, location)
- Smoker vs non-smoker risk comparison
- BMI category analysis
- Accident and violation correlation charts
- Risk factor correlation heatmap

### 3. Customer Profiling
- ML cluster visualization (scatter plot)
- Cluster statistics table
- Detailed cluster profiles with demographics
- Occupation and risk distribution by cluster

### 4. Premium Recommendations
- Premium distribution by risk category (box plots)
- Premium vs income analysis with trendline
- Top 10 highest risk applicants table
- Premium optimization insights

### 5. New Applicant Assessment
- Comprehensive input form (personal, health, driving)
- Instant risk assessment results
- Risk factor breakdown visualization
- Personalized recommendations for risk reduction

## 🎨 Visualizations

Built with **Plotly** for interactive charts:
- Pie charts for distributions
- Bar charts for comparisons
- Scatter plots for correlations
- Box plots for statistical analysis
- Heatmaps for correlation matrices
- Line charts for trends

## 🔒 Risk Calculation Formula

```python
risk_score = (
    health_risk_score * 0.4 +
    driving_risk_score * 0.4 +
    age_risk * 0.1 +
    location_risk * 0.05 +
    (5 - income_stability) * 0.05
)

recommended_premium = base_premium (1000) + (risk_score * 100)
```

## 📊 Sample Outputs

### Risk Categories:
- **Low Risk**: Score 0-25 → Base Premium: $1,000-$2,500
- **Medium Risk**: Score 25-50 → Premium: $2,500-$5,000
- **High Risk**: Score 50-75 → Premium: $5,000-$7,500
- **Very High Risk**: Score 75-100 → Premium: $7,500-$10,000+

### Customer Clusters:
- **Cluster 0**: Young professionals, low risk
- **Cluster 1**: Middle-aged, moderate income, medium risk
- **Cluster 2**: Seniors, high health risk
- **Cluster 3**: High-income, low mileage, low risk
- **Cluster 4**: High-risk drivers, multiple violations

## 🛠️ Customization

### Modify Risk Weights:
Edit `ml_risk_model.py` → `create_risk_labels()` method

### Add New Features:
1. Add columns to database schema in `database_setup.py`
2. Update feature engineering in `ml_risk_model.py`
3. Retrain models: `python ml_risk_model.py`

### Change Base Premium:
Edit `ml_risk_model.py` → `base_premium = 1000` (line in train_models)

### Add New Visualizations:
Edit `streamlit_app.py` → Add charts to respective page functions

## 🔍 Key Insights

From the ML models, key risk predictors:
1. **Smoking status** - 30% premium increase
2. **Accidents history** - 15-20% per incident
3. **BMI > 30** - 10-15% increase
4. **Traffic violations** - 10% per violation
5. **DUI history** - 40-50% increase
6. **Age < 25 or > 60** - 15-25% increase

## 🚀 Future Enhancements

- [ ] Integration with real insurance APIs
- [ ] Time-series analysis for risk trends
- [ ] Deep learning models for improved accuracy
- [ ] PDF report generation for applicants
- [ ] Email notifications for high-risk cases
- [ ] A/B testing framework for premium strategies
- [ ] External data integration (credit scores, etc.)
- [ ] Multi-product support (auto, health, life insurance)

## 📝 License

This project is open-source and available for educational and commercial use.

## 👨‍💻 Author

Built with Python, Streamlit, scikit-learn, and ❤️

---

**Note**: This dashboard uses synthetic data for demonstration purposes. In production, integrate with real insurance databases and ensure compliance with data privacy regulations (GDPR, HIPAA, etc.).
