# Insurance Risk Dashboard
# Streamlit web application for visualizing insurance risk data

import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
import pickle
from datetime import datetime   

# Page setup
st.set_page_config(page_title="Insurance Risk Dashboard", layout="wide")

# Title
st.title("Insurance Risk Profiling Dashboard")
st.markdown("---")

# Load data function
@st.cache_data
def load_data():
    """Load data from database"""
    conn = sqlite3.connect('insurance_data.db')
    
    query = """
    SELECT 
        a.ROWID as id, a.name, a.age, a.gender, a.occupation, a.income, a.location,
        h.bmi, h.smoker, h.diseases, h.hospital_visits,
        d.accidents, d.violations, d.car_type,
        p.risk_score, p.risk_category, p.premium, p.cluster
    FROM applicants a
    JOIN health_info h ON a.ROWID = h.applicant_id
    JOIN driving_info d ON a.ROWID = d.applicant_id
    LEFT JOIN predictions p ON a.ROWID = p.applicant_id
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

# Load model function
@st.cache_resource
def load_model():
    """Load trained ML model"""
    with open('risk_model.pkl', 'rb') as f:
        models = pickle.load(f)
    return models

# Load data
try:
    df = load_data()
    models = load_model()
except Exception as e:
    st.error(f"⚠️ Error loading data: {e}")
    st.info("Please make sure you have run setup_database.py and train_model.py first!")
    st.stop()

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Choose a page:", 
                        ["📊 Overview", "🔍 Risk Analysis", "👥 Customer Segments", "➕ New Applicant"])

# ==================== PAGE 1: OVERVIEW ====================
if page == "📊 Overview":
    st.header("Portfolio Overview")
    
    # Key metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Applicants", len(df))
    
    with col2:
        avg_premium = df['premium'].mean()
        st.metric("Average Premium", f"₹{avg_premium:,.0f}")
    
    with col3:
        high_risk = (df['risk_category'] == 'High').sum()
        st.metric("High Risk Count", high_risk)
    
    with col4:
        total_value = df['premium'].sum()
        st.metric("Total Portfolio", f"₹{total_value/10000000:.2f} Cr")  # In Crores
    
    st.markdown("---")
    
    # Charts in two columns
    col1, col2 = st.columns(2)
    
    with col1:
        # Risk distribution pie chart
        st.subheader("Risk Distribution")
        risk_counts = df['risk_category'].value_counts()
        # Custom colors: green for low, yellow for medium, red for high
        color_map = {'Low': '#28a745', 'Medium': '#ffc107', 'High': '#dc3545'}
        fig = px.pie(values=risk_counts.values, 
                    names=risk_counts.index,
                    color=risk_counts.index,
                    color_discrete_map=color_map)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Premium by age group
        st.subheader("Average Premium by Age Group")
        df['age_group'] = pd.cut(df['age'], bins=[0, 30, 40, 50, 60, 100],
                                labels=['20-30', '31-40', '41-50', '51-60', '60+'])
        avg_premium_age = df.groupby('age_group')['premium'].mean()
        
        fig = px.bar(x=avg_premium_age.index, y=avg_premium_age.values,
                    labels={'x': 'Age Group', 'y': 'Average Premium (₹)'},
                    color=avg_premium_age.values,
                    color_continuous_scale='Blues')
        st.plotly_chart(fig, use_container_width=True)
    
    # Location analysis
    st.subheader("Risk by Location")
    location_data = df.groupby('location').agg({
        'risk_score': 'mean',
        'premium': 'mean',
        'id': 'count'
    }).round(2)
    location_data.columns = ['Avg Risk Score', 'Avg Premium', 'Count']
    st.dataframe(location_data, use_container_width=True)

# ==================== PAGE 2: RISK ANALYSIS ====================
elif page == "🔍 Risk Analysis":
    st.header("Risk Factor Analysis")
    
    # Filters
    st.sidebar.subheader("Filters")
    
    age_filter = st.sidebar.slider("Age Range", 
                                   int(df['age'].min()), 
                                   int(df['age'].max()),
                                   (int(df['age'].min()), int(df['age'].max())))
    
    risk_filter = st.sidebar.multiselect("Risk Category",
                                        df['risk_category'].unique(),
                                        default=df['risk_category'].unique())
    
    # Apply filters
    filtered_df = df[(df['age'] >= age_filter[0]) & 
                    (df['age'] <= age_filter[1]) &
                    (df['risk_category'].isin(risk_filter))]
    
    st.info(f"Showing {len(filtered_df)} applicants")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Smoker vs Non-smoker
        st.subheader("Impact of Smoking")
        smoker_avg = filtered_df.groupby('smoker')['risk_score'].mean()
        fig = px.bar(x=smoker_avg.index, y=smoker_avg.values,
                    labels={'x': 'Smoker', 'y': 'Average Risk Score'},
                    color=smoker_avg.values,
                    color_continuous_scale='Reds')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Accidents impact
        st.subheader("Impact of Accidents")
        # Define colors for risk categories
        risk_colors = {'Low': '#28a745', 'Medium': '#ffc107', 'High': '#dc3545'}
        fig = px.scatter(filtered_df, x='accidents', y='risk_score',
                        color='risk_category',
                        color_discrete_map=risk_colors,
                        labels={'accidents': 'Number of Accidents',
                               'risk_score': 'Risk Score'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Top risk applicants
    st.subheader("🚨 Highest Risk Applicants")
    top_risk = filtered_df.nlargest(10, 'risk_score')[
        ['name', 'age', 'risk_score', 'risk_category', 'premium']
    ]
    st.dataframe(top_risk, use_container_width=True)

# ==================== PAGE 3: CUSTOMER SEGMENTS ====================
elif page == "👥 Customer Segments":
    st.header("Customer Segmentation Analysis")
    
    # Cluster overview
    st.subheader("Segment Overview")
    cluster_stats = df.groupby('cluster').agg({
        'id': 'count',
        'age': 'mean',
        'income': 'mean',
        'risk_score': 'mean',
        'premium': 'mean'
    }).round(2)
    
    cluster_stats.columns = ['Count', 'Avg Age', 'Avg Income', 'Avg Risk', 'Avg Premium']
    st.dataframe(cluster_stats, use_container_width=True)
    
    # Scatter plot
    st.subheader("Customer Segments Visualization")
    fig = px.scatter(df, x='income', y='risk_score',
                    color='cluster',
                    size='premium',
                    hover_data=['name', 'age'],
                    labels={'income': 'Annual Income (₹)',
                           'risk_score': 'Risk Score',
                           'cluster': 'Segment'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Segment details
    selected_cluster = st.selectbox("Select Segment for Details:", sorted(df['cluster'].unique()))
    
    cluster_df = df[df['cluster'] == selected_cluster]
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Members", len(cluster_df))
    with col2:
        st.metric("Avg Risk", f"{cluster_df['risk_score'].mean():.2f}")
    with col3:
        st.metric("Avg Premium", f"₹{cluster_df['premium'].mean():,.0f}")
    
    # Risk distribution for this segment
    risk_dist = cluster_df['risk_category'].value_counts()
    fig = px.bar(x=risk_dist.index, y=risk_dist.values,
                labels={'x': 'Risk Category', 'y': 'Count'},
                color=risk_dist.values,
                color_continuous_scale='Oranges')
    st.plotly_chart(fig, use_container_width=True)

# ==================== PAGE 4: NEW APPLICANT ====================
elif page == "➕ New Applicant":
    st.header("Assess Your Insurance Risk")
    
    st.write("Fill in your details to get a personalized risk assessment and premium estimate")
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Personal Information")
        name = st.text_input("Full Name", placeholder="Enter your name")
        age = st.number_input("Age", 20, 70, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        occupation = st.selectbox("Occupation", 
                                 ["Engineer", "Doctor", "Teacher", "Business", "Driver", "Other"])
        income = st.number_input("Annual Income (₹)", 300000, 5000000, 600000, step=50000)
        location = st.selectbox("Location", ["Urban", "Suburban", "Rural"])
        
        st.subheader("Health Information")
        bmi = st.number_input("BMI (Body Mass Index)", 15.0, 40.0, 25.0, help="Normal BMI: 18.5 - 24.9")
        smoker = st.selectbox("Do you smoke?", ["No", "Yes"])
        diseases = st.number_input("Chronic Diseases", 0, 5, 0, help="e.g., Diabetes, Hypertension")
        hospital_visits = st.number_input("Hospital Visits (last 2 years)", 0, 10, 0)
        checkups = st.selectbox("Regular Health Checkups?", ["Yes", "No"])
    
    with col2:
        st.subheader("Driving Information")
        license_years = st.number_input("Years of Driving Experience", 0, 50, 10)
        accidents = st.number_input("Accidents (last 3 years)", 0, 10, 0)
        violations = st.number_input("Traffic Violations (last 3 years)", 0, 10, 0)
        dui = st.selectbox("DUI/Drunk Driving History?", ["No", "Yes"])
        car_type = st.selectbox("Vehicle Type", ["Sedan", "SUV", "Truck", "Sports","Others", "None"])
    
    if st.button("Get My Risk Assessment", type="primary", use_container_width=True):
        # Calculate risk score
        health_risk = (
            (max(0, bmi - 25) * 0.5) +
            (3 if smoker == 'Yes' else 0) +
            (diseases * 2) +
            (hospital_visits * 1.5)
        )
        
        driving_risk = (
            (accidents * 3) +
            (violations * 2) +
            (5 if dui == 'Yes' else 0)
        )
        
        age_risk = 2 if age < 25 or age > 60 else 1
        
        total_risk = health_risk + driving_risk + age_risk
        
        # Determine category
        if total_risk <= 5:
            category = "Low"
            color = "🟢"
        elif total_risk <= 10:
            category = "Medium"
            color = "🟡"
        else:
            category = "High"
            color = "🔴"
        
        # Calculate premium
        premium = 10000 + (total_risk * 1000)  # ₹10,000 base + ₹1,000 per risk point
        
        # Save to database (optional - for backend tracking)
        try:
            conn = sqlite3.connect('insurance_data.db')
            cursor = conn.cursor()
            
            # Insert into applicants table
            cursor.execute('''
                INSERT INTO applicants (name, age, gender, occupation, income, location, city_tier)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (name if name else "Client", age, gender, occupation, income, location, 1))
            
            applicant_id = cursor.lastrowid
            
            # Insert into health_info table
            cursor.execute('''
                INSERT INTO health_info (applicant_id, bmi, smoker, diseases, hospital_visits, checkups)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (applicant_id, bmi, smoker, diseases, hospital_visits, checkups))
            
            # Insert into driving_info table
            cursor.execute('''
                INSERT INTO driving_info (applicant_id, license_years, accidents, violations, dui, car_type)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (applicant_id, license_years, accidents, violations, dui, car_type))
            
            # Insert into predictions table
            cursor.execute('''
                INSERT INTO predictions (applicant_id, risk_score, risk_category, premium, cluster)
                VALUES (?, ?, ?, ?, ?)
            ''', (applicant_id, total_risk, category, premium, 0))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            pass  # Silent fail - client doesn't need to know about backend storage
        
        # Display results
        st.success("✅ Your Risk Assessment is Ready!")
        st.balloons()
        
        # Main results
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Your Risk Score", f"{total_risk:.1f}/30", help="Lower is better")
        with col2:
            st.metric("Risk Category", f"{color} {category}")
        with col3:
            st.metric("Recommended Premium", f"₹{premium:,.0f}/year", 
                     delta=f"₹{premium/12:,.0f}/month")
        
        st.markdown("---")
        
        # Risk breakdown
        st.subheader("📊 Your Risk Profile Breakdown")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Health Risk", f"{health_risk:.1f}", 
                     help="Based on BMI, smoking, diseases, hospital visits")
        with col2:
            st.metric("Driving Risk", f"{driving_risk:.1f}",
                     help="Based on accidents, violations, DUI history")
        with col3:
            st.metric("Age Factor", f"{age_risk:.1f}",
                     help="Age-related risk adjustment")
        
        # Visual risk indicator
        st.markdown("---")
        st.subheader("🎯 What This Means for You")
        
        if category == "Low":
            st.success("""
            **Great News! You're in the Low Risk Category** 🎉
            
            Your healthy lifestyle and safe driving habits qualify you for our best rates. 
            You could save up to 30% compared to average premiums!
            """)
        elif category == "Medium":
            st.info("""
            **You're in the Medium Risk Category**
            
            Your premium is moderate. You have opportunities to reduce your risk 
            and potentially lower your premium in the future.
            """)
        else:
            st.warning("""
            **You're in the High Risk Category**
            
            Your current lifestyle and driving patterns indicate higher risk. 
            Following the recommendations below can help reduce your premium over time.
            """)
        
        # Personalized recommendations
        st.markdown("---")
        st.subheader("💡 Personalized Recommendations")
        
        recommendations = []
        savings = []
        
        if smoker == "Yes":
            recommendations.append("🚭 **Quit Smoking**: This is the single biggest change you can make")
            savings.append("Potential savings: ₹3,000 - ₹5,000/year")
        
        if bmi > 30:
            recommendations.append("🏃 **Reduce BMI**: Aim for BMI between 18.5 - 24.9")
            savings.append("Potential savings: ₹1,500 - ₹3,000/year")
        elif bmi > 25:
            recommendations.append("🏃 **Maintain Healthy Weight**: You're close to optimal BMI")
            savings.append("Potential savings: ₹500 - ₹1,000/year")
        
        if accidents > 0:
            recommendations.append("🚗 **Defensive Driving Course**: Improve your driving skills")
            savings.append("Potential savings: ₹2,000 - ₹4,000/year")
        
        if violations > 0:
            recommendations.append("⚠️ **Follow Traffic Rules**: Avoid violations in the future")
            savings.append("Potential savings: ₹1,000 - ₹2,000/year")
        
        if checkups == "No":
            recommendations.append("🏥 **Regular Health Checkups**: Annual checkups help detect issues early")
            savings.append("Benefit: Better health management")
        
        if diseases > 0:
            recommendations.append("💊 **Manage Chronic Conditions**: Follow doctor's advice regularly")
            savings.append("Benefit: Prevent complications")
        
        if not recommendations:
            st.success("✅ **Excellent!** You're already following healthy habits. Keep it up!")
            st.info("💰 **Tip**: Maintain your current lifestyle to keep enjoying low premiums")
        else:
            for i, (rec, save) in enumerate(zip(recommendations, savings), 1):
                with st.expander(f"Recommendation {i}: {rec.split(':')[0]}", expanded=True):
                    st.write(rec)
                    st.caption(save)
        
        # Next steps
        st.markdown("---")
        st.subheader("📋 Next Steps")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("""
            **To Get Your Policy:**
            1. Save this assessment (screenshot)
            2. Visit our office or website
            3. Complete medical examination (if required)
            4. Choose payment plan
            5. Receive your policy document
            """)
        
        with col2:
            st.info("""
            **Payment Options:**
            - **Annual**: ₹{:,.0f} (Save 5%)
            - **Semi-Annual**: ₹{:,.0f} × 2
            - **Quarterly**: ₹{:,.0f} × 4
            - **Monthly**: ₹{:,.0f} × 12
            """.format(
                premium * 0.95,
                premium / 2,
                premium / 4,
                premium / 12
            ))
        
        # Download/Print option
        st.markdown("---")
        st.download_button(
            label="📄 Download Assessment Summary",
            data=f"""
INSURANCE RISK ASSESSMENT SUMMARY
=================================

Personal Details:
- Name: {name if name else 'Not Provided'}
- Age: {age}
- Occupation: {occupation}
- Annual Income: ₹{income:,}

Assessment Results:
- Risk Score: {total_risk:.1f}/30
- Risk Category: {category}
- Recommended Premium: ₹{premium:,}/year (₹{premium/12:,.0f}/month)

Risk Breakdown:
- Health Risk: {health_risk:.1f}
- Driving Risk: {driving_risk:.1f}
- Age Factor: {age_risk:.1f}

Date: {pd.Timestamp.now().strftime('%d-%m-%Y %H:%M')}

This is a preliminary assessment. Final premium may vary based on medical examination.
            """,
            file_name=f"insurance_assessment_{pd.Timestamp.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
        )


# 1. Get the current time for the refresh stamp
now = datetime.now().strftime("%I:%M %p")

st.markdown("---")

# 2. The Footer Layout
st.markdown(
    f"""
    <div style="text-align: center; color: #6c757d; font-family: sans-serif;">
        <p style="margin-bottom: 8px;">
            🕒 <b>Last updated:</b> {now} &nbsp
        </p>
        <p style="font-size: 0.85rem; opacity: 0.7;">
            Insurance Risk Profiling Dashboard 
        </p>
    </div>
    """,
    unsafe_allow_html=True
)