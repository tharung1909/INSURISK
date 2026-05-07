# Insurance Risk Database Setup
# This script creates the database and fills it with sample data

import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime

# Set random seed so we get same data every time
np.random.seed(42)

def create_database():
    """Create the database and all tables"""
    
    # Connect to database (creates file if doesn't exist)
    conn = sqlite3.connect('insurance_data.db')
    cursor = conn.cursor()
    
    # Create applicants table - stores basic info
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS applicants (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        age INTEGER,
        gender TEXT,
        occupation TEXT,
        income REAL,
        location TEXT,
        city_tier INTEGER
    )
    ''')
    
    # Create health table - stores health information
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS health_info (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        applicant_id INTEGER,
        bmi REAL,
        smoker TEXT,
        diseases INTEGER,
        hospital_visits INTEGER,
        checkups TEXT,
        FOREIGN KEY (applicant_id) REFERENCES applicants(id)
    )
    ''')
    
    # Create driving table - stores driving records
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS driving_info (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        applicant_id INTEGER,
        license_years INTEGER,
        accidents INTEGER,
        violations INTEGER,
        dui TEXT,
        car_type TEXT,
        FOREIGN KEY (applicant_id) REFERENCES applicants(id)
    )
    ''')
    
    conn.commit()
    conn.close()
    print("Database created successfully!")

def generate_sample_data(num_records=5500):
    """Generate sample insurance applicant data"""
    
    conn = sqlite3.connect('insurance_data.db')
    
    print(f"Generating {num_records} sample applicants...")
    
    # Generate applicant data
    data = {
        'name': [f"Applicant_{i}" for i in range(1, num_records + 1)],
        'age': np.random.randint(20, 70, num_records),
        'gender': np.random.choice(['Male', 'Female'], num_records),
        'occupation': np.random.choice(['Engineer', 'Doctor', 'Teacher', 'Business', 'Driver', 'Other'], num_records),
        'income': np.random.randint(300000, 2000000, num_records),  # ₹3L to ₹20L per year
        'location': np.random.choice(['Urban', 'Suburban', 'Rural'], num_records),
        'city_tier': np.random.choice([1, 2, 3], num_records)
    }
    
    # Save to database
    df = pd.DataFrame(data)
    df.to_sql('applicants', conn, if_exists='replace', index=False)
    
    # Generate health data
    health_data = {
        'applicant_id': range(1, num_records + 1),
        'bmi': np.random.uniform(18, 35, num_records),
        'smoker': np.random.choice(['Yes', 'No'], num_records, p=[0.2, 0.8]),
        'diseases': np.random.randint(0, 4, num_records),
        'hospital_visits': np.random.randint(0, 3, num_records),
        'checkups': np.random.choice(['Yes', 'No'], num_records, p=[0.7, 0.3])
    }
    
    health_df = pd.DataFrame(health_data)
    health_df.to_sql('health_info', conn, if_exists='replace', index=False)
    
    # Generate driving data
    driving_data = {
        'applicant_id': range(1, num_records + 1),
        'license_years': np.random.randint(1, 30, num_records),
        'accidents': np.random.randint(0, 4, num_records),
        'violations': np.random.randint(0, 5, num_records),
        'dui': np.random.choice(['Yes', 'No'], num_records, p=[0.05, 0.95]),
        'car_type': np.random.choice(['Sedan', 'SUV', 'Truck', 'Sports'], num_records)
    }
    
    driving_df = pd.DataFrame(driving_data)
    driving_df.to_sql('driving_info', conn, if_exists='replace', index=False)
    
    conn.close()
    print("Sample data generated successfully!")

# Run the setup
if __name__ == "__main__":
    print("Starting database setup...")
    create_database()
    generate_sample_data(5500)  # Create 500 sample applicants
    print("\nSetup complete! Database file: insurance_data.db")