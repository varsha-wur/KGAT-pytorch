#!/usr/bin/env python3
"""
Convert MovieLens user data from .dat format to CSV for easier analysis.
"""

import csv
import pandas as pd

def convert_users_to_csv():
    """Convert users.dat to a clean CSV format with proper headers and readable values."""
    
    # Age group mappings from MovieLens README
    age_groups = {
        1: "Under 18",
        18: "18-24", 
        25: "25-34",
        35: "35-44", 
        45: "45-49",
        50: "50-55",
        56: "56+"
    }
    
    # Occupation mappings from MovieLens README
    occupations = {
        0: "other/not specified",
        1: "academic/educator", 
        2: "artist",
        3: "clerical/admin",
        4: "college/grad student",
        5: "customer service",
        6: "doctor/health care",
        7: "executive/managerial", 
        8: "farmer",
        9: "homemaker",
        10: "K-12 student",
        11: "lawyer",
        12: "programmer", 
        13: "retired",
        14: "sales/marketing",
        15: "scientist",
        16: "self-employed",
        17: "technician/engineer",
        18: "tradesman/craftsman",
        19: "unemployed",
        20: "writer"
    }
    
    # Gender mappings
    gender_map = {
        'M': 'Male',
        'F': 'Female'
    }
    
    users_data = []
    
    print("Converting users.dat to CSV format...")
    
    # Read the original users.dat file
    with open('external_datasets/movielens-1m/ml-1m/users.dat', 'r', encoding='latin-1') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split('::')
            if len(parts) >= 5:
                user_id = int(parts[0])
                gender_code = parts[1]
                age_code = int(parts[2])
                occupation_code = int(parts[3])
                zip_code = parts[4]
                
                # Convert codes to readable values
                gender = gender_map.get(gender_code, gender_code)
                age_group = age_groups.get(age_code, f"Age {age_code}")
                occupation = occupations.get(occupation_code, f"Unknown ({occupation_code})")
                
                users_data.append({
                    'user_id': user_id,
                    'gender': gender,
                    'gender_code': gender_code,
                    'age_group': age_group,
                    'age_code': age_code,
                    'occupation': occupation,
                    'occupation_code': occupation_code,
                    'zip_code': zip_code
                })
            else:
                print(f"Warning: Line {line_num} has unexpected format: {line.strip()}")
    
    # Create DataFrame
    df = pd.DataFrame(users_data)
    
    # Save to CSV
    output_file = 'datasets/movielens-1m/users.csv'
    df.to_csv(output_file, index=False)
    
    print(f"✓ Converted {len(users_data)} users to CSV format")
    print(f"✓ Saved to: {output_file}")
    
    # Display sample and summary
    print("\nSample of converted data:")
    print(df.head(10).to_string(index=False))
    
    print(f"\nDataset Summary:")
    print(f"Total users: {len(df):,}")
    print(f"Columns: {', '.join(df.columns)}")
    
    print(f"\nGender distribution:")
    print(df['gender'].value_counts().to_string())
    
    print(f"\nAge group distribution:")
    print(df['age_group'].value_counts().to_string())
    
    print(f"\nTop 10 occupations:")
    print(df['occupation'].value_counts().head(10).to_string())
    
    # Also create a simplified version with just readable columns
    df_simple = df[['user_id', 'gender', 'age_group', 'occupation', 'zip_code']].copy()
    simple_output = 'datasets/movielens-1m/users_simple.csv'
    df_simple.to_csv(simple_output, index=False)
    
    print(f"\n✓ Also created simplified version: {simple_output}")
    print("✓ Ready for analysis with pandas, Excel, or other tools!")
    
    return df

if __name__ == "__main__":
    convert_users_to_csv()
