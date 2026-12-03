import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

print("1. Loading Raw NASA Datasets...")
climate_df = pd.read_csv('../data/climate_raw.csv')
ndvi_df = pd.read_csv('../data/ndvi_raw.csv')

#Strip any hidden spaces from the column names
climate_df.columns = climate_df.columns.str.strip()
ndvi_df.columns = ndvi_df.columns.str.strip()

print("--- DEBUG: Columns found in Climate file ---")
print(climate_df.columns.tolist())
print("--------------------------------------------")

print("2. Standardizing Column Names & Formatting Dates...")
# This catches both the original NASA names AND potential capitalized manual renames
climate_df = climate_df.rename(columns={
    'PRECTOTCORR': 'precipitation', 
    'PRECTOT': 'precipitation',
    'Precipitation': 'precipitation',
    'T2M': 'temperature', 
    'Temperature': 'temperature',
    'GWETROOT': 'soil_moisture',
    'Soil_Moisture': 'soil_moisture'
})

# Convert YEAR and DOY (Day of Year) into a standard Date column
date_strings = climate_df['YEAR'].astype(str) + '-' + climate_df['DOY'].astype(str)
climate_df['Date'] = pd.to_datetime(date_strings, format='%Y-%j')

# Automatically find the long AppEEARS NDVI column and rename it to 'ndvi'
ndvi_col_name = [col for col in ndvi_df.columns if 'NDVI' in col.upper()][0]
ndvi_df = ndvi_df.rename(columns={ndvi_col_name: 'ndvi'})
ndvi_df['Date'] = pd.to_datetime(ndvi_df['Date'])

print("3. Merging and Interpolating Data...")
merged_df = pd.merge(climate_df, ndvi_df, on='Date', how='left')
merged_df['ndvi'] = merged_df['ndvi'].interpolate(method='linear')
merged_df = merged_df.bfill().ffill()

print("4. Mathematically Generating Drought Labels (SPI-3 Proxy)...")
merged_df['precip_90d'] = merged_df['precipitation'].rolling(window=90, min_periods=30).sum()
merged_df['month'] = merged_df['Date'].dt.month
merged_df['precip_zscore'] = merged_df.groupby('month')['precip_90d'].transform(
    lambda x: (x - x.mean()) / x.std()
)

conditions = [
    merged_df['precip_zscore'] <= -1.5,                                       
    (merged_df['precip_zscore'] > -1.5) & (merged_df['precip_zscore'] <= -1.0) 
]
merged_df['drought_risk_label'] = np.select(conditions, [2, 1], default=0)

print("5. Cleaning Up and Saving Final Dataset...")
final_df = merged_df[['precipitation', 'temperature', 'ndvi', 'soil_moisture', 'drought_risk_label']]
final_df = final_df.dropna()
final_df.to_csv('../data/nigeria_climate_data.csv', index=False)

print("\n=======================================================")
print(" SUCCESS: Data merged, labeled, and saved.")
print("=======================================================")
print(f"Total historical days processed: {len(final_df)}")
print("\nDrought Label Distribution in Dataset:")
print(final_df['drought_risk_label'].value_counts().rename({0: 'Normal', 1: 'Moderate', 2: 'Severe'}))
print("=======================================================") 