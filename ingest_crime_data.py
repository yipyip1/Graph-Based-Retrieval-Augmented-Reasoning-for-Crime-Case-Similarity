import pandas as pd
import numpy as np
from pathlib import Path
import glob
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# Dataset paths - Configured to match your actual files
CHICAGO_PATH = DATA_DIR / "Chicago_Crimes_-_2001_to_Present_20251224.csv"
UK_ROOT = DATA_DIR / "Uk police"  # Note: folder name has space and capital U
TORONTO_HOMICIDE_PATH = DATA_DIR / "Toronto_Homicides_Open_Data_ASR_RC_TBL_002_-3808214233915742151.csv"
TORONTO_MAJOR_CRIME_PATH = DATA_DIR / "Toronto_Major_Crime_Indicators_Open_Data_-3805566126367379926.csv"
TORONTO_SHOOTING_PATH = DATA_DIR / "Toronto_Shooting_and_Firearm_Discharges_Open_Data_-2630709695104719865.csv"
NSW_PATH = DATA_DIR / "NSW_SuburbData" / "SuburbData25Q3.csv"
UNODC_HOMICIDE_PATH = DATA_DIR / "UN_data_cts_intentional_homicide.csv"
UNODC_VIOLENCE_PATH = DATA_DIR / "UN_data_cts_violent_and_sexual_crime.csv"
US_KAGGLE_PATH = DATA_DIR / "US_crime" / "US_Crime_DataSet.csv"

# Output paths
OUTPUT_PARQUET = PROCESSED_DIR / "crimes_master.parquet"
OUTPUT_CSV = PROCESSED_DIR / "crimes_master.csv"

# Canonical schema column order
CANONICAL_COLUMNS = [
    'case_id',
    'country',
    'region',
    'year',
    'month',
    'crime_type',
    'weapon_class',
    'location_type',
    'latitude',
    'longitude',
    'text_description',
    'source_dataset',
    'source_file'
]


def clean_text(text):
    if pd.isna(text):
        return None
    
    text = str(text).strip().lower()
    text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with single space
    
    if len(text) > 2000:
        text = text[:2000]  # Truncate extremely long text
    
    return text if text else None


def map_weapon_class(weapon_text):
    if pd.isna(weapon_text):
        return 'unknown'
    
    weapon_text = str(weapon_text).lower()
    
    # Firearm keywords
    if any(kw in weapon_text for kw in ['gun', 'firearm', 'handgun', 'rifle', 'shotgun', 
                                          'pistol', 'revolver', 'shooting', 'shot']):
        return 'firearm'
    
    # Sharp object keywords
    if any(kw in weapon_text for kw in ['knife', 'blade', 'stab', 'cutting', 'sharp',
                                          'sword', 'machete', 'razor']):
        return 'sharp'
    
    # Blunt object keywords
    if any(kw in weapon_text for kw in ['blunt', 'club', 'bat', 'hammer', 'brick',
                                          'bludgeon', 'beating']):
        return 'blunt'
    
    # Strangulation keywords
    if any(kw in weapon_text for kw in ['strang', 'chok', 'asphyx', 'suffoc']):
        return 'strangulation'
    
    # Check for "other" or specific non-weapon
    if any(kw in weapon_text for kw in ['other', 'none', 'hands', 'fist', 'feet',
                                          'unknown', 'not stated']):
        if 'none' in weapon_text or 'hands' in weapon_text or 'fist' in weapon_text:
            return 'other'
        return 'unknown'
    
    return 'other'


def map_location_type(location_text):
    """
    Map location descriptions to standardized types.
    Returns: indoor, outdoor, public, vehicle, unknown
    """
    if pd.isna(location_text):
        return 'unknown'
    
    location_text = str(location_text).lower()
    
    # Indoor keywords
    if any(kw in location_text for kw in ['residence', 'house', 'apartment', 'home',
                                            'building', 'indoor', 'room', 'dwelling']):
        return 'indoor'
    
    # Vehicle keywords
    if any(kw in location_text for kw in ['vehicle', 'car', 'auto', 'parking']):
        return 'vehicle'
    
    # Public place keywords
    if any(kw in location_text for kw in ['street', 'sidewalk', 'public', 'park',
                                            'alley', 'commercial', 'retail', 'store',
                                            'restaurant', 'bar', 'school']):
        return 'public'
    
    # Outdoor keywords
    if any(kw in location_text for kw in ['outdoor', 'outside', 'yard', 'field']):
        return 'outdoor'
    
    return 'unknown'


def create_canonical_dataframe(df, source_dataset, source_file):
    """
    Ensure dataframe has all canonical columns in the correct order.
    """
    # Add missing columns with None values
    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = None
    
    # Set source info if not already set
    if 'source_dataset' not in df.columns or df['source_dataset'].isna().all():
        df['source_dataset'] = source_dataset
    if 'source_file' not in df.columns or df['source_file'].isna().all():
        df['source_file'] = source_file
    
    # Ensure correct column order
    df = df[CANONICAL_COLUMNS]
    
    # Convert types safely
    df['case_id'] = df['case_id'].astype(str)
    df['country'] = df['country'].astype(str)
    df['region'] = df['region'].astype(str)  # Ensure string type
    df['year'] = pd.to_numeric(df['year'], errors='coerce').astype('Int64')
    df['month'] = pd.to_numeric(df['month'], errors='coerce').astype('Int64')
    df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
    df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
    
    return df


# ============================================================================
# DATASET LOADERS
# ============================================================================

def load_chicago_homicide(path):
    """
    Load and normalize Chicago crime dataset.
    """
    print(f"Loading Chicago dataset from {path}...")
    
    if not path.exists():
        print(f"  WARNING: File not found: {path}")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    
    try:
        # Read CSV with low_memory=False to avoid dtype warnings
        df = pd.read_csv(path, low_memory=False)
        print(f"  Loaded {len(df):,} rows")
        
        # Column mapping for Chicago data
        column_map = {
            'ID': 'id',
            'Case Number': 'case_number',
            'Date': 'date',
            'Primary Type': 'crime_type',
            'Description': 'crime_description',
            'Location Description': 'location_description',
            'Arrest': 'arrest',
            'Latitude': 'latitude',
            'Longitude': 'longitude',
            'Year': 'year',
            'Block': 'block',
            'IUCR': 'iucr',
            'Beat': 'beat',
            'District': 'district',
            'Ward': 'ward',
            'Community Area': 'community_area'
        }
        
        # Rename columns
        df = df.rename(columns=column_map)
        
        # Create canonical fields
        result_df = pd.DataFrame()
        
        # case_id
        if 'id' in df.columns:
            result_df['case_id'] = 'chicago_' + df['id'].fillna('').astype(str)
        elif 'case_number' in df.columns:
            result_df['case_id'] = 'chicago_' + df['case_number'].fillna('').astype(str)
        else:
            result_df['case_id'] = 'chicago_' + df.index.astype(str)
        
        # country and region
        result_df['country'] = 'USA'
        result_df['region'] = df.get('district', df.get('ward', 'chicago')).fillna('chicago')
        
        # year and month
        if 'date' in df.columns:
            dates = pd.to_datetime(df['date'], errors='coerce')
            result_df['year'] = dates.dt.year
            result_df['month'] = dates.dt.month
        elif 'year' in df.columns:
            result_df['year'] = df['year']
            result_df['month'] = None
        else:
            result_df['year'] = None
            result_df['month'] = None
        
        # crime_type
        result_df['crime_type'] = df.get('crime_type', df.get('crime_description', None))
        result_df['crime_type'] = result_df['crime_type'].apply(clean_text)
        
        # weapon_class
        weapon_desc = df.get('crime_description', df.get('crime_type', ''))
        result_df['weapon_class'] = weapon_desc.apply(map_weapon_class)
        
        # location_type
        location_desc = df.get('location_description', '')
        result_df['location_type'] = location_desc.apply(map_location_type)
        
        # lat/lon
        result_df['latitude'] = df.get('latitude', None)
        result_df['longitude'] = df.get('longitude', None)
        
        # text_description
        desc_parts = []
        if 'crime_type' in df.columns:
            desc_parts.append(df['crime_type'].fillna(''))
        if 'crime_description' in df.columns:
            desc_parts.append(df['crime_description'].fillna(''))
        if 'location_description' in df.columns:
            desc_parts.append(df['location_description'].fillna(''))
        
        if desc_parts:
            result_df['text_description'] = desc_parts[0]
            for part in desc_parts[1:]:
                result_df['text_description'] = result_df['text_description'] + ' ' + part
            result_df['text_description'] = result_df['text_description'].apply(clean_text)
        else:
            result_df['text_description'] = None
        
        # source info
        result_df['source_dataset'] = 'chicago'
        result_df['source_file'] = path.name
        
        # Create canonical dataframe
        result_df = create_canonical_dataframe(result_df, 'chicago', path.name)
        
        # Drop duplicates
        result_df = result_df.drop_duplicates()
        
        print(f"  Processed {len(result_df):,} rows from Chicago dataset")
        return result_df
        
    except Exception as e:
        print(f"  ERROR loading Chicago dataset: {e}")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)


def load_uk_police(root_folder):
    """
    Load and normalize UK police crime dataset.
    Recursively reads all CSVs under data/raw/uk_police/YYYY-MM/*.csv
    """
    print(f"Loading UK Police dataset from {root_folder}...")
    
    if not root_folder.exists():
        print(f"  WARNING: Folder not found: {root_folder}")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    
    all_dfs = []
    
    # Find all CSV files recursively
    csv_files = list(root_folder.glob("**/*.csv"))
    print(f"  Found {len(csv_files)} CSV files")
    
    for idx, csv_file in enumerate(csv_files):
        if idx % 100 == 0:
            print(f"    Processing file {idx+1}/{len(csv_files)}...")
        
        try:
            # Extract year and month from parent folder (YYYY-MM format)
            folder_name = csv_file.parent.name
            year_month_match = re.match(r'(\d{4})-(\d{2})', folder_name)
            if year_month_match:
                year = int(year_month_match.group(1))
                month = int(year_month_match.group(2))
            else:
                year = None
                month = None
            
            # Extract region from filename
            # Format: YYYY-MM-region-street.csv
            filename = csv_file.stem
            parts = filename.split('-')
            if len(parts) >= 3:
                # Remove year-month prefix, keep middle parts as region
                region = '-'.join(parts[2:-1])  # Everything except YYYY-MM and "street"
            else:
                region = 'unknown'
            
            # Read CSV
            df = pd.read_csv(csv_file, low_memory=False)
            
            if len(df) == 0:
                continue
            
            # Create result dataframe
            result_df = pd.DataFrame()
            
            # case_id
            result_df['case_id'] = f'uk_{region}_{year}_{month}_' + df.index.astype(str)
            
            # country and region
            result_df['country'] = 'UK'
            result_df['region'] = region
            
            # year and month
            result_df['year'] = year
            result_df['month'] = month
            
            # crime_type
            crime_col = None
            for col in ['Crime type', 'crime_type', 'Crime Type', 'Category']:
                if col in df.columns:
                    crime_col = col
                    break
            
            if crime_col:
                result_df['crime_type'] = df[crime_col].apply(clean_text)
            else:
                result_df['crime_type'] = None
            
            # weapon_class (mostly unknown for UK data)
            if crime_col:
                result_df['weapon_class'] = df[crime_col].apply(map_weapon_class)
            else:
                result_df['weapon_class'] = 'unknown'
            
            # location_type
            location_col = None
            for col in ['Location', 'location', 'LSOA name', 'Location type']:
                if col in df.columns:
                    location_col = col
                    break
            
            if location_col:
                result_df['location_type'] = df[location_col].apply(map_location_type)
            else:
                result_df['location_type'] = 'unknown'
            
            # lat/lon
            lat_col = None
            lon_col = None
            for col in ['Latitude', 'latitude', 'Lat']:
                if col in df.columns:
                    lat_col = col
                    break
            for col in ['Longitude', 'longitude', 'Lon', 'Long']:
                if col in df.columns:
                    lon_col = col
                    break
            
            result_df['latitude'] = df[lat_col] if lat_col else None
            result_df['longitude'] = df[lon_col] if lon_col else None
            
            # text_description
            desc = f"crime in {region}, {year}-{month:02d}"
            if crime_col and crime_col in df.columns:
                result_df['text_description'] = df[crime_col].fillna('') + f' in {region}, {year}-{month:02d}'
                result_df['text_description'] = result_df['text_description'].apply(clean_text)
            else:
                result_df['text_description'] = desc
            
            # source info
            result_df['source_dataset'] = 'uk_police'
            result_df['source_file'] = csv_file.name
            
            # Create canonical dataframe
            result_df = create_canonical_dataframe(result_df, 'uk_police', csv_file.name)
            
            all_dfs.append(result_df)
            
        except Exception as e:
            print(f"    ERROR processing {csv_file.name}: {e}")
            continue
    
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined = combined.drop_duplicates()
        print(f"  Processed {len(combined):,} rows from UK Police dataset")
        return combined
    else:
        print(f"  No data loaded from UK Police dataset")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)


def load_toronto(homicide_path, major_crime_path, shooting_path):
    """
    Load and normalize Toronto police crime datasets.
    """
    print(f"Loading Toronto datasets...")
    
    all_dfs = []
    
    # Load homicide data
    if homicide_path.exists():
        try:
            print(f"  Loading homicides from {homicide_path.name}...")
            # UNODC data has 2 header rows, skip them
            df = pd.read_csv(homicide_path, skiprows=2, low_memory=False)
            print(f"    Loaded {len(df):,} rows")
            
            result_df = pd.DataFrame()
            
            # case_id
            if 'Event Unique ID' in df.columns:
                result_df['case_id'] = 'toronto_homicide_' + df['Event Unique ID'].astype(str)
            else:
                result_df['case_id'] = 'toronto_homicide_' + df.index.astype(str)
            
            # country and region
            result_df['country'] = 'Canada'
            result_df['region'] = df.get('Neighbourhood', df.get('Division', 'toronto')).fillna('toronto')
            
            # year and month
            if 'Occurrence Date' in df.columns:
                dates = pd.to_datetime(df['Occurrence Date'], errors='coerce')
                result_df['year'] = dates.dt.year
                result_df['month'] = dates.dt.month
            elif 'Occurrence_year' in df.columns:
                result_df['year'] = df['Occurrence_year']
                result_df['month'] = df.get('Occurrence_month', None)
            else:
                result_df['year'] = None
                result_df['month'] = None
            
            # crime_type
            result_df['crime_type'] = 'homicide'
            
            # weapon_class
            weapon_col = None
            for col in ['Homicide Type', 'Type', 'homicide_type']:
                if col in df.columns:
                    weapon_col = col
                    break
            
            if weapon_col:
                result_df['weapon_class'] = df[weapon_col].apply(map_weapon_class)
            else:
                result_df['weapon_class'] = 'unknown'
            
            # location_type
            location_col = None
            for col in ['Location Type', 'location_type']:
                if col in df.columns:
                    location_col = col
                    break
            
            if location_col:
                result_df['location_type'] = df[location_col].apply(map_location_type)
            else:
                result_df['location_type'] = 'unknown'
            
            # lat/lon
            result_df['latitude'] = df.get('Lat', df.get('Latitude', None))
            result_df['longitude'] = df.get('Long', df.get('Longitude', None))
            
            # text_description
            desc_parts = ['homicide']
            for col in ['Homicide Type', 'Location Type', 'Neighbourhood']:
                if col in df.columns:
                    desc_parts.append(df[col].fillna('').astype(str))
            
            if len(desc_parts) > 1:
                result_df['text_description'] = desc_parts[0]
                for part in desc_parts[1:]:
                    result_df['text_description'] = result_df['text_description'] + ' ' + part
                result_df['text_description'] = result_df['text_description'].apply(clean_text)
            else:
                result_df['text_description'] = 'homicide in toronto'
            
            # source info
            result_df['source_dataset'] = 'toronto'
            result_df['source_file'] = homicide_path.name
            
            result_df = create_canonical_dataframe(result_df, 'toronto', homicide_path.name)
            all_dfs.append(result_df)
            print(f"    Processed {len(result_df):,} homicide rows")
            
        except Exception as e:
            print(f"    ERROR loading Toronto homicides: {e}")
    
    # Load major crime data
    if major_crime_path.exists():
        try:
            print(f"  Loading major crimes from {major_crime_path.name}...")
            df = pd.read_csv(major_crime_path, low_memory=False)
            print(f"    Loaded {len(df):,} rows")
            
            result_df = pd.DataFrame()
            
            # case_id
            if 'EVENT_UNIQUE_ID' in df.columns:
                result_df['case_id'] = 'toronto_crime_' + df['EVENT_UNIQUE_ID'].astype(str)
            elif 'event_unique_id' in df.columns:
                result_df['case_id'] = 'toronto_crime_' + df['event_unique_id'].astype(str)
            else:
                result_df['case_id'] = 'toronto_crime_' + df.index.astype(str)
            
            # country and region
            result_df['country'] = 'Canada'
            result_df['region'] = df.get('NEIGHBOURHOOD_158', df.get('DIVISION', 'toronto')).fillna('toronto')
            
            # year and month
            if 'OCC_DATE' in df.columns:
                dates = pd.to_datetime(df['OCC_DATE'], errors='coerce')
                result_df['year'] = dates.dt.year
                result_df['month'] = dates.dt.month
            elif 'OCC_YEAR' in df.columns:
                result_df['year'] = df['OCC_YEAR']
                result_df['month'] = df.get('OCC_MONTH', None)
            else:
                result_df['year'] = None
                result_df['month'] = None
            
            # crime_type
            crime_col = None
            for col in ['MCI_CATEGORY', 'OFFENCE', 'mci_category', 'offence']:
                if col in df.columns:
                    crime_col = col
                    break
            
            result_df['crime_type'] = df[crime_col].apply(clean_text) if crime_col else None
            
            # weapon_class
            if crime_col:
                result_df['weapon_class'] = df[crime_col].apply(map_weapon_class)
            else:
                result_df['weapon_class'] = 'unknown'
            
            # location_type
            location_col = None
            for col in ['PREMISES_TYPE', 'premises_type', 'LOCATION_TYPE']:
                if col in df.columns:
                    location_col = col
                    break
            
            if location_col:
                result_df['location_type'] = df[location_col].apply(map_location_type)
            else:
                result_df['location_type'] = 'unknown'
            
            # lat/lon
            result_df['latitude'] = df.get('LAT_WGS84', df.get('Lat', None))
            result_df['longitude'] = df.get('LONG_WGS84', df.get('Long', None))
            
            # text_description
            desc_parts = []
            for col in ['MCI_CATEGORY', 'OFFENCE', 'PREMISES_TYPE']:
                if col in df.columns:
                    desc_parts.append(df[col].fillna('').astype(str))
            
            if desc_parts:
                result_df['text_description'] = desc_parts[0]
                for part in desc_parts[1:]:
                    result_df['text_description'] = result_df['text_description'] + ' ' + part
                result_df['text_description'] = result_df['text_description'].apply(clean_text)
            else:
                result_df['text_description'] = 'crime in toronto'
            
            # source info
            result_df['source_dataset'] = 'toronto'
            result_df['source_file'] = major_crime_path.name
            
            result_df = create_canonical_dataframe(result_df, 'toronto', major_crime_path.name)
            all_dfs.append(result_df)
            print(f"    Processed {len(result_df):,} major crime rows")
            
        except Exception as e:
            print(f"    ERROR loading Toronto major crimes: {e}")
    
    # Load shooting data
    if shooting_path.exists():
        try:
            print(f"  Loading shootings from {shooting_path.name}...")
            df = pd.read_csv(shooting_path, low_memory=False)
            print(f"    Loaded {len(df):,} rows")
            
            result_df = pd.DataFrame()
            
            # case_id
            if 'EVENT_UNIQUE_ID' in df.columns:
                result_df['case_id'] = 'toronto_shooting_' + df['EVENT_UNIQUE_ID'].astype(str)
            elif 'event_unique_id' in df.columns:
                result_df['case_id'] = 'toronto_shooting_' + df['event_unique_id'].astype(str)
            else:
                result_df['case_id'] = 'toronto_shooting_' + df.index.astype(str)
            
            # country and region
            result_df['country'] = 'Canada'
            result_df['region'] = df.get('NEIGHBOURHOOD_158', df.get('DIVISION', 'toronto')).fillna('toronto')
            
            # year and month
            if 'OCC_DATE' in df.columns:
                dates = pd.to_datetime(df['OCC_DATE'], errors='coerce')
                result_df['year'] = dates.dt.year
                result_df['month'] = dates.dt.month
            elif 'OCC_YEAR' in df.columns:
                result_df['year'] = df['OCC_YEAR']
                result_df['month'] = df.get('OCC_MONTH', None)
            else:
                result_df['year'] = None
                result_df['month'] = None
            
            # crime_type
            result_df['crime_type'] = 'shooting'
            
            # weapon_class
            result_df['weapon_class'] = 'firearm'
            
            # location_type
            location_col = None
            for col in ['PREMISES_TYPE', 'premises_type', 'LOCATION_TYPE']:
                if col in df.columns:
                    location_col = col
                    break
            
            if location_col:
                result_df['location_type'] = df[location_col].apply(map_location_type)
            else:
                result_df['location_type'] = 'unknown'
            
            # lat/lon
            result_df['latitude'] = df.get('LAT_WGS84', df.get('Lat', None))
            result_df['longitude'] = df.get('LONG_WGS84', df.get('Long', None))
            
            # text_description
            desc_parts = ['shooting']
            for col in ['PREMISES_TYPE', 'NEIGHBOURHOOD_158']:
                if col in df.columns:
                    desc_parts.append(df[col].fillna('').astype(str))
            
            result_df['text_description'] = desc_parts[0]
            for part in desc_parts[1:]:
                result_df['text_description'] = result_df['text_description'] + ' ' + part
            result_df['text_description'] = result_df['text_description'].apply(clean_text)
            
            # source info
            result_df['source_dataset'] = 'toronto'
            result_df['source_file'] = shooting_path.name
            
            result_df = create_canonical_dataframe(result_df, 'toronto', shooting_path.name)
            all_dfs.append(result_df)
            print(f"    Processed {len(result_df):,} shooting rows")
            
        except Exception as e:
            print(f"    ERROR loading Toronto shootings: {e}")
    
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined = combined.drop_duplicates()
        print(f"  Total Toronto records: {len(combined):,}")
        return combined
    else:
        print(f"  No data loaded from Toronto datasets")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)


def load_nsw(path):
    """
    Load and normalize NSW crime statistics.
    """
    print(f"Loading NSW dataset from {path}...")
    
    if not path.exists():
        print(f"  WARNING: File not found: {path}")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    
    try:
        df = pd.read_csv(path, low_memory=False)
        print(f"  Loaded {len(df):,} rows")
        
        result_df = pd.DataFrame()
        
        # case_id
        result_df['case_id'] = 'nsw_' + df.index.astype(str)
        
        # country and region
        result_df['country'] = 'Australia'
        result_df['region'] = df.get('Suburb', df.get('LGA', 'nsw')).fillna('nsw')
        
        # year and month
        # NSW data might have Quarter/Year format
        if 'Year' in df.columns:
            result_df['year'] = df['Year']
        else:
            result_df['year'] = None
        
        if 'Quarter' in df.columns:
            # Map quarter to approximate month (Q1->3, Q2->6, Q3->9, Q4->12)
            quarter_map = {'Q1': 3, 'Q2': 6, 'Q3': 9, 'Q4': 12}
            result_df['month'] = df['Quarter'].map(quarter_map)
        else:
            result_df['month'] = None
        
        # crime_type
        crime_col = None
        for col in ['Offence category', 'offence_category', 'Crime Type', 'Subcategory']:
            if col in df.columns:
                crime_col = col
                break
        
        result_df['crime_type'] = df[crime_col].apply(clean_text) if crime_col else None
        
        # weapon_class
        if crime_col:
            result_df['weapon_class'] = df[crime_col].apply(map_weapon_class)
        else:
            result_df['weapon_class'] = 'unknown'
        
        # location_type (mostly unknown for NSW aggregate data)
        result_df['location_type'] = 'unknown'
        
        # lat/lon (unlikely in aggregate stats)
        result_df['latitude'] = None
        result_df['longitude'] = None
        
        # text_description
        desc_parts = []
        for col in ['Offence category', 'Subcategory', 'Suburb']:
            if col in df.columns:
                desc_parts.append(df[col].fillna('').astype(str))
        
        if desc_parts:
            result_df['text_description'] = desc_parts[0]
            for part in desc_parts[1:]:
                result_df['text_description'] = result_df['text_description'] + ' ' + part
            result_df['text_description'] = result_df['text_description'] + ' in nsw'
            result_df['text_description'] = result_df['text_description'].apply(clean_text)
        else:
            result_df['text_description'] = 'crime in nsw'
        
        # source info
        result_df['source_dataset'] = 'nsw'
        result_df['source_file'] = path.name
        
        result_df = create_canonical_dataframe(result_df, 'nsw', path.name)
        result_df = result_df.drop_duplicates()
        
        print(f"  Processed {len(result_df):,} rows from NSW dataset")
        return result_df
        
    except Exception as e:
        print(f"  ERROR loading NSW dataset: {e}")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)


def load_unodc(homicide_path, violence_path):
    """
    Load and normalize UNODC crime statistics.
    """
    print(f"Loading UNODC datasets...")
    
    all_dfs = []
    
    # Load homicide data
    if homicide_path.exists():
        try:
            print(f"  Loading homicides from {homicide_path.name}...")
            # UNODC data has 2 header rows, skip them
            df = pd.read_csv(homicide_path, skiprows=2, low_memory=False)
            print(f"    Loaded {len(df):,} rows")
            
            result_df = pd.DataFrame()
            
            # case_id
            result_df['case_id'] = 'unodc_homicide_' + df.index.astype(str)
            
            # country and region
            country_col = 'Country' if 'Country' in df.columns else 'country' if 'country' in df.columns else None
            if country_col:
                result_df['country'] = df[country_col].fillna('unknown')
            else:
                result_df['country'] = 'unknown'
            
            region_col = 'Region' if 'Region' in df.columns else 'region' if 'region' in df.columns else None
            result_df['region'] = df[region_col] if region_col else None
            
            # year and month
            year_col = 'Year' if 'Year' in df.columns else 'year' if 'year' in df.columns else None
            result_df['year'] = df[year_col] if year_col else None
            result_df['month'] = None  # UNODC data is typically annual
            
            # crime_type
            result_df['crime_type'] = 'intentional homicide'
            
            # weapon_class
            result_df['weapon_class'] = 'unknown'
            
            # location_type
            result_df['location_type'] = 'unknown'
            
            # lat/lon
            result_df['latitude'] = None
            result_df['longitude'] = None
            
            # text_description
            country_val = result_df['country'].astype(str)
            year_val = result_df['year'].fillna('').astype(str)
            result_df['text_description'] = 'intentional homicide in ' + country_val + ' ' + year_val
            result_df['text_description'] = result_df['text_description'].apply(clean_text)
            
            # source info
            result_df['source_dataset'] = 'unodc'
            result_df['source_file'] = homicide_path.name
            
            result_df = create_canonical_dataframe(result_df, 'unodc', homicide_path.name)
            all_dfs.append(result_df)
            print(f"    Processed {len(result_df):,} homicide rows")
            
        except Exception as e:
            print(f"    ERROR loading UNODC homicides: {e}")
    
    # Load violence data
    if violence_path.exists():
        try:
            print(f"  Loading violence/sexual crimes from {violence_path.name}...")
            # UNODC data has 2 header rows, skip them
            df = pd.read_csv(violence_path, skiprows=2, low_memory=False)
            print(f"    Loaded {len(df):,} rows")
            
            result_df = pd.DataFrame()
            
            # case_id
            result_df['case_id'] = 'unodc_violence_' + df.index.astype(str)
            
            # country and region
            result_df['country'] = df.get('Country', df.get('country', 'unknown')).fillna('unknown')
            result_df['region'] = df.get('Region', df.get('region', None))
            
            # year and month
            result_df['year'] = df.get('Year', df.get('year', None))
            result_df['month'] = None
            
            # crime_type
            crime_col = None
            for col in ['Indicator', 'indicator', 'Crime Type', 'Offence']:
                if col in df.columns:
                    crime_col = col
                    break
            
            result_df['crime_type'] = df[crime_col].apply(clean_text) if crime_col else 'violent crime'
            
            # weapon_class
            result_df['weapon_class'] = 'unknown'
            
            # location_type
            result_df['location_type'] = 'unknown'
            
            # lat/lon
            result_df['latitude'] = None
            result_df['longitude'] = None
            
            # text_description
            country_series = df.get('Country', df.get('country', pd.Series(['unknown'] * len(df))))
            year_series = df.get('Year', df.get('year', pd.Series([''] * len(df))))
            if crime_col:
                crime_series = df[crime_col].fillna('violent crime').astype(str)
            else:
                crime_series = pd.Series(['violent crime'] * len(df))
            result_df['text_description'] = crime_series + ' in ' + country_series.fillna('unknown').astype(str) + ' ' + year_series.fillna('').astype(str)
            result_df['text_description'] = result_df['text_description'].apply(clean_text)
            
            # source info
            result_df['source_dataset'] = 'unodc'
            result_df['source_file'] = violence_path.name
            
            result_df = create_canonical_dataframe(result_df, 'unodc', violence_path.name)
            all_dfs.append(result_df)
            print(f"    Processed {len(result_df):,} violence rows")
            
        except Exception as e:
            print(f"    ERROR loading UNODC violence: {e}")
    
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined = combined.drop_duplicates()
        print(f"  Total UNODC records: {len(combined):,}")
        return combined
    else:
        print(f"  No data loaded from UNODC datasets")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)


def load_us_kaggle(path):
    """
    Load and normalize US crime dataset from Kaggle.
    """
    print(f"Loading US Kaggle dataset from {path}...")
    
    if not path.exists():
        print(f"  WARNING: File not found: {path}")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    
    try:
        df = pd.read_csv(path, low_memory=False)
        print(f"  Loaded {len(df):,} rows")
        
        result_df = pd.DataFrame()
        
        # case_id
        if 'ID' in df.columns or 'id' in df.columns:
            id_col = 'ID' if 'ID' in df.columns else 'id'
            result_df['case_id'] = 'us_kaggle_' + df[id_col].astype(str)
        else:
            result_df['case_id'] = 'us_kaggle_' + df.index.astype(str)
        
        # country and region
        result_df['country'] = 'USA'
        result_df['region'] = df.get('City', df.get('State', df.get('city', df.get('state', 'usa')))).fillna('usa')
        
        # year and month
        date_col = None
        for col in ['Date', 'date', 'Incident Date', 'incident_date']:
            if col in df.columns:
                date_col = col
                break
        
        if date_col:
            dates = pd.to_datetime(df[date_col], errors='coerce')
            result_df['year'] = dates.dt.year
            result_df['month'] = dates.dt.month
        else:
            result_df['year'] = df.get('Year', df.get('year', None))
            result_df['month'] = df.get('Month', df.get('month', None))
        
        # crime_type
        crime_col = None
        for col in ['Crime Type', 'crime_type', 'Offense', 'offense', 'Category']:
            if col in df.columns:
                crime_col = col
                break
        
        result_df['crime_type'] = df[crime_col].apply(clean_text) if crime_col else None
        
        # weapon_class
        weapon_col = None
        for col in ['Weapon', 'weapon', 'Weapon Used', 'weapon_used']:
            if col in df.columns:
                weapon_col = col
                break
        
        if weapon_col:
            result_df['weapon_class'] = df[weapon_col].apply(map_weapon_class)
        elif crime_col:
            result_df['weapon_class'] = df[crime_col].apply(map_weapon_class)
        else:
            result_df['weapon_class'] = 'unknown'
        
        # location_type
        location_col = None
        for col in ['Location', 'location', 'Location Type', 'location_type', 'Premises']:
            if col in df.columns:
                location_col = col
                break
        
        if location_col:
            result_df['location_type'] = df[location_col].apply(map_location_type)
        else:
            result_df['location_type'] = 'unknown'
        
        # lat/lon
        result_df['latitude'] = df.get('Latitude', df.get('latitude', df.get('Lat', None)))
        result_df['longitude'] = df.get('Longitude', df.get('longitude', df.get('Long', None)))
        
        # text_description
        desc_parts = []
        for col in ['Crime Type', 'crime_type', 'Description', 'description', 
                    'Location', 'location', 'City', 'city']:
            if col in df.columns:
                desc_parts.append(df[col].fillna(''))
        
        if desc_parts:
            result_df['text_description'] = desc_parts[0]
            for part in desc_parts[1:]:
                result_df['text_description'] = result_df['text_description'] + ' ' + part
            result_df['text_description'] = result_df['text_description'].apply(clean_text)
        else:
            result_df['text_description'] = 'crime in usa'
        
        # source info
        result_df['source_dataset'] = 'us_kaggle'
        result_df['source_file'] = path.name
        
        result_df = create_canonical_dataframe(result_df, 'us_kaggle', path.name)
        result_df = result_df.drop_duplicates()
        
        print(f"  Processed {len(result_df):,} rows from US Kaggle dataset")
        return result_df
        
    except Exception as e:
        print(f"  ERROR loading US Kaggle dataset: {e}")
        return pd.DataFrame(columns=CANONICAL_COLUMNS)


# ============================================================================
# MAIN PROCESSING
# ============================================================================

def print_summary_stats(df):
    """
    Print summary statistics about the processed dataset.
    """
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    print(f"\nTotal rows: {len(df):,}")
    
    print("\nRows per country:")
    country_counts = df['country'].value_counts()
    for country, count in country_counts.items():
        print(f"  {country}: {count:,}")
    
    print("\nRows per source dataset:")
    source_counts = df['source_dataset'].value_counts()
    for source, count in source_counts.items():
        print(f"  {source}: {count:,}")
    
    print("\nMissingness per column:")
    for col in CANONICAL_COLUMNS:
        missing = df[col].isna().sum()
        missing_pct = (missing / len(df)) * 100
        print(f"  {col}: {missing:,} ({missing_pct:.1f}%)")
    
    print("\nYear range:")
    year_min = df['year'].min()
    year_max = df['year'].max()
    print(f"  {year_min} - {year_max}")
    
    print("\nWeapon class distribution:")
    weapon_counts = df['weapon_class'].value_counts()
    for weapon, count in weapon_counts.head(10).items():
        print(f"  {weapon}: {count:,}")
    
    print("\nLocation type distribution:")
    location_counts = df['location_type'].value_counts()
    for location, count in location_counts.items():
        print(f"  {location}: {count:,}")
    
    print("\n" + "="*80)


def main():
    """
    Main execution function.
    """
    print("\n" + "="*80)
    print("CRIME DATA INGESTION AND NORMALIZATION")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Create output directory
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load all datasets
    all_datasets = []
    
    # 1. Chicago
    chicago_df = load_chicago_homicide(CHICAGO_PATH)
    if len(chicago_df) > 0:
        all_datasets.append(chicago_df)
    
    # 2. UK Police
    uk_df = load_uk_police(UK_ROOT)
    if len(uk_df) > 0:
        all_datasets.append(uk_df)
    
    # 3. Toronto
    toronto_df = load_toronto(TORONTO_HOMICIDE_PATH, TORONTO_MAJOR_CRIME_PATH, TORONTO_SHOOTING_PATH)
    if len(toronto_df) > 0:
        all_datasets.append(toronto_df)
    
    # 4. NSW
    nsw_df = load_nsw(NSW_PATH)
    if len(nsw_df) > 0:
        all_datasets.append(nsw_df)
    
    # 5. UNODC
    unodc_df = load_unodc(UNODC_HOMICIDE_PATH, UNODC_VIOLENCE_PATH)
    if len(unodc_df) > 0:
        all_datasets.append(unodc_df)
    
    # 6. US Kaggle
    us_df = load_us_kaggle(US_KAGGLE_PATH)
    if len(us_df) > 0:
        all_datasets.append(us_df)
    
    # Combine all datasets
    print("\n" + "="*80)
    print("COMBINING ALL DATASETS")
    print("="*80)
    
    if not all_datasets:
        print("ERROR: No datasets were loaded successfully!")
        return
    
    print(f"Combining {len(all_datasets)} datasets...")
    master_df = pd.concat(all_datasets, ignore_index=True)
    
    # Ensure canonical column order
    master_df = master_df[CANONICAL_COLUMNS]
    
    # Final deduplication
    print(f"Rows before deduplication: {len(master_df):,}")
    master_df = master_df.drop_duplicates(subset=['case_id'])
    print(f"Rows after deduplication: {len(master_df):,}")
    
    # Print summary statistics
    print_summary_stats(master_df)
    
    # Save outputs
    print("\n" + "="*80)
    print("SAVING OUTPUT FILES")
    print("="*80)
    
    print(f"Saving Parquet: {OUTPUT_PARQUET}")
    master_df.to_parquet(OUTPUT_PARQUET, index=False, engine='pyarrow')
    print(f"  Saved {len(master_df):,} rows")
    
    print(f"Saving CSV: {OUTPUT_CSV}")
    master_df.to_csv(OUTPUT_CSV, index=False)
    print(f"  Saved {len(master_df):,} rows")
    
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    print("PROCESSING COMPLETE!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
