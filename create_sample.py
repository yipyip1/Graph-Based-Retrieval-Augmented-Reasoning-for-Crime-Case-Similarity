
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================

# Random seed for reproducibility
SEED = 42
np.random.seed(SEED)

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# Input file
INPUT_PARQUET = PROCESSED_DIR / "crimes_master.parquet"

# Output files
OUTPUT_PARQUET = PROCESSED_DIR / "crimes_sample.parquet"
OUTPUT_CSV = PROCESSED_DIR / "crimes_sample.csv"

# Canonical columns to keep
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

# Sampling caps per country (45% UK, 45% USA, 10% other = 50,000 total)
COUNTRY_CAPS = {
    'UK': 22500,
    'USA': 22500,
}

# Cap for all other countries combined
OTHER_COUNTRIES_CAP = 5000

# Target total: 50,000 rows
TARGET_TOTAL = sum(COUNTRY_CAPS.values()) + OTHER_COUNTRIES_CAP

# Weapon class priorities (to focus on firearms but keep diversity)
WEAPON_CLASS_WEIGHTS = {
    'firearm': 3.0,      # 3x more likely to sample firearms
    'sharp': 1.0,        # Normal sampling
    'blunt': 1.0,        # Normal sampling
    'strangulation': 1.0,# Normal sampling
    'other': 1.0,        # Normal sampling
    'unknown': 1.0,      # Normal sampling
}

# Progress reporting interval (row groups)
PROGRESS_INTERVAL = 100


# ============================================================================
# RESERVOIR SAMPLING CLASS
# ============================================================================

class ReservoirSampler:
    
    def __init__(self, capacity, seed=42, weapon_weights=None):
        self.capacity = capacity
        self.reservoir = []
        self.seen_count = 0
        self.rng = np.random.RandomState(seed)
        self.weapon_weights = weapon_weights or {}
    
    def add_batch(self, df):
        """
        Add a batch of rows to the reservoir with weapon class weighting.
        
        Args:
            df: pandas DataFrame with rows to potentially add
        """
        if len(df) == 0:
            return
        
        for idx, row in df.iterrows():
            # Get weapon class weight (default to 1.0 if not specified)
            weapon_class = row.get('weapon_class', 'unknown')
            weight = self.weapon_weights.get(weapon_class, 1.0)
            
            # Apply weight by considering this row multiple times based on weight
            # For weight=3.0, we consider it 3 times, increasing its chance
            num_considerations = int(weight)
            if self.rng.random() < (weight - num_considerations):
                num_considerations += 1
            
            for _ in range(num_considerations):
                self.seen_count += 1
                
                if len(self.reservoir) < self.capacity:
                    # Reservoir not full, add item
                    self.reservoir.append(row)
                else:
                    # Reservoir full, randomly decide whether to replace
                    j = self.rng.randint(0, self.seen_count)
                    if j < self.capacity:
                        self.reservoir[j] = row
    
    def get_sample(self):
        """
        Get the current reservoir sample as a DataFrame.
        
        Returns:
            pandas DataFrame with sampled rows
        """
        if not self.reservoir:
            return pd.DataFrame(columns=CANONICAL_COLUMNS)
        
        # Convert list of Series to DataFrame
        return pd.DataFrame(self.reservoir)
    
    def size(self):
        """Return current reservoir size."""
        return len(self.reservoir)
    
    def seen(self):
        """Return total number of items seen."""
        return self.seen_count


class StratifiedReservoirSampler:
    
    def __init__(self, country_caps, other_cap, seed=42, weapon_weights=None):
        self.country_caps = country_caps
        self.other_cap = other_cap
        self.seed = seed
        self.weapon_weights = weapon_weights or {}
        
        # Create reservoir for each major country with weapon weights
        self.major_samplers = {
            country: ReservoirSampler(cap, seed=seed + hash(country) % 10000, 
                                     weapon_weights=self.weapon_weights)
            for country, cap in country_caps.items()
        }
        
        # Create reservoir for other countries with weapon weights
        self.other_sampler = ReservoirSampler(other_cap, seed=seed + 9999,
                                             weapon_weights=self.weapon_weights)
        
        # Track statistics
        self.stats = {
            'total_rows_seen': 0,
            'rows_per_country': {},
        }
    
    def add_batch(self, df):
        """
        Add a batch of rows, routing to appropriate reservoirs.
        
        Args:
            df: pandas DataFrame with 'country' column
        """
        if len(df) == 0:
            return
        
        self.stats['total_rows_seen'] += len(df)
        
        # Group by country
        for country, group in df.groupby('country'):
            # Track statistics
            if country not in self.stats['rows_per_country']:
                self.stats['rows_per_country'][country] = 0
            self.stats['rows_per_country'][country] += len(group)
            
            # Route to appropriate sampler
            if country in self.major_samplers:
                self.major_samplers[country].add_batch(group)
            else:
                self.other_sampler.add_batch(group)
    
    def get_combined_sample(self):
        """
        Get all reservoir samples combined into one DataFrame.
        
        Returns:
            pandas DataFrame with all sampled rows
        """
        samples = []
        
        # Get major country samples
        for country, sampler in self.major_samplers.items():
            sample = sampler.get_sample()
            if len(sample) > 0:
                samples.append(sample)
        
        # Get other countries sample
        other_sample = self.other_sampler.get_sample()
        if len(other_sample) > 0:
            samples.append(other_sample)
        
        if not samples:
            return pd.DataFrame(columns=CANONICAL_COLUMNS)
        
        # Combine all samples
        combined = pd.concat(samples, ignore_index=True)
        return combined
    
    def print_stats(self):
        """Print sampling statistics."""
        print("\nSampling Statistics:")
        print(f"  Total rows processed: {self.stats['total_rows_seen']:,}")
        
        print("\n  Rows seen per major country:")
        for country in self.country_caps.keys():
            if country in self.stats['rows_per_country']:
                seen = self.stats['rows_per_country'][country]
                sampled = self.major_samplers[country].size()
                print(f"    {country}: {seen:,} rows seen, {sampled:,} sampled")
        
        print("\n  Other countries:")
        other_count = sum(
            count for country, count in self.stats['rows_per_country'].items()
            if country not in self.country_caps
        )
        other_sampled = self.other_sampler.size()
        print(f"    Total: {other_count:,} rows seen, {other_sampled:,} sampled")


# ============================================================================
# MAIN SAMPLING FUNCTION
# ============================================================================

def sample_parquet_file(input_path, output_parquet, output_csv):
    print(f"\nSampling from {input_path.name}")
    print(f"Target: {TARGET_TOTAL:,} rows (Caps: {COUNTRY_CAPS}, Other: {OTHER_COUNTRIES_CAP:,})")
    print(f"Weapon weights: {WEAPON_CLASS_WEIGHTS}, Seed: {SEED}\n")
    
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return
    
    sampler = StratifiedReservoirSampler(COUNTRY_CAPS, OTHER_COUNTRIES_CAP, 
                                        seed=SEED, weapon_weights=WEAPON_CLASS_WEIGHTS)
    
    print("Processing parquet file...")
    parquet_file = pq.ParquetFile(input_path)
    total_row_groups = parquet_file.num_row_groups
    
    for i in range(total_row_groups):
        table = parquet_file.read_row_group(i)
        df = table.to_pandas()
        
        available_cols = [col for col in CANONICAL_COLUMNS if col in df.columns]
        df = df[available_cols]
        
        sampler.add_batch(df)
        
        if (i + 1) % PROGRESS_INTERVAL == 0 or i == total_row_groups - 1:
            print(f"Processed {i + 1} / {total_row_groups} row groups")
    
    sampler.print_stats()
    
    sample_df = sampler.get_combined_sample()
    print(f"\nCombined sample: {len(sample_df):,} rows")
    
    print("Removing duplicates...")
    initial_size = len(sample_df)
    sample_df = sample_df.drop_duplicates(subset=['case_id'])
    print(f"Removed {initial_size - len(sample_df):,} duplicates, final: {len(sample_df):,} rows")
    
    final_cols = [col for col in CANONICAL_COLUMNS if col in sample_df.columns]
    sample_df = sample_df[final_cols]
    
    print_summary_stats(sample_df)
    
    print("\nSaving outputs...")
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    
    sample_df.to_parquet(output_parquet, index=False, engine='pyarrow')
    sample_df.to_csv(output_csv, index=False)
    print(f"Saved {len(sample_df):,} rows to {output_parquet.name}\n")


def print_summary_stats(df):
    """
    Print summary statistics about the sampled dataset.
    
    Args:
        df: pandas DataFrame with sampled data
    """
    print("\n" + "="*80)
    print("SAMPLE SUMMARY STATISTICS")
    print("="*80)
    
    print(f"\nTotal rows in sample: {len(df):,}")
    
    # Rows per country (top 20)
    print("\nRows per country (top 20):")
    country_counts = df['country'].value_counts().head(20)
    for country, count in country_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {country}: {count:,} ({pct:.1f}%)")
    
    if len(df['country'].value_counts()) > 20:
        remaining = len(df['country'].value_counts()) - 20
        remaining_count = df['country'].value_counts()[20:].sum()
        pct = (remaining_count / len(df)) * 100
        print(f"  ... and {remaining} more countries: {remaining_count:,} ({pct:.1f}%)")
    
    # Year range
    if 'year' in df.columns:
        print("\nYear range:")
        year_min = df['year'].min()
        year_max = df['year'].max()
        print(f"  {year_min} - {year_max}")
    
    # Crime type distribution (top 10)
    if 'crime_type' in df.columns:
        print("\nTop 10 crime types:")
        crime_counts = df['crime_type'].value_counts().head(10)
        for crime, count in crime_counts.items():
            pct = (count / len(df)) * 100
            print(f"  {crime}: {count:,} ({pct:.1f}%)")
    
    # Weapon class distribution
    if 'weapon_class' in df.columns:
        print("\nWeapon class distribution:")
        weapon_counts = df['weapon_class'].value_counts()
        for weapon, count in weapon_counts.items():
            pct = (count / len(df)) * 100
            print(f"  {weapon}: {count:,} ({pct:.1f}%)")
    
    # Location type distribution
    if 'location_type' in df.columns:
        print("\nLocation type distribution:")
        location_counts = df['location_type'].value_counts()
        for location, count in location_counts.items():
            pct = (count / len(df)) * 100
            print(f"  {location}: {count:,} ({pct:.1f}%)")
    
    # Missingness per column
    print("\nMissingness per column:")
    for col in df.columns:
        missing = df[col].isna().sum()
        missing_pct = (missing / len(df)) * 100
        print(f"  {col}: {missing:,} ({missing_pct:.1f}%)")
    
    # Source dataset distribution
    if 'source_dataset' in df.columns:
        print("\nRows per source dataset:")
        source_counts = df['source_dataset'].value_counts()
        for source, count in source_counts.items():
            pct = (count / len(df)) * 100
            print(f"  {source}: {count:,} ({pct:.1f}%)")
    
    print("\n" + "="*80)


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """
    Main execution function.
    """
    sample_parquet_file(INPUT_PARQUET, OUTPUT_PARQUET, OUTPUT_CSV)


if __name__ == "__main__":
    main()
