import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy import stats   # optional: for significance tests

# 1. Load data
data = pd.read_csv('data/coupons.csv')
print("Initial rows:\n", data.head(), "\n")
print("Columns:", list(data.columns))

# 2. Quick investigation for missing/problematic data
print("\n=== Info ===")
print(data.info())
print("\n=== Basic stats (numeric) ===")
print(data.describe(include='all'))
print("\n=== Null counts ===")
print(data.isnull().sum())

# 3. Decide what to do with missing data
# Drop rows with missing Y or coupon, consider imputing others
critical_cols = ['Y', 'coupon']
print("\nMissing in critical cols:\n", data[critical_cols].isnull().sum())

# Option 1: Drop rows with missing Y or coupon
data_clean = data.dropna(subset=critical_cols).copy()


# Remove exact duplicate rows
before = len(data_clean)
data_clean = data_clean.drop_duplicates()
after = len(data_clean)
print(f"\nDropped {before-after} exact duplicate rows. Remaining rows: {len(data_clean)}")

# Confirm no NA in Y or coupon
print("\nNull counts after cleaning (critical cols):\n", data_clean[critical_cols].isnull().sum())

# 4. Proportion of total observations that accepted coupon
print("\n=== Acceptance proportion (overall) ===")
print(data_clean['Y'].value_counts(normalize=True))

# 5. Bar plot of coupon types
plt.figure(figsize=(10,6))
coupon_counts = data_clean['coupon'].value_counts()
plt.bar(coupon_counts.index, coupon_counts.values)
plt.title('Distribution of Coupon Types')
plt.xlabel('Coupon Type')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 6. Histogram of temperature (if present)
if 'temperature' in data_clean.columns:
    plt.figure(figsize=(10,6))
    plt.hist(data_clean['temperature'].dropna(), bins=20, density=False)
    plt.title('Distribution of Temperature')
    plt.xlabel('Temperature')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()
else:
    print("No 'temperature' column found.")

# ---------------------
# Investigating the "Bar" coupons
# ---------------------

# 1. Create new DataFrame for bar coupons (use copy to avoid SettingWithCopy)
bar_coupons = data_clean[data_clean['coupon'] == 'Bar'].copy()
print("\nBar coupons: n =", len(bar_coupons))
print(bar_coupons.head())

# 2. Proportion of bar coupons accepted
print("\nAcceptance proportion for Bar coupons:")
print(bar_coupons['Y'].value_counts(normalize=True))

# 3. Acceptance rate by frequent_bar_visitor (<=3 vs >3)
bar_coupons = data_clean[data_clean["coupon"] == "Bar"].copy()
print("\nBar acceptance rate:")
print(bar_coupons["Y"].value_counts(normalize=True))

# Convert bar frequency to numeric
def safe_to_num(val):
    try:
        return float(val)
    except:
        return np.nan
bar_coupons["bar_freq"] = bar_coupons["Bar"].apply(safe_to_num)

bar_coupons.loc[:, 'frequent_bar_visitor'] = np.where(bar_coupons['Bar'].isin(['never', 'less1', '1~3']), '3 or fewer', 'more than 3')
acceptance_rate = (bar_coupons
                   .groupby('frequent_bar_visitor')['Y']
                   .value_counts(normalize=True)
                   .unstack(fill_value=0))
print("\nAcceptance rate by frequent_bar_visitor:")
print(acceptance_rate)

# 4. Over 25 and go to bar more than once a month vs others
# Convert age to numeric
def safe_age(val):
    try:
        return int(val)
    except:
        return np.nan
bar_coupons["age_num"] = bar_coupons["age"].apply(safe_age)
bar_coupons["over_25_and_frequent"] = np.where((bar_coupons["age_num"] > 25) & (bar_coupons["bar_freq"] > 1),
                                               "Over 25 & >1 bar", "Others")
print("\nAcceptance by age & frequency:")
print(bar_coupons.groupby("over_25_and_frequent")["Y"].value_counts(normalize=True).unstack())

# 5. More than once a month & passengers not a kid & occupation not Farming/Fishing/Forestry
bar_coupons["non_kid_non_farmers"] = np.where(
    (bar_coupons["passanger"] != "Kid(s)") &
    (bar_coupons["occupation"] != "Farming, Fishing, or Forestry") &
    (bar_coupons["bar_freq"] > 1),
    "Non-kid & Non-farmers & >1 bar", "Others"
)
print("\nAcceptance by passenger & occupation:")
print(bar_coupons.groupby("non_kid_non_farmers")["Y"].value_counts(normalize=True).unstack())

'''6. Compare the acceptance rates between those drivers who:

- go to bars more than once a month, had passengers that were not a kid, and were not widowed *OR*
- go to bars more than once a month and are under the age of 30 *OR*
- go to cheap restaurants more than 4 times a month and income is less than 50K.'''
# A. Prepare additional columns needed for the filtering
# Helper for converting string frequency categories to numerical values
def freq_to_num(val):
    if pd.isna(val):
        return np.nan
    elif val == 'never':
        return 0
    elif val == 'less1':
        return 0.5 # Representing less than one per month
    elif val == '1~3':
        return 2 # Midpoint of 1-3
    elif val == '4~8':
        return 6 # Midpoint of 4-8
    elif val == 'gt8':
        return 9 # Representing greater than 8
    else:
        return np.nan

# Helper for converting income strings to numerical values
def income_to_num(val):
    if pd.isna(val):
        return np.nan
    val = str(val).replace('$', '').replace(',', '')
    if '-' in val:
        parts = val.split('-')
        return (int(parts[0]) + int(parts[1])) / 2
    elif 'Less than' in val:
        return 12500 # Midpoint for "Less than 25K"
    elif '100000' in val:
        return 125000 # Midpoint for "100000 or More"
    else:
        return np.nan

# Create new numerical columns on a fresh copy of the clean data
temp_df = data_clean.copy()
temp_df['bar_freq'] = temp_df['Bar'].apply(freq_to_num)
temp_df['age_num'] = temp_df['age'].apply(lambda x: int(x) if x.isdigit() else np.nan)
temp_df['restaurant_cheap_freq'] = temp_df['RestaurantLessThan20'].apply(freq_to_num)
temp_df['income_num'] = temp_df['income'].apply(income_to_num)

# B. Define boolean masks for each of the three conditions
group1 = (
    (temp_df['bar_freq'] > 1) &
    (temp_df['passanger'] != 'Kid(s)') &
    (temp_df['maritalStatus'] != 'Widowed')
)

group2 = (
    (temp_df['bar_freq'] > 1) &
    (temp_df['age_num'] < 30)
)

group3 = (
    (temp_df['restaurant_cheap_freq'] > 4) &
    (temp_df['income_num'] < 50000)
)

def print_acceptance_rate(mask, name):
    df_filtered = temp_df[mask]
    if not df_filtered.empty:
        acceptance_rate = df_filtered['Y'].value_counts(normalize=True).get(1, 0)
        print(f"Acceptance rate for '{name}': {acceptance_rate:.2%}")
    else:
        print(f"No data for '{name}' group.")

print("\n=== Individual mask acceptance rates ===")
print_acceptance_rate(group1, 'Group 1')
print_acceptance_rate(group2, 'Group 2')
print_acceptance_rate(group3, 'Group 3')

# Save cleaned bar_coupons for later use
bar_coupons.to_csv('data/bar_coupons_clean.csv', index=False)
data_clean.to_csv('data/coupons_clean.csv', index=False)