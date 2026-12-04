"""
ISM2411 Capstone — Finance Analysis
Author: Parnian Rezapour
Date: [Submission Date]

Business Questions:
1. Does the lender’s higher pricing for borrowers with lower credit scores actually offset their higher default risk and losses?
2. Which industries create the greatest credit risk, and is that risk driven more by how often borrowers default or by how much is lost when they do?
3. How concentrated are the lender’s default losses in its largest loan exposures?

AI Disclosure: [To be finalized before submission]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ── 1. LOAD  ─────────────────────────────

DATA_FILE = "data/capstone_finance.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nLast five rows:")
print(df.tail())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types and non-null counts:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nNumeric summary:")
print(df.describe())

print("\nExact duplicate rows:")
print(df.duplicated().sum())

print("\nIndustry values:")
print(df["Industry"].value_counts(dropna=False))

print("\nRegion values:")
print(df["Region"].value_counts(dropna=False))

print("\nLoan status values:")
print(df["Loan Status"].value_counts(dropna=False))

print("\nApplication date issues:")
parsed_dates = pd.to_datetime(
df["Application Date"],
errors="coerce",
format="mixed"
)
print(
df.loc[
df["Application Date"].notna() & parsed_dates.isna(),
"Application Date"
].value_counts()
)

print("\nEmployees equal to 9999:")
print((df["Employees"] == 9999).sum())

print("\nEmployees equal to 0:")
print((df["Employees"] == 0).sum())

print("\nDuplicate Loan IDs:")
print(df["Loan ID"].duplicated().sum())

print("\nIndustry after only cleaning spaces and capitalization:")
industry_check = df["Industry"].str.strip().str.title()
print(industry_check.value_counts())

# Raw Data Quality Observations:
# - The dataset has 5,000 rows and 11 columns.
# - Application Date has 30 missing values and 20 additional invalid date entries.
# - Loan Amount and Profit are stored as text because they contain dollar signs and commas.
# - Region has 128 missing values.
# - Credit Score has 91 missing values.
# - Industry contains inconsistent capitalization/spacing and two remaining misspellings:
# "Resturants" and "Constrction".
# - There are 40 exact duplicate rows.
# - Employees contains three values of 9999, which are inconsistent with the rest of the data.
# - Employees also contains 24 zero values; these are unusual but are not assumed to be errors.
# - Negative Profit values occur on Default loans, so they appear meaningful and should not
# be removed simply because they are negative.

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every cleaning decision with a comment explaining why.

# Standardize column names so they are consistent and easier to reference.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Convert loan_amount from currency text to numeric values so it can be used in calculations.
df["loan_amount"] = (
df["loan_amount"]
.str.replace("$", "", regex=False)
.str.replace(",", "", regex=False)
.astype(float)
)

# Convert profit from currency text to numeric values.
# Negative profit is kept because it represents money lost on defaulted loans.
df["profit"] = (
df["profit"]
.str.replace("$", "", regex=False)
.str.replace(",", "", regex=False)
.astype(float)
)

# Convert application_date to datetime.
# Invalid entries become NaT so they are identified as unusable dates instead of being treated as valid values.
df["application_date"] = pd.to_datetime(
df["application_date"],
errors="coerce",
format="mixed"
)

print("\nColumns after standardizing:")
print(df.columns.tolist())

print("\nData types after initial conversions:")
df.info()

print("\nMissing values after date conversion:")
print(df.isnull().sum())

# Standardize industry spacing and capitalization so the same industry is not split into separate categories.
df["industry"] = df["industry"].str.strip().str.title()

# Correct the two remaining misspellings found during inspection so they are grouped with the intended industries.
df["industry"] = df["industry"].replace(
{
"Resturants": "Restaurants",
"Constrction": "Construction"
}
)

print("\nIndustry values after cleaning:")
print(df["industry"].value_counts())


# Remove exact duplicate rows so the same loan is not counted twice.
rows_before_duplicates = len(df)

df = df.drop_duplicates().copy()

print("\nExact duplicate rows removed:")
print(rows_before_duplicates - len(df))

print("\nShape after removing duplicates:")
print(df.shape)

print("\nMissing values after removing duplicates:")
print(df.isnull().sum())

print("\nEmployees equal to 9999 after removing duplicates:")
print((df["employees"] == 9999).sum())

# ── INSPECT REMAINING DATA QUALITY ISSUES ─────────────────────

print("\nRows with missing region:")
print(df[df["region"].isna()][
["loan_id", "industry", "loan_amount", "loan_status", "profit"]
].head(10))

print("\nCredit score summary:")
print(df["credit_score"].describe())

print("\nRows with missing credit score:")
print(df[df["credit_score"].isna()][
["loan_id", "loan_amount", "interest_rate", "loan_status", "profit"]
].head(10))

print("\nRows where employees equals 9999:")
print(df[df["employees"] == 9999][
["loan_id", "industry", "region", "employees", "loan_amount", "loan_status"]
])

# Keep loans with unusable application dates as NaT.
# Reason: application_date is not needed for the approved business questions,
# and the remaining loan information is still valid and useful.
unusable_date_count = df["application_date"].isna().sum()

print("\nUnusable application dates retained:")
print(unusable_date_count)

# Keep loans with missing region, but label them "Unknown" instead of inventing a geographic location.
df["region"] = df["region"].fillna("Unknown")

# Track which credit scores were originally missing before filling them.
# These loans are preserved, but imputed scores will not be treated as
# observed credit scores when answering Business Question 1.
df["credit_score_imputed"] = df["credit_score"].isna()

# Fill missing credit scores with the median of the observed scores.
# This preserves the loans while using a central value that is less sensitive to extreme scores.
credit_score_median = df["credit_score"].median()
df["credit_score"] = df["credit_score"].fillna(credit_score_median)

# Remove rows where employees equals 9999 because inspection identified it as an impossible employee-count value.
# Zero employees is retained because it was not identified as an impossible value.
df = df[df["employees"] != 9999]

print("\nShape after remaining cleaning:")
print(df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nEmployees equal to 9999 after cleaning:")
print((df["employees"] == 9999).sum())

print("\nCredit score median used:")
print(credit_score_median)
print("\nCredit score imputation counts:")
print(df["credit_score_imputed"].value_counts())

print("\nRemaining duplicate Loan IDs:")
print(df["loan_id"].duplicated().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Identify defaulted loans using 1 for Default and 0 for all other statuses.
# This allows default frequency to be calculated using counts and averages.
df["default_flag"] = (df["loan_status"] == "Default").astype(int)

# Record negative profit on defaulted loans as a positive dollar loss.
# Non-defaulted loans are assigned zero default loss.
df["default_loss"] = 0.0

df.loc[
(df["loan_status"] == "Default") & (df["profit"] < 0),
"default_loss"
] = -df["profit"]

# Inspect the derived columns before using them in the analysis.
print("\nDerived columns preview:")
print(df[["loan_status", "profit", "default_flag", "default_loss"]].head(10))

print("\nDefault flag counts:")
print(df["default_flag"].value_counts())

print("\nTotal default losses:")
print(df["default_loss"].sum())

print("\nShape after creating derived columns:")
print(df.shape)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────

# Summarize the main financial characteristics of the cleaned portfolio.
print("\nDescriptive statistics for the cleaned portfolio:")
print(df[["loan_amount", "interest_rate", "term_months", "profit"]].describe().round(2))

# Summarize observed credit scores without including imputed values.
print("\nObserved credit score summary:")
print(df.loc[df["credit_score_imputed"] == False, "credit_score"].describe().round(2))

# Examine the distribution of loan statuses after cleaning.
print("\nLoan status distribution:")
print(df["loan_status"].value_counts())

# Calculate portfolio-level benchmarks for the business questions.
total_loans = len(df)
total_loan_amount = df["loan_amount"].sum()
total_profit = df["profit"].sum()
overall_default_rate = df["default_flag"].mean() * 100
total_default_loss = df["default_loss"].sum()

print("\nPortfolio summary:")
print(f"Total loans: {total_loans:,}")
print(f"Total loan amount: ${total_loan_amount:,.2f}")
print(f"Total reported profit: ${total_profit:,.2f}")
print(f"Observed default rate: {overall_default_rate:.2f}%")
print(f"Total default losses: ${total_default_loss:,.2f}")
