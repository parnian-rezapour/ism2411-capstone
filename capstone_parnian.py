"""
ISM2411 Capstone — Finance Analysis
Author: Parnian Rezapour
Date: December 6, 2026

Business Questions:
1. Does the lender’s higher pricing for borrowers with lower credit scores actually offset their higher default risk and losses?
2. Which industries create the greatest credit risk, and is that risk driven more by how often borrowers default or by how much is lost when they do?
3. How concentrated are the lender’s default losses in its largest loan exposures?

AI Disclosure: ChatGPT was used for assistance with pandas and
Matplotlib syntax and calculation verification. I also
used it interactively, asking it to pose questions about what I
wanted to explore in the dataset and to review my reasoning
throughout the analysis.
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

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Does the lender's higher pricing for borrowers with lower credit
# scores actually offset their higher default risk and losses?

# Use only loans with observed credit scores so imputed scores
# do not influence comparisons between credit score groups.
q1_df = df[df["credit_score_imputed"] == False].copy()

# Create credit score groups for comparing pricing and loan outcomes.
# These analytical ranges are ordered from lower to higher scores.
q1_df["credit_score_group"] = pd.cut(
q1_df["credit_score"],
bins=[0, 650, 700, 750, float("inf")],
labels=["Below 650", "650-699", "700-749", "750+"],
right=False
)

print("\nBusiness Question 1 - Credit score group counts:")
print(q1_df["credit_score_group"].value_counts().sort_index())

print("\nTotal loans included in Business Question 1:")
print(len(q1_df))

print("\nLoans without a credit score group:")
print(q1_df["credit_score_group"].isna().sum())

# Aggregate pricing, defaults, loan amounts, and reported profit
# for each credit score group.
q1_summary = (
q1_df.groupby("credit_score_group", observed=True)
.agg(
loan_count=("loan_id", "count"),
average_interest_rate=("interest_rate", "mean"),
default_count=("default_flag", "sum"),
total_loan_amount=("loan_amount", "sum"),
total_reported_profit=("profit", "sum"),
total_default_loss=("default_loss", "sum")
)
.reset_index()
)

# Calculate the percentage of loans classified as Default.
q1_summary["observed_default_rate"] = (
q1_summary["default_count"] / q1_summary["loan_count"] * 100
)

# Recover reported profit from non-defaulted loans by adding
# default losses back to total reported profit.
q1_summary["non_default_profit"] = (
q1_summary["total_reported_profit"]
+ q1_summary["total_default_loss"]
)

# Express profits and losses as percentages of total loan amounts
# to make comparisons fair across groups of different sizes.
q1_summary["non_default_profit_pct"] = (
q1_summary["non_default_profit"]
/ q1_summary["total_loan_amount"] * 100
)

q1_summary["default_loss_pct"] = (
q1_summary["total_default_loss"]
/ q1_summary["total_loan_amount"] * 100
)

q1_summary["net_profit_pct"] = (
q1_summary["total_reported_profit"]
/ q1_summary["total_loan_amount"] * 100
)

# Display pricing and default frequency by credit score group.
print("\nQ1 - Pricing and default frequency:")
print(q1_summary[[
"credit_score_group",
"loan_count",
"average_interest_rate",
"default_count",
"observed_default_rate"
]].round(2).to_string(index=False))

# Display profitability and losses relative to loan amounts.
print("\nQ1 - Profit and loss as percentages of loan amounts:")
print(q1_summary[[
"credit_score_group",
"non_default_profit_pct",
"default_loss_pct",
"net_profit_pct"
]].round(2).to_string(index=False))

# Verify that aggregation preserves the Q1 analysis population.
print("\nQ1 - Total loans after aggregation:")
print(q1_summary["loan_count"].sum())

# Visualize pricing, default frequency, and profitability
# across credit score groups using two related bar charts.
groups = q1_summary["credit_score_group"]
x = range(len(groups))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

# Panel 1: Compare interest rates and observed default rates.
ax1.bar(
[i - 0.18 for i in x],
q1_summary["average_interest_rate"],
width=0.36,
label="Average interest rate",
color="#4477AA"
)

ax1.bar(
[i + 0.18 for i in x],
q1_summary["observed_default_rate"],
width=0.36,
label="Observed default rate",
color="#CC6677"
)

ax1.set_title("Pricing and Default Frequency")
ax1.set_xlabel("Credit Score Group")
ax1.set_ylabel("Rate (%)")
ax1.set_xticks(x)
ax1.set_xticklabels(groups)
ax1.legend()

# Panel 2: Compare non-default profit, default losses,
# and net reported profit relative to original loan amounts.
ax2.bar(
[i - 0.25 for i in x],
q1_summary["non_default_profit_pct"],
width=0.25,
label="Non-default profit",
color="#4477AA"
)

ax2.bar(
x,
-q1_summary["default_loss_pct"],
width=0.25,
label="Default losses",
color="#CC6677"
)

net_bars = ax2.bar(
[i + 0.25 for i in x],
q1_summary["net_profit_pct"],
width=0.25,
label="Net reported profit",
color="#555555"
)

ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_title("Profitability After Default Losses")
ax2.set_xlabel("Credit Score Group")
ax2.set_ylabel("Percentage of Original Loan Amount (%)")
ax2.set_xticks(x)
ax2.set_xticklabels(groups)
ax2.bar_label(net_bars, fmt="%.2f%%", padding=3, fontsize=9)
ax2.legend(loc="lower right")

fig.suptitle(
"Credit Risk, Loan Pricing, and Reported Profitability",
fontsize=15,
fontweight="bold"
)

plt.tight_layout()
plt.savefig(
"charts/q1_credit_risk_pricing.png",
dpi=150,
bbox_inches="tight"
)
plt.show()

# Finding:
# Higher interest rates did not offset observed default losses
# for either credit score group below 700. Despite charging an
# average interest rate of 12.88% to borrowers with scores below
# 650, the lender recorded a net loss of 3.30% of original loan
# amounts, compared with a net profit of 1.91% for borrowers
# with scores of 750 or higher, who were charged only 7.19%.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which industries create the greatest credit risk, and is that
# risk driven more by how often borrowers default or by how
# much is lost when they do?

# Aggregate loan counts, defaults, loan amounts, and default
# losses by industry using the entire cleaned portfolio.
q2_summary = (
df.groupby("industry")
.agg(
loan_count=("loan_id", "count"),
default_count=("default_flag", "sum"),
total_loan_amount=("loan_amount", "sum"),
total_default_loss=("default_loss", "sum")
)
.reset_index()
)

# Measure default frequency as a percentage of all loans
# within each industry.
q2_summary["observed_default_rate"] = (
q2_summary["default_count"]
/ q2_summary["loan_count"] * 100
)

# Measure loss severity as the average dollar loss per default.
# Severity is undefined for an industry with no defaults.
q2_summary["average_loss_per_default"] = (
q2_summary["total_default_loss"]
/ q2_summary["default_count"].where(
q2_summary["default_count"] > 0
)
)

# Combine frequency and severity by calculating the average
# default loss across all loans within each industry.
q2_summary["default_loss_per_loan"] = (
q2_summary["total_default_loss"]
/ q2_summary["loan_count"]
)

# Normalize default losses by original loan amounts to account
# for differences in total lending exposure across industries.
q2_summary["default_loss_pct"] = (
q2_summary["total_default_loss"]
/ q2_summary["total_loan_amount"] * 100
)

# Rank industries by observed default loss per loan.
q2_summary = q2_summary.sort_values(
"default_loss_per_loan",
ascending=False
).reset_index(drop=True)

print("\nQ2 - Default frequency by industry:")
print(q2_summary[[
"industry",
"loan_count",
"default_count",
"observed_default_rate"
]].round(2).to_string(index=False))

print("\nQ2 - Loss severity and loss per loan:")
print(q2_summary[[
"industry",
"average_loss_per_default",
"default_loss_per_loan",
"default_loss_pct"
]].round(2).to_string(index=False))

# Reconcile the industry totals with the overall portfolio.
print("\nQ2 - Validation:")
print(f"Total loans: {q2_summary['loan_count'].sum():,}")
print(f"Total defaults: {q2_summary['default_count'].sum():,}")
print(f"Total default losses: ${q2_summary['total_default_loss'].sum():,.2f}")

# Calculate portfolio benchmarks for comparing industry risk.
portfolio_loss_per_default = (
total_default_loss / df["default_flag"].sum()
)

portfolio_loss_per_loan = total_default_loss / total_loans

print("\nQ2 - Portfolio benchmarks:")
print(f"Observed default rate: {overall_default_rate:.2f}%")
print(f"Average loss per default: ${portfolio_loss_per_default:,.2f}")
print(f"Average default loss per loan: ${portfolio_loss_per_loan:,.2f}")

# Visualize the two components of credit risk and their
# combined effect using a consistent industry ranking.
industries = q2_summary["industry"]

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 6),
    sharey=True
)

# Panel 1: Default frequency.
frequency_bars = axes[0].barh(
    industries,
    q2_summary["observed_default_rate"],
    color="#CC6677"
)

axes[0].set_title("Default Frequency")
axes[0].set_xlabel("Observed Default Rate (%)")
axes[0].set_ylabel("Industry")

axes[0].bar_label(
    frequency_bars,
    fmt="%.2f%%",
    padding=3,
    fontsize=9
)

axes[0].set_xlim(
    0, q2_summary["observed_default_rate"].max() * 1.25
)

# Panel 2: Average dollar loss per default.
severity_bars = axes[1].barh(
    industries,
    q2_summary["average_loss_per_default"] / 1000,
    color="#4477AA"
)

axes[1].set_title("Loss Severity")
axes[1].set_xlabel("Average Loss per Default ($ Thousands)")

axes[1].bar_label(
    severity_bars,
    fmt="$%.1fk",
    padding=3,
    fontsize=9
)

axes[1].set_xlim(
    0, q2_summary["average_loss_per_default"].max() / 1000 * 1.25
)

# Panel 3: Combined effect of frequency and severity.
loss_bars = axes[2].barh(
    industries,
    q2_summary["default_loss_per_loan"] / 1000,
    color="#555555"
)

axes[2].set_title("Combined Credit Loss")
axes[2].set_xlabel("Default Loss per Loan ($ Thousands)")

axes[2].bar_label(
    loss_bars,
    fmt="$%.2fk",
    padding=3,
    fontsize=9
)

axes[2].set_xlim(
    0, q2_summary["default_loss_per_loan"].max() / 1000 * 1.25
)

# Keep the same descending risk ranking across all panels.
axes[0].invert_yaxis()

# Add light gridlines to support comparisons.
for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Industry Credit Risk: Default Frequency and Loss Severity",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(
    "charts/q2_industry_credit_risk.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

# Finding:
# Restaurants generated the highest default loss per loan at
# $11,595.04, more than twice the portfolio average of $5,464.70.
# Despite having a slightly lower average loss per default than
# Healthcare, Restaurants generated nearly four times as much
# default loss per loan, primarily due to their substantially
# higher observed default rate of 19.77% versus 5.03%.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# How concentrated are the lender's default losses in its
# largest loan exposures?

# Rank all loans by original loan amount, not by default loss.
# Loan ID provides a consistent ordering when loan amounts tie.
q3_df = df.sort_values(
    ["loan_amount", "loan_id"],
    ascending=[False, True]
).reset_index(drop=True)

# Examine approximately the largest 10% and 20% of loans
# by count. Compare their shares of lending and default losses.
for cutoff in [0.10, 0.20]:

    group_count = round(len(q3_df) * cutoff)
    largest_loans = q3_df.head(group_count)

    loan_share = (
        len(largest_loans) / total_loans * 100
)

    exposure_share = (
        largest_loans["loan_amount"].sum()
        / total_loan_amount * 100
)

    loss_share = (
        largest_loans["default_loss"].sum()
        / total_default_loss * 100
)

    concentration_ratio = loss_share / exposure_share

    print(f"\nQ3 - Largest {cutoff:.0%} of loans:")
    print(f"Number of loans: {group_count:,}")
    print(f"Minimum loan amount: ${largest_loans['loan_amount'].min():,.2f}")
    print(f"Share of portfolio loans: {loan_share:.2f}%")
    print(f"Total loan amount: ${largest_loans['loan_amount'].sum():,.2f}")
    print(f"Share of total loan amounts: {exposure_share:.2f}%")
    print(f"Total default losses: ${largest_loans['default_loss'].sum():,.2f}")
    print(f"Share of total default losses: {loss_share:.2f}%")
    print(f"Loss concentration ratio: {concentration_ratio:.2f}x")

# Verify that sorting preserves the entire cleaned portfolio.
print("\nQ3 - Validation:")
print(f"Total loans: {len(q3_df):,}")
print(f"Total loan amount: ${q3_df['loan_amount'].sum():,.2f}")
print(f"Total default losses: ${q3_df['default_loss'].sum():,.2f}")

# Prepare concentration metrics for the visualization.
# Calculate each share directly from the ranked loan data.
q3_chart_data = []

for cutoff in [0.10, 0.20]:
    group_count = round(len(q3_df) * cutoff)
    largest_loans = q3_df.head(group_count)

    q3_chart_data.append({
        "loan_group": f"Largest {cutoff:.0%}",
        "loan_share": len(largest_loans) / total_loans * 100,
        "exposure_share": (
            largest_loans["loan_amount"].sum()
            / total_loan_amount * 100
        ),
        "loss_share": (
            largest_loans["default_loss"].sum()
            / total_default_loss * 100
        )
    })

q3_summary = pd.DataFrame(q3_chart_data)

# Compare loan count, lending exposure, and default loss shares.
x = range(len(q3_summary))
width = 0.24

fig, ax = plt.subplots(figsize=(10, 6))

loan_bars = ax.bar(
    [i - width for i in x],
    q3_summary["loan_share"],
    width=width,
    label="Share of loans",
    color="#888888"
)

exposure_bars = ax.bar(
    x,
    q3_summary["exposure_share"],
    width=width,
    label="Share of original loan amounts",
    color="#4477AA"
)

loss_bars = ax.bar(
    [i + width for i in x],
    q3_summary["loss_share"],
    width=width,
    label="Share of default losses",
    color="#CC6677"
)

# Display percentage values above each bar.
for bars in [loan_bars, exposure_bars, loss_bars]:
    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4,
        fontsize=10
    )

ax.set_title(
    "Default Loss Concentration in the Largest Loans",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Loan Group Ranked by Original Loan Amount")
ax.set_ylabel("Share of Portfolio Total (%)")
ax.set_xticks(x)
ax.set_xticklabels(q3_summary["loan_group"])
ax.set_ylim(0, 60)
ax.legend(loc="upper left")
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(
    "charts/q3_default_loss_concentration.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

# Finding:
# The largest 20% of loans accounted for $11.74 million in
# default losses, representing 43.35% of total portfolio default
# losses but 47.37% of original loan amounts. Although default
# losses were concentrated among larger loans, concentration
# ratios of 0.93x and 0.92x for the largest 10% and 20%,
# respectively, indicate that neither group generated
# disproportionately high default losses relative to its share
# of original lending.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")