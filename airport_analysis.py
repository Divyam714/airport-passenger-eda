import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
report = pd.read_csv("airport_passengers_25k.csv")

#subplots jisme 4 graphs hongi
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
plt.suptitle("Airport Report 2026", color="#121212", fontsize=14, fontweight='bold')

#Always clean before plotting so missing values don't silently skew curves or break np.polyfit().
report['booking_date'] = pd.to_datetime(report['booking_date'])

# Fill missing ticket prices with their travel_class median
#matlab jo bhi NA hai prices unhe bharo with the median of the class they are sitting in
report["ticket_price_usd"] = report["ticket_price_usd"].fillna(report.groupby("travel_class")["ticket_price_usd"].transform("median"))
report["annual_expense_usd"] = report["annual_expense_usd"].fillna(report["annual_expense_usd"].median())

#chalo ab missing value fill hogayi now lets work on the formula

#in statistics PDF- portability density function - more like a bell curve
#lets calculate it for economy class
econ = report.loc[report["travel_class"]=="Economy","ticket_price_usd"].to_numpy()

mu = np.mean(econ)
sigma= np.std(econ)

ax = axes[0,0]
ax.hist(econ, bins=35, density=True, alpha=0.5, edgecolor="white", label="Actual Data")

# NumPy generates 300 smooth points for the Normal PDF curve
x = np.linspace(econ.min(),econ.max(), 300) #bas x-axis bana rahe hai
pdf = (1/(sigma*np.sqrt(2*np.pi)))* np.exp(-0.5*((x-mu)/sigma)**2)
ax.plot(x, pdf, color="crimson", lw=2, label=f"Normal Fit (μ={mu:.0f}, σ={sigma:.0f})")
ax.axvline(mu, c='b', linestyle="--", label="mean") #mean pe ek line lag jayega
ax.set_title("Economy Ticket Price Distribution")
ax.set_xlabel("Ticket Price (In $USD)")
ax.set_ylabel("Density")
ax.legend()


ax=axes[0,1]
log_exp = np.log10(report["annual_expense_usd"].to_numpy())
p25,p50,p75= np.percentile(log_exp, [25, 50, 75]) # Median ≈ 10^4.49 ($30,682)
#• p25 (1st Quartile / Q1): 25% of the log-expenses fall below this number.
#• p50 (Median / Q2): The exact middle value (50% below, 50% above).
#• p75 (3rd Quartile / Q3): 75% of the log-expenses fall below this number.


ax.hist(log_exp,bins=40, color="seagreen", alpha=0.75, edgecolor="white")
#Why do this? Financial data like expenses or income is usually heavily right-skewed (a few people spend vastly more than everyone else).
# Applying a log transformation compresses extreme values so the distribution looks more symmetrical and easier to analyze or plot.
ax.axvline(p50, color="crimson", lw=2, label=f"Median:{10**p50:,.0f}") #10 ki power kardenge median ki log value to median wapas mil jayega
ax.axvspan(p25,p75, color="crimson", alpha=0.12, label="IQR (25th–75th pct)")
#ax.axvspan(...) draws a shaded vertical band across the entire plot between p25 and p75 to highlight the middle 50% of the data.
ax.set_xlabel("log10(Annual Expense USD)")
ax.set_ylabel("Passenger Count")
ax.legend()



ax = axes[1,0]
#Grouped Categorical Data with Error Bars (Bottom-Left)
#to know how noisy each category is
order = ["Economy","Premium Economy", "Business", "First Class"]
stats = report.groupby("travel_class")["ticket_price_usd"].agg(["mean","std"]).reindex(order)
#.agg() applies one or more summary operations together

x_pos = np.arange(len(order))
ax.bar(x_pos, stats["mean"], yerr=stats["std"], capsize=5, color="slateblue", alpha=0.85)
#mean+-std hota hai
ax.set_xticks(x_pos)
ax.set_xticklabels(order)
ax.set_ylabel("Ticket Price (USD)")
ax.set_title("Mean Ticket Price ± Std Dev by Class")


#A least-squares linear regression line is the straight line that fits a set of data points as closely as possible by making the total squared vertical errors as small as they can be

# Resample to monthly totals
monthly = report.set_index("booking_date")["ticket_price_usd"].resample("ME").sum()/1e6 #ME STANDS FOR Month End .resample("ME").sum(): Groups all rows into calendar-month buckets ("ME" stands for Month End) and adds up the ticket prices inside each month.
#/ 1e6: Divides the monthly totals by 1,000,000 (10⁶) so the numbers are scaled in millions of USD (e.g., 2.45 instead of 2,450,000), which keeps chart axis labels clean.

monthly = monthly.iloc[:-1]  # Drop incomplete final month
#keeping every row except the last one
#Why do this? Datasets rarely end on the exact last day of a month. If your data stops on the 12th of the final month, that month's sum will only reflect 12 days of sales and create a fake, sharp drop at the end of a line chart.

x_idx = np.arange(len(monthly)) #kitte month ka data h
#numpy fits a degree one polynomial
slope, intercept = np.polyfit(x_idx, monthly.to_numpy(), 1) #x,y,degree
trend = slope*x_idx + intercept

ax = axes[1,1]
ax.plot(monthly.index, monthly.values, marker='o', alpha=0.5, label="Monthly Revenue")
ax.plot(monthly.index, monthly.rolling(3).mean(), lw=2, label="3 Month moving Average")
#monthly.rolling(3).mean(): Sets the y-axis values by taking the 3-month moving average of your monthly revenue.
# (Because the first two months don't have two prior months to average with, those two points are NaN, so
# Matplotlib naturally starts drawing the line at the 3rd month
ax.plot(monthly.index, trend, linestyle="--", color="crimson", label="Linear Trend (polyfit)")
ax.set_ylabel("Revenue (in $ Millions)")
ax.tick_params(axis="x", rotation=35)
#ax.tick_params(axis="x", rotation=35) tilts the x-axis tick labels by 35 degrees
# counter-clockwise so long labels (like dates) don't overlap.
ax.legend()


plt.tight_layout()
plt.savefig("dashboard.png", dpi=150)
#dpi stands for "dots per inch" and controls the pixel resolution (sharpness) of your saved image.
plt.show()


