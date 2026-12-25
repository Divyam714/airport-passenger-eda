import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

#ek bhi NA value pe scikit learn kaam nahi kar payega so lets load and clean the data first
report = pd.read_csv("airport_passengers_25k.csv")
report["ticket_price_usd"] = report["ticket_price_usd"].fillna(report.groupby("travel_class")["ticket_price_usd"].transform("median"))
#median value bhar do jaha NA hai
report["annual_expense_usd"] = report["annual_expense_usd"].fillna(report["annual_expense_usd"].median())


#seperating features X and target Y
X = pd.get_dummies(report[["age", "annual_expense_usd", "travel_class"]], drop_first=True)
Y = report["ticket_price_usd"]

#pd.get_dummies(..., drop_first=True) solves a classic ML rule: models only understand numbers, never text.
# It converts travel_class into binary 0/1 columns (travel_class_Economy, travel_class_First Class, travel_class_Premium Economy).
#taki aur easy hojaye model ke liye predictions classwise

#Chal ab split karte hai Split into Training (80%) and Testing (20%) sets
X_train, X_test, Y_train, Y_test = train_test_split(
    X,Y, test_size=0.2, random_state=42
)
#4 isi liye kyuki ham jis data se model ne padha usi data pe use grade nahi kar sakte right?
#test_size=0.2 holds out 20% (appx. ~5,000 rows) as a hidden final exam and trains on 80% (20,000 rows).
#random_state is a seed value that controls the shuffling of your data before it is split into training and testing sets.
#With an integer (like random_state=42). Every time you run the code on the same dataset, it shuffles the rows in the exact same order and puts the exact same rows into your training and testing sets.


#Now this model will go and predict new values based on the past values
model=LinearRegression()
model.fit(X_train,Y_train)

# Predict ticket prices on unseen test data
Y_pred = model.predict(X_test)
#model.predict(X_test) plugs the 5,000 unseen test rows into the learned equation $\hat{y} = w_1 x_1 + w_2 x_2 + \dots + b$ to generate predictions.


#Print learned weights and evaluation scores
print(f"Intercept (b) - Bias: ${model.intercept_:.2f}")
print("\nLearned Weights: (w):") #The final numbers a machine learning model finds during training to decide how much each input matters.
for col, coef in zip(X.columns, model.coef_):
    print(f" {col:30s}: {coef:10.4f}")

mae = mean_absolute_error(Y_test, Y_pred)
rmse = root_mean_squared_error(Y_pred, Y_pred)
r2 = r2_score(Y_pred, Y_pred)

print(f"Mean Absolute Error: ${mae:0.4f}")
print(f"Root Mean Absolute Error: ${rmse:0.4f}")
print(f"R^2 Score: {r2:0.2f}")

# lets Plot Actual vs. Predicted prices

fig,ax = plt.subplots(figsize=(7,5))
sample_idx = np.random.default_rng(42).choice(len(Y_test), size=1000, replace=False)
#rng = np.random.default_rng()
#random_integers = rng.integers(1, 1001, size=50) --This generates random 50 integers from 1 to 1000

ax.scatter(Y_test.iloc[sample_idx], Y_pred[sample_idx], alpha=0.5, color="#47C2B0", label="Passengers(sample)")

lims = [0, max(Y_test.max(), Y_pred.max())]
ax.plot(lims,lims,color="crimson", linestyle="--", lw=2, label="Perfect prediction (y=x)")
#perfect plot - perfect prediction


ax.set_title(f"Linear Regression: Actual vs. Predicted Ticket Price ($R^2$= {r2:.2f})")
ax.set_xlabel("Actual Ticket Price (USD)")
ax.set_ylabel("Predicted Ticket Price (USD)")
ax.legend()
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("Linear_regression_results.png", dpi=150)
plt.show()