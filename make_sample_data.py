#Sample Data Generator - creates data/sample_sales.csv and data/sample_customers.csv
import os
import numpy as np
import pandas as pd

np.random.seed(42)
os.makedirs("data", exist_ok=True)

# 🛒Sales data (3 years of daily orders)
products = {
    "Laptop" : ("Electronics", 55000),
    "Smartphone" : ("Electronics", 30000),
    "Monitor" : ("Electronics", 14000),
    "Headphones" : ("Accessories", 3000),
    "Office Chair" : ("Furniture", 9000),
    "Study Desk" : ("Furniture", 12000),
}
regions = ["North", "South", "East", "West"]
rows = []

for i, day in enumerate(pd.date_range("2023-01-01", "2025-12-31")):
    season = 1 + 0.15 * np.sin(2 * np.pi * day.month / 12) + (0.25 if day.month in [10, 11, 12] else 0)
    growth = 1 + 0.0007 * i
    for _ in range(np.random.poisson(3 * season * growth)):
        region = str(np.random.choice(regions, p=[0.3, 0.25, 0.2, 0.25]))
        product = str(np.random.choice(list(products)))
        category, price = products[product]
        units = int(np.random.randint(1, 5))
        # 📉Demo story: sales in the West region collapse in Dec 2025
        if day.year == 2025 and day.month == 12 and region == "West" and np.random.rand() < 0.75:
            continue
        discount = float(np.random.choice([0, 0.05, 0.1, 0.2], p=[0.5, 0.2, 0.2, 0.1]))
        rows.append([day.date(), region, product, category, units, price, discount, round(units * price * (1 - discount), 2)])

sales = pd.DataFrame(rows, columns=["Order_Date", "Region", "Product", "Category", "Units", "Unit_Price", "Discount", "Revenue"])

# Messy data on purpose, so the cleaning agent has something to do
sales.loc[sales.sample(frac=0.01, random_state=1).index, "Discount"] = np.nan
spikes = sales.sample(5, random_state=2).index
sales.loc[spikes, "Units"] = 200
sales.loc[spikes, "Revenue"] = sales.loc[spikes, "Units"] * sales.loc[spikes, "Unit_Price"]
sales = pd.concat([sales, sales.sample(20, random_state=3)])
sales.to_csv("data/sample_sales.csv", index=False)

# 👥Customer data (for churn prediction)
n = 1000
cust = pd.DataFrame({
    "Customer_ID" : [f"C{1000 + i}" for i in range(n)],
    "Plan" : np.random.choice(["Basic", "Standard", "Premium"], n, p=[0.5, 0.3, 0.2]),
    "Tenure_Months" : np.random.randint(1, 60, n),
    "Monthly_Spend" : np.round(np.random.normal(1500, 500, n).clip(200), 2),
    "Support_Tickets" : np.random.poisson(2, n),
    "Days_Since_Last_Purchase" : np.random.randint(1, 180, n),
})
logit = (-2.0 + 0.012 * cust["Days_Since_Last_Purchase"] + 0.35 * cust["Support_Tickets"]
         - 0.03 * cust["Tenure_Months"] + (cust["Plan"] == "Basic") * 0.6)
cust["Churned"] = np.where(np.random.rand(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
cust.to_csv("data/sample_customers.csv", index=False)

print("Sample data created in the data/ folder")
