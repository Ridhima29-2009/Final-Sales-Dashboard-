import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = {
    "Month": [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ],

    "Sales": [
        25000, 32000, 28000, 35000, 40000, 38000,
        42000, 45000, 43000, 47000, 50000, 55000
    ],

    "Expenses": [
        18000, 22000, 20000, 24000, 26000, 25000,
        27000, 29000, 28000, 30000, 32000, 35000
    ],

    "Customers": [
        120, 140, 135, 150, 170, 165,
        180, 195, 190, 205, 220, 240
    ],

    "Orders": [
        100, 120, 115, 130, 145, 140,
        155, 170, 165, 180, 195, 210
    ],

    "Returns": [
        5, 6, 4, 7, 5, 6,
        8, 7, 6, 9, 8, 10
    ]
}

df = pd.DataFrame(data)

print("Sales Dashboard Dataset")
print(df)

print("\nFirst 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nInformation:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

df["Profit"] = df["Sales"] - df["Expenses"]

print("\nMonthly Profit:")
print(df["Profit"])

print("\nHighest Sales Month:")
print(df.loc[df["Sales"].idxmax()])

print("\nLowest Sales Month:")
print(df.loc[df["Sales"].idxmin()])

print("\nHighest Profit Month:")
print(df.loc[df["Profit"].idxmax()])

print("\nLowest Profit Month:")
print(df.loc[df["Profit"].idxmin()])

sales = df["Sales"].to_numpy()
expenses = df["Expenses"].to_numpy()
profit = df["Profit"].to_numpy()
customers = df["Customers"].to_numpy()
orders = df["Orders"].to_numpy()
returns = df["Returns"].to_numpy()
months = df["Month"].to_numpy()

print("\nAverage Sales:")
print(np.mean(sales))

print("\nMedian Sales:")
print(np.median(sales))

print("\nMaximum Sales:")
print(np.max(sales))

print("\nMinimum Sales:")
print(np.min(sales))

print("\nVariance of Sales:")
print(np.var(sales))

print("\nStandard Deviation of Sales:")
print(np.std(sales))

print("\nTotal Sales:")
print(np.sum(sales))

print("\nAverage Profit:")
print(np.mean(profit))

print("\nMaximum Profit:")
print(np.max(profit))

print("\nMinimum Profit:")
print(np.min(profit))

print("\nMonths with Sales Greater than 40000:")
print(months[np.where(sales > 40000)])

print("\nMonths with Profit Greater than 15000:")
print(months[np.where(profit > 15000)])

print("\nSales in Ascending Order:")
print(np.sort(sales))

print("\nSales in Descending Order:")
print(np.sort(sales)[::-1])

plt.figure(figsize=(8,5), dpi=100)

plt.plot(
    months,
    sales,
    color="blue",
    marker="o",
    label="Sales"
)

plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)
plt.legend()

plt.show()

plt.figure(figsize=(8,5), dpi=100)

plt.bar(
    months,
    profit,
    color="green",
    edgecolor="black",
    label="Profit"
)

plt.title("Monthly Profit")
plt.xlabel("Month")
plt.ylabel("Profit")
plt.legend()

plt.show()

plt.figure(figsize=(7,7), dpi=100)

plt.pie(
    sales,
    labels=months,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Sales Distribution")

plt.show()

plt.figure(figsize=(8,5), dpi=100)

plt.hist(
    sales,
    bins=6,
    color="orange",
    edgecolor="black",
    linewidth=2,
    alpha=0.8,
    label="Sales"
)

plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.grid(True)
plt.legend()

plt.show()

plt.figure(figsize=(8,5), dpi=100)

plt.scatter(
    customers,
    sales,
    color="red",
    marker="o",
    s=120,
    label="Customers"
)

plt.title("Customers vs Sales")
plt.xlabel("Customers")
plt.ylabel("Sales")
plt.grid(True)
plt.legend()

plt.show()