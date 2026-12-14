"""Generate three realistic SYNTHETIC sample datasets (stdlib only).

Run:  python generate_sample_data.py
Outputs are written to sample_data/. These are synthetic teaching datasets —
not real company data — and the app labels them as such.
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

random.seed(42)
OUT = Path(__file__).resolve().parent / "sample_data"
OUT.mkdir(exist_ok=True)

FIRST = ["Aarav", "Priya", "Rohan", "Sneha", "Kiran", "Ananya", "Vikram", "Meera", "Arjun", "Divya",
         "Rahul", "Kavya", "Nikhil", "Pooja", "Aditya", "Ishita", "Varun", "Neha", "Karthik", "Aisha"]
LAST = ["Sharma", "Patel", "Iyer", "Khan", "Reddy", "Nair", "Gupta", "Rao", "Mehta", "Singh",
        "Kumar", "Das", "Verma", "Joshi", "Pillai"]


def write_csv(name, fields, rows):
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def sales():
    cats = {"Electronics": (200, 3000, 0.18), "Apparel": (20, 300, 0.32),
            "Home": (40, 800, 0.25), "Grocery": (5, 60, 0.12)}
    products = {"Electronics": ["Laptop", "Smartphone", "Headphones", "Monitor", "Tablet"],
                "Apparel": ["T-Shirt", "Jeans", "Jacket", "Sneakers"],
                "Home": ["Lamp", "Chair", "Cookware Set", "Blanket"],
                "Grocery": ["Rice Bag", "Spice Kit", "Olive Oil", "Coffee"]}
    regions = ["North", "South", "East", "West", "Central"]
    sellers = [f"{random.choice(FIRST)} {random.choice(LAST)}" for _ in range(12)]
    start = date(2023, 1, 1)
    rows = []
    for i in range(1, 621):
        cat = random.choices(list(cats), weights=[35, 25, 25, 15])[0]
        lo, hi, margin = cats[cat]
        price = round(random.uniform(lo, hi), 2)
        qty = random.randint(1, 12) if cat != "Grocery" else random.randint(2, 30)
        growth = 1 + (i / 621) * 0.35  # mild upward trend over time
        revenue = round(price * qty * growth * random.uniform(0.92, 1.05), 2)
        profit = round(revenue * random.uniform(margin - 0.08, margin + 0.08), 2)
        d = start + timedelta(days=random.randint(0, 700))
        rows.append({
            "OrderID": f"ORD-{1000 + i}", "OrderDate": d.isoformat(), "Category": cat,
            "Product": random.choice(products[cat]), "Region": random.choice(regions),
            "SalesPerson": random.choice(sellers), "Quantity": qty, "UnitPrice": price,
            "Revenue": revenue, "Profit": profit,
            "CustomerSegment": random.choices(["Retail", "Wholesale", "Corporate"], weights=[60, 25, 15])[0],
        })
    rows.sort(key=lambda r: r["OrderDate"])
    # controlled anomalies + missing + duplicates
    for r in rows[:3]:
        r["Revenue"] = round(r["Revenue"] * 14, 2); r["Profit"] = round(r["Profit"] * 9, 2)
    for r in random.sample(rows, 12):
        r["Profit"] = ""
    for r in random.sample(rows, 8):
        r["Region"] = ""
    rows += [dict(rows[10]), dict(rows[25]), dict(rows[40])]
    rows.sort(key=lambda r: r["OrderDate"])
    write_csv("sales_data.csv",
              ["OrderID", "OrderDate", "Category", "Product", "Region", "SalesPerson",
               "Quantity", "UnitPrice", "Revenue", "Profit", "CustomerSegment"], rows)


def employees():
    depts = {"Engineering": (900000, 2600000), "Sales": (500000, 1500000),
             "HR": (450000, 1100000), "Finance": (600000, 1800000), "Marketing": (500000, 1400000)}
    roles = {"Engineering": ["Software Engineer", "DevOps Engineer", "QA Engineer", "Tech Lead"],
             "Sales": ["Account Executive", "Sales Rep", "Sales Manager"],
             "HR": ["HR Executive", "Talent Partner"], "Finance": ["Analyst", "Accountant"],
             "Marketing": ["Content Writer", "Performance Marketer", "Brand Manager"]}
    start = date(2018, 1, 1)
    rows = []
    for i in range(1, 401):
        dept = random.choices(list(depts), weights=[40, 20, 10, 15, 15])[0]
        exp = max(0, int(random.gauss(6, 4)))
        lo, hi = depts[dept]
        base = lo + (hi - lo) * min(exp / 18, 1) * random.uniform(0.85, 1.1)
        hire = start + timedelta(days=random.randint(0, 2500))
        perf = round(min(5.0, max(1.0, random.gauss(3.4 - exp * 0.02, 0.7))), 1)
        attrition = "Yes" if (perf < 2.3 and random.random() < 0.45) or random.random() < 0.05 else "No"
        rows.append({
            "EmployeeID": f"EMP-{2000 + i}", "Name": f"{random.choice(FIRST)} {random.choice(LAST)}",
            "Department": dept, "Role": random.choice(roles[dept]), "HireDate": hire.isoformat(),
            "ExperienceYears": exp, "Salary": int(base / 1000) * 1000,
            "PerformanceRating": perf, "Attrition": attrition,
        })
    for r in rows[:2]:  # anomalies: extreme salaries
        r["Salary"] = int(r["Salary"] * 3.2)
    for r in random.sample(rows, 10):
        r["PerformanceRating"] = ""
    rows += [dict(rows[5]), dict(rows[60])]
    write_csv("employee_data.csv",
              ["EmployeeID", "Name", "Department", "Role", "HireDate", "ExperienceYears",
               "Salary", "PerformanceRating", "Attrition"], rows)


def students():
    courses = ["Computer Science", "Commerce", "Science", "Arts", "Engineering"]
    rows = []
    for i in range(1, 501):
        hours = round(max(0.5, random.gauss(5.5, 2.2)), 1)
        attendance = round(min(100, max(35, random.gauss(82, 11))), 1)
        base = 38 + hours * 6.2 + (attendance - 70) * 0.18 + random.gauss(0, 7)
        def score(offset):
            return round(min(100, max(5, base + offset + random.gauss(0, 5))), 1)
        math, sci, eng = score(-2), score(1), score(0)
        avg = round((math + sci + eng) / 3, 1)
        grade = "A" if avg >= 85 else "B" if avg >= 70 else "C" if avg >= 55 else "D" if avg >= 40 else "F"
        rows.append({
            "StudentID": f"STU-{3000 + i}", "Gender": random.choice(["Male", "Female"]),
            "Course": random.choice(courses), "StudyHoursPerDay": hours,
            "AttendancePct": attendance, "MathScore": math, "ScienceScore": sci,
            "EnglishScore": eng, "AverageScore": avg, "Grade": grade,
        })
    for r in rows[:2]:  # anomalies: near-zero study, near-perfect scores
        r["StudyHoursPerDay"] = 0.2; r["MathScore"] = 99; r["ScienceScore"] = 98
        r["AverageScore"] = 98.5; r["Grade"] = "A"
    for r in random.sample(rows, 14):
        r["EnglishScore"] = ""
    rows += [dict(rows[3]), dict(rows[77]), dict(rows[120])]
    write_csv("student_data.csv",
              ["StudentID", "Gender", "Course", "StudyHoursPerDay", "AttendancePct",
               "MathScore", "ScienceScore", "EnglishScore", "AverageScore", "Grade"], rows)


if __name__ == "__main__":
    sales(); employees(); students()
    print("Sample datasets are SYNTHETIC (generated with a fixed seed for reproducibility).")
