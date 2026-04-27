import pandas as pd
import random

industries = ["club", "casino", "travel", "service"]
lead_sources = ["email", "campaign", "website", "referral"]
plan_types = ["basic", "premium", "enterprise"]

data = []

for i in range(1000):
    company = f"Company_{i+1}"
    industry = random.choice(industries)
    annual_spend = random.randint(5000, 50000)
    interactions = random.randint(1, 30)
    lead_source = random.choice(lead_sources)
    contract_value = random.randint(1000, 30000)
    complaints = random.randint(0, 10)
    customer_tenure = random.randint(1, 60)
    # plan_type = random.choice(plan_types)
    if annual_spend < 15000:
        plan_type = "basic"
    elif annual_spend < 30000:
        plan_type = "premium"
    else:
        plan_type = "enterprise"

    conversion_score = annual_spend + (interactions * 500)

    if lead_source == "referral":
        conversion_score += 5000

    converted = 1 if conversion_score > 25000 else 0

    if converted == 1:
        renewal_score = contract_value + (customer_tenure * 300) - (complaints * 1000)
        renewed = 1 if renewal_score > 15000 else 0
    else:
        renewed = 0

    data.append([
        company,
        industry,
        annual_spend,
        interactions,
        lead_source,
        contract_value,
        complaints,
        customer_tenure,
        plan_type,
        converted,
        renewed
    ])

df = pd.DataFrame(data, columns=[
    "company",
    "industry",
    "annual_spend",
    "interactions",
    "lead_source",
    "contract_value",
    "complaints",
    "customer_tenure",
    "plan_type",
    "converted",
    "renewed"
])

df.to_csv("data/crm_dataset.csv", index=False)

print("Better CRM dataset created successfully!")
print(df.head())