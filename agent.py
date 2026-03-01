import streamlit as st
import pandas as pd
import pulp
import random
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

st.set_page_config(page_title="Enterprise AI Warehouse Planner", layout="wide")

st.title(" Enterprise AI Warehouse Optimization System")

# ----------------------------
# DATABASE
# ----------------------------

warehouse_data = []

cities = ["Mumbai", "Delhi", "Chennai", "Pune", "Hyderabad"]

for i in range(1, 26):
    warehouse_data.append({
        "id": i,
        "name": f"Warehouse_{i}",
        "city": random.choice(cities),
        "capacity": random.randint(30000, 100000),
        "cost_per_sqft": random.randint(15, 35),
        "transport_cost": random.randint(8000, 20000),
        "fixed_operating_cost": random.randint(200000, 600000)
    })

df = pd.DataFrame(warehouse_data)

# ----------------------------
# SIDEBAR INPUT
# ----------------------------

st.sidebar.header(" Planning Inputs")

selected_city = st.sidebar.selectbox("Select City", cities)

planning_months = st.sidebar.slider("Planning Horizon (Months)", 1, 12, 6)

required_capacity = st.sidebar.slider(
    "Base Monthly Required Capacity",
    20000,
    150000,
    60000,
    step=5000
)

growth_rate = st.sidebar.slider(
    "Monthly Demand Growth %",
    0,
    20,
    5
)

shortage_penalty = st.sidebar.slider(
    "Shortage Penalty per Unit",
    10,
    100,
    50
)

st.subheader(" Available Warehouses")

city_df = df[df["city"] == selected_city]

st.dataframe(city_df, width="stretch")

# ----------------------------
# DEMAND SIMULATION
# ----------------------------

monthly_demand = []
current_demand = required_capacity

for m in range(planning_months):
    monthly_demand.append(current_demand)
    current_demand = int(current_demand * (1 + growth_rate / 100))

demand_df = pd.DataFrame({
    "Month": range(1, planning_months + 1),
    "Demand": monthly_demand
})

st.subheader(" Projected Demand")
st.line_chart(demand_df.set_index("Month"))

# ----------------------------
# OPTIMIZATION
# ----------------------------

if st.button(" Run Enterprise Optimization"):

    model = pulp.LpProblem("Enterprise_Warehouse_Optimization", pulp.LpMinimize)

    selection = pulp.LpVariable.dicts(
        "Select",
        city_df.index,
        cat="Binary"
    )

    shortage = pulp.LpVariable.dicts(
        "Shortage",
        range(planning_months),
        lowBound=0
    )

    total_cost = 0

    for i in city_df.index:
        total_cost += (
            city_df.loc[i, "capacity"] *
            city_df.loc[i, "cost_per_sqft"] +
            city_df.loc[i, "transport_cost"] +
            city_df.loc[i, "fixed_operating_cost"]
        ) * selection[i]

    total_cost += pulp.lpSum(shortage[m] * shortage_penalty for m in range(planning_months))

    model += total_cost

    for m in range(planning_months):
        model += (
            pulp.lpSum(city_df.loc[i, "capacity"] * selection[i] for i in city_df.index)
            + shortage[m]
            >= monthly_demand[m]
        )

    model.solve(pulp.PULP_CBC_CMD(msg=0))

    selected = []
    total_capacity = 0

    for i in city_df.index:
        if selection[i].varValue == 1:
            row = city_df.loc[i]
            total_capacity += row["capacity"]
            selected.append(row)

    if selected:

        st.success(" Optimization Completed Successfully")

        result_df = pd.DataFrame(selected)
        st.subheader(" Selected Warehouses")
        st.dataframe(result_df, width="stretch")

        total_cost_value = pulp.value(model.objective)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Selected Capacity", total_capacity)
        col2.metric("Total Planning Cost", f"{round(total_cost_value,2)}")
        col3.metric("Number of Warehouses Selected", len(selected))

        # ----------------------------
        # COST BREAKDOWN
        # ----------------------------

        cost_breakdown = {
            "Infrastructure Cost": sum(
                row["capacity"] * row["cost_per_sqft"]
                for row in selected
            ),
            "Transport Cost": sum(
                row["transport_cost"]
                for row in selected
            ),
            "Fixed Operating Cost": sum(
                row["fixed_operating_cost"]
                for row in selected
            )
        }

        st.subheader("💰 Cost Breakdown")

        fig, ax = plt.subplots()
        ax.bar(cost_breakdown.keys(), cost_breakdown.values())
        ax.set_ylabel("Cost")
        ax.set_xticklabels(cost_breakdown.keys(), rotation=45)
        st.pyplot(fig)

        # ----------------------------
        # SHORTAGE REPORT
        # ----------------------------

        shortage_report = []

        for m in range(planning_months):
            shortage_value = shortage[m].varValue
            shortage_report.append({
                "Month": m + 1,
                "Demand": monthly_demand[m],
                "Shortage": shortage_value
            })

        shortage_df = pd.DataFrame(shortage_report)

        st.subheader(" Shortage Report")
        st.dataframe(shortage_df, width="stretch")

        st.line_chart(shortage_df.set_index("Month")[["Demand", "Shortage"]])

    else:
        st.error(" No feasible solution found.")