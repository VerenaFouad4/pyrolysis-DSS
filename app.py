import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import matplotlib.pyplot as plt


class PyrolysisLCAEngine:
    def __init__(self, eta_thermal=0.65, ef_grid=0.45, f_c=0.75, r_100=0.85):
        self.eta_thermal = eta_thermal
        self.ef_grid = ef_grid
        self.f_c = f_c
        self.r_100 = r_100

    def compute_heat_duties(self, temperature_c, biomass_feed_kg=1000.0):
        cp_biomass = 1.5
        delta_h_pyrolysis = 450.0
        sensible_heat = biomass_feed_kg * cp_biomass * (temperature_c - 25.0) / 3600.0
        reaction_heat = (biomass_feed_kg * delta_h_pyrolysis) / 3600.0
        total_thermal_energy = (sensible_heat + reaction_heat) / self.eta_thermal
        return total_thermal_energy

    def calculate_carbon_footprint(self, row):
        temp = row.get("Temperature (C )", 500.0)
        y_solid = row.get("Biochar Yield (%)", 30.0) / 100.0
        feedstock_mass = 1000.0

        heat_duty_kwh = self.compute_heat_duties(temp, feedstock_mass)
        utility_emissions = heat_duty_kwh * self.ef_grid

        biochar_mass = feedstock_mass * y_solid
        char_carbon = biochar_mass * self.f_c
        stable_carbon_kg = char_carbon * self.r_100
        carbon_storage_offset = stable_carbon_kg * (44.0 / 12.0)

        net_carbon_index = (utility_emissions - carbon_storage_offset) / (feedstock_mass / 1000.0)

        return pd.Series({
            "Utility_Emissions_kgCO2": utility_emissions,
            "Soil_Carbon_Storage_Offset_kgCO2": carbon_storage_offset,
            "Net_Carbon_Index_kgCO2_per_ton": net_carbon_index,
        })


class PyrolysisEconomicsModel:
    def __init__(
        self,
        feed_rate_tph=2.0,
        operating_hours_per_year=8000.0,
        eur_to_usd=1.08,
        biomass_cost_usd_per_t=80.0,
        energy_cost_usd_per_t=20.0,
        labor_cost_usd_per_t=10.0,
        maintenance_cost_usd_per_t=8.0,
        nitrogen_cost_usd_per_t=7.0,
        bio_oil_price_usd_per_t=550.0,
        biochar_price_usd_per_t=2060.0,
        h_factor=0.20,
    ):
        self.feed_rate_tph = max(float(feed_rate_tph), 1e-6)
        self.operating_hours_per_year = max(float(operating_hours_per_year), 0.0)
        self.eur_to_usd = max(float(eur_to_usd), 1e-6)
        self.biomass_cost_usd_per_t = float(biomass_cost_usd_per_t)
        self.energy_cost_usd_per_t = float(energy_cost_usd_per_t)
        self.labor_cost_usd_per_t = float(labor_cost_usd_per_t)
        self.maintenance_cost_usd_per_t = float(maintenance_cost_usd_per_t)
        self.nitrogen_cost_usd_per_t = float(nitrogen_cost_usd_per_t)
        self.bio_oil_price_usd_per_t = float(bio_oil_price_usd_per_t)
        self.biochar_price_usd_per_t = float(biochar_price_usd_per_t)
        self.h_factor = float(h_factor)

    def get_total_opex_per_t_feed(self):
        return (
            self.biomass_cost_usd_per_t
            + self.energy_cost_usd_per_t
            + self.labor_cost_usd_per_t
            + self.maintenance_cost_usd_per_t
            + self.nitrogen_cost_usd_per_t
        )

    def calculate_capex_usd(self):
        capex_million_eur = 6.98 * (self.feed_rate_tph ** 0.67)
        return capex_million_eur * 1e6 * self.eur_to_usd

    def calculate_reference_bio_oil_unit_cost_usd(self, bio_oil_yield_pct):
        y_frac = max(float(bio_oil_yield_pct) / 100.0, 1e-4)
        b_eur = self.biomass_cost_usd_per_t / self.eur_to_usd
        unit_cost_eur_per_t_oil = (
            1.1 * (b_eur + (self.h_factor * 16.935 * (self.feed_rate_tph ** -0.33))) / y_frac
        )
        return unit_cost_eur_per_t_oil * self.eur_to_usd

    def calculate_economics(self, biochar_yield_pct, bio_oil_yield_pct):
        annual_feed_t = self.feed_rate_tph * self.operating_hours_per_year
        annual_bio_oil_t = annual_feed_t * (max(float(bio_oil_yield_pct), 0.0) / 100.0)
        annual_biochar_t = annual_feed_t * (max(float(biochar_yield_pct), 0.0) / 100.0)

        capex_usd = self.calculate_capex_usd()

        feedstock_cost_usd = annual_feed_t * self.biomass_cost_usd_per_t
        energy_cost_usd = annual_feed_t * self.energy_cost_usd_per_t
        labor_cost_usd = annual_feed_t * self.labor_cost_usd_per_t
        maintenance_cost_usd = annual_feed_t * self.maintenance_cost_usd_per_t
        nitrogen_cost_usd = annual_feed_t * self.nitrogen_cost_usd_per_t
        total_annual_opex_usd = (
            feedstock_cost_usd
            + energy_cost_usd
            + labor_cost_usd
            + maintenance_cost_usd
            + nitrogen_cost_usd
        )

        bio_oil_revenue_usd = annual_bio_oil_t * self.bio_oil_price_usd_per_t
        biochar_revenue_usd = annual_biochar_t * self.biochar_price_usd_per_t
        total_annual_revenue_usd = bio_oil_revenue_usd + biochar_revenue_usd

        annual_net_profit_usd = total_annual_revenue_usd - total_annual_opex_usd
        ref_oil_cost_per_t_usd = self.calculate_reference_bio_oil_unit_cost_usd(bio_oil_yield_pct)
        payback_years = (capex_usd / annual_net_profit_usd) if annual_net_profit_usd > 0 else float("inf")

        return {
            "annual_feed_t": annual_feed_t,
            "annual_bio_oil_t": annual_bio_oil_t,
            "annual_biochar_t": annual_biochar_t,
            "capex_usd": capex_usd,
            "feedstock_cost_usd": feedstock_cost_usd,
            "energy_cost_usd": energy_cost_usd,
            "labor_cost_usd": labor_cost_usd,
            "maintenance_cost_usd": maintenance_cost_usd,
            "nitrogen_cost_usd": nitrogen_cost_usd,
            "total_annual_opex_usd": total_annual_opex_usd,
            "bio_oil_revenue_usd": bio_oil_revenue_usd,
            "biochar_revenue_usd": biochar_revenue_usd,
            "total_annual_revenue_usd": total_annual_revenue_usd,
            "annual_net_profit_usd": annual_net_profit_usd,
            "ref_oil_cost_per_t_usd": ref_oil_cost_per_t_usd,
            "payback_years": payback_years,
        }


DEFAULT_FEEDSTOCK_LIBRARY = {
    "Agricultural Residue": {
        "Carbon": 44.0,
        "Hydrogen": 5.7,
        "Nitrogen": 1.2,
        "Oxygen": 40.5,
        "Moisture (%)": 11.0,
        "VM": 72.0,
        "Ash": 8.6,
        "FC": 19.4,
        "cost_usd_per_t": 60.0,
    },
    "Wood Sawdust": {
        "Carbon": 50.2,
        "Hydrogen": 6.1,
        "Nitrogen": 0.3,
        "Oxygen": 42.2,
        "Moisture (%)": 7.5,
        "VM": 81.0,
        "Ash": 1.2,
        "FC": 17.8,
        "cost_usd_per_t": 110.0,
    },
    "Nut Shells": {
        "Carbon": 49.0,
        "Hydrogen": 5.8,
        "Nitrogen": 0.5,
        "Oxygen": 41.2,
        "Moisture (%)": 7.0,
        "VM": 76.5,
        "Ash": 3.5,
        "FC": 20.0,
        "cost_usd_per_t": 90.0,
    },
    "Rice Straw": {
        "Carbon": 39.5,
        "Hydrogen": 5.2,
        "Nitrogen": 1.0,
        "Oxygen": 37.8,
        "Moisture (%)": 9.5,
        "VM": 66.5,
        "Ash": 16.5,
        "FC": 17.0,
        "cost_usd_per_t": 50.0,
    },
}

TROUBLESHOOTING_PLAYBOOK = {
    "high_oil_viscosity": {
        "symptom_label": "Bio-oil is too heavy / high viscosity",
        "chemical_engineering_cause": (
            "Secondary vapor cracking and repolymerization of primary pyrolysis vapors "
            "into heavier oligomers/tar, or incomplete condensation/quenching before "
            "heavy fractions polymerize."
        ),
        "remedy_steps": [
            "1. Lower reactor temperature slightly if operating above the optimal fast-pyrolysis window (e.g., toward 480-520 C).",
            "2. Reduce vapor residence time inside the hot zone and speed up vapor quenching/condensation.",
            "3. Inspect condenser cooling water temperature and flow rate.",
            "4. Check feedstock ash/alkali content, which can catalyze secondary condensation reactions.",
        ],
        "estimated_loss_fraction": 0.12,
    },
    "rising_line_pressure": {
        "symptom_label": "Pressure rising in downstream lines / condensers",
        "chemical_engineering_cause": (
            "Coking, char carryover fines, or heavy tar/wax deposition narrowing pipe "
            "cross-section or plugging condenser/filter passages."
        ),
        "remedy_steps": [
            "1. Immediately monitor pressure drop across cyclone, filters, and condenser train.",
            "2. Check for excessive reactor temperature (secondary coking) or carryover of fine char particles.",
            "3. Switch to backup/bypass line if safe and scheduled in SOP, and clean fouled sections.",
            "4. Avoid prolonged high-temperature operation until pressure stabilizes.",
        ],
        "estimated_loss_fraction": 0.18,
    },
    "high_water_in_bio_oil": {
        "symptom_label": "High water content in collected bio-oil",
        "chemical_engineering_cause": (
            "Excessive feedstock moisture vaporizing into the product stream or dehydration "
            "reactions favored by elevated temperature and catalytic ash."
        ),
        "remedy_steps": [
            "1. Measure incoming feedstock moisture and verify dryer performance before feeding.",
            "2. Avoid over-heating the reactor above the target pyrolysis temperature.",
            "3. Check feedstock ash level and consider blending or feedstock pre-drying.",
            "4. Route high-water condensate for phase separation/treatment per plant procedure.",
        ],
        "estimated_loss_fraction": 0.10,
    },
    "sudden_yield_drop": {
        "symptom_label": "Sudden drop in bio-oil or biochar yield",
        "chemical_engineering_cause": (
            "Shift in operating temperature, heating rate, or particle size away from the "
            "target regime, or a sudden change in feedstock composition/moisture/ash."
        ),
        "remedy_steps": [
            "1. Verify actual reactor temperature, heating rate, and feeder rate against setpoint.",
            "2. Check recent feedstock batch moisture, ash, and particle size consistency.",
            "3. Inspect for gas leaks, incomplete vapor collection, or abnormal char/gas shift.",
            "4. Re-run operating setpoint check once sensor readings and feed quality are confirmed.",
        ],
        "estimated_loss_fraction": 0.20,
    },
}


st.set_page_config(
    page_title="Pyrolysis Yield & LCA Decision Support System",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        flex-wrap: wrap;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        padding: 0 16px;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    bundle = joblib.load("model.pkl")
    return bundle["model_char"], bundle["model_oil"], bundle["best_algorithm"]


model_char, model_oil, best_algo = load_models()


def predict_yields_from_dict(params_dict, econ_obj=None, lca_obj=None):
    expected_cols = [
        "Carbon",
        "Hydrogen",
        "Nitrogen",
        "Oxygen",
        "Temperature (C )",
        "Heating Rate (C/min)",
        "Moisture (%)",
        "VM",
        "Ash",
        "FC",
        "Particle Size (mm)",
    ]
    if hasattr(model_oil, "feature_names_in_"):
        cols = list(model_oil.feature_names_in_)
    else:
        cols = expected_cols

    row_df = pd.DataFrame([params_dict]).reindex(columns=cols)
    for c in cols:
        if c not in row_df.columns or pd.isna(row_df[c].iloc[0]):
            row_df[c] = 0.0

    raw_s = float(model_char.predict(row_df)[0])
    raw_l = float(model_oil.predict(row_df)[0])

    s_clip = float(np.clip(raw_s, 0.0, 100.0))
    l_clip = float(np.clip(raw_l, 0.0, 100.0))
    if s_clip + l_clip > 100.0:
        tot = s_clip + l_clip
        s_clip = (s_clip / tot) * 100.0
        l_clip = (l_clip / tot) * 100.0

    gas_clip = max(0.0, 100.0 - (s_clip + l_clip))

    profit_yr = 0.0
    net_carbon_t_yr = 0.0
    if econ_obj is not None:
        ec = econ_obj.calculate_economics(s_clip, l_clip)
        profit_yr = float(ec["annual_net_profit_usd"])
    if lca_obj is not None:
        lc = lca_obj.calculate_carbon_footprint({
            "Temperature (C )": float(params_dict.get("Temperature (C )", 500.0)),
            "Biochar Yield (%)": s_clip,
            "Bio Oil Yield (%)": l_clip,
            "Carbon": float(params_dict.get("Carbon", 45.0)),
        })
        annual_feed_t = (
            float(econ_obj.feed_rate_tph * econ_obj.operating_hours_per_year)
            if econ_obj is not None
            else 16000.0
        )
        net_carbon_t_yr = float(lc["Net_Carbon_Index_kgCO2_per_ton"]) * annual_feed_t / 1000.0

    return {
        "biochar_yield": s_clip,
        "bio_oil_yield": l_clip,
        "gas_yield": gas_clip,
        "net_profit_yr": profit_yr,
        "net_carbon_t_yr": net_carbon_t_yr,
    }


st.title("⚡ Fast Pyrolysis Yield & Net Carbon LCA Dashboard")
st.markdown("---")

st.sidebar.header("Process Operating & Feedstock Inputs")

with st.sidebar.expander("Operating Conditions", expanded=True):
    temp = st.number_input("Final Temperature (C)", min_value=200.0, max_value=1000.0, value=550.0, step=10.0)
    heating_rate = st.number_input("Heating Rate (C/min)", min_value=1.0, max_value=500.0, value=10.0, step=1.0)
    particle_size = st.number_input("Particle Size (mm)", min_value=0.01, max_value=50.0, value=1.0, step=0.1)

with st.sidebar.expander("Ultimate Analysis (%)", expanded=True):
    carbon = st.number_input("Carbon (C %)", min_value=0.0, max_value=100.0, value=45.0, step=0.5)
    hydrogen = st.number_input("Hydrogen (H %)", min_value=0.0, max_value=100.0, value=6.0, step=0.1)
    nitrogen = st.number_input("Nitrogen (N %)", min_value=0.0, max_value=100.0, value=1.0, step=0.1)
    oxygen = max(0.0, 100.0 - carbon - hydrogen - nitrogen)
    st.info(f"Auto-calculated Oxygen (O): {oxygen:.2f}%")

with st.sidebar.expander("Proximate Analysis (%)", expanded=True):
    moisture = st.number_input("Moisture (M %)", min_value=0.0, max_value=100.0, value=15.76, step=0.1)
    ash = st.number_input("Ash (%)", min_value=0.0, max_value=100.0, value=3.34, step=0.1)
    vm = st.number_input("Volatile Matter (VM %)", min_value=0.0, max_value=100.0, value=67.4, step=0.5)
    fc = max(0.0, 100.0 - moisture - ash - vm)
    st.info(f"Auto-calculated Fixed Carbon (FC): {fc:.2f}%")

with st.sidebar.expander("Cost & Market Prices (USD)", expanded=True):
    bio_oil_price = st.number_input("Bio-Oil Price (USD / t)", min_value=0.0, max_value=10000.0, value=550.0, step=25.0)
    biochar_price = st.number_input("Biochar Price (USD / t)", min_value=0.0, max_value=10000.0, value=2060.0, step=50.0)
    feed_rate_tph = st.number_input("Feed Rate (dry t/h)", min_value=0.1, max_value=200.0, value=2.0, step=0.5)
    op_hours = st.number_input("Operating Hours / Year", min_value=100.0, max_value=8760.0, value=8000.0, step=100.0)
    biomass_cost = st.number_input("Biomass Cost (USD / t feed)", min_value=0.0, max_value=2000.0, value=80.0, step=5.0)
    energy_cost = st.number_input("Energy Cost (USD / t feed)", min_value=0.0, max_value=1000.0, value=20.0, step=2.0)
    labor_cost = st.number_input("Labor Cost (USD / t feed)", min_value=0.0, max_value=1000.0, value=10.0, step=2.0)
    maintenance_cost = st.number_input("Maintenance Cost (USD / t feed)", min_value=0.0, max_value=1000.0, value=8.0, step=2.0)
    nitrogen_cost = st.number_input("Nitrogen Cost (USD / t feed)", min_value=0.0, max_value=1000.0, value=7.0, step=1.0)
    h_factor = st.number_input("Capital Charge Factor (H)", min_value=0.01, max_value=2.0, value=0.20, step=0.01)
    eur_to_usd = st.number_input("EUR to USD Rate", min_value=0.5, max_value=2.5, value=1.08, step=0.01)

st.sidebar.markdown("---")
with st.sidebar.expander("Advanced LCA Settings"):
    eta_thermal = st.number_input("Thermal Efficiency (eta_thermal)", min_value=0.1, max_value=1.0, value=0.65, step=0.05)
    ef_grid = st.number_input("Grid Emission Factor (EF_grid kg CO2/kWh)", min_value=0.01, max_value=2.0, value=0.45, step=0.05)
    f_c = st.number_input("Fixed Carbon Fraction (f_c)", min_value=0.1, max_value=1.0, value=0.75, step=0.05)
    r_100 = st.number_input("Biochar Stability Factor (R100)", min_value=0.1, max_value=1.0, value=0.85, step=0.05)

base_params_dict = {
    "Carbon": carbon,
    "Hydrogen": hydrogen,
    "Nitrogen": nitrogen,
    "Oxygen": oxygen,
    "Temperature (C )": temp,
    "Heating Rate (C/min)": heating_rate,
    "Moisture (%)": moisture,
    "VM": vm,
    "Ash": ash,
    "FC": fc,
    "Particle Size (mm)": particle_size,
}

input_data = pd.DataFrame([base_params_dict])

raw_solid = model_char.predict(input_data)[0]
raw_liquid = model_oil.predict(input_data)[0]

pred_solid = float(np.clip(raw_solid, 0.0, 100.0))
pred_liquid = float(np.clip(raw_liquid, 0.0, 100.0))
if pred_solid + pred_liquid > 100.0:
    total_sum = pred_solid + pred_liquid
    pred_solid = (pred_solid / total_sum) * 100.0
    pred_liquid = (pred_liquid / total_sum) * 100.0

pred_gas_losses = max(0.0, 100.0 - (pred_solid + pred_liquid))

lca_engine = PyrolysisLCAEngine(eta_thermal=eta_thermal, ef_grid=ef_grid, f_c=f_c, r_100=r_100)
simulated_row = {
    "Temperature (C )": temp,
    "Biochar Yield (%)": pred_solid,
    "Bio Oil Yield (%)": pred_liquid,
    "Carbon": carbon,
}
lca_results = lca_engine.calculate_carbon_footprint(simulated_row)

econ_model = PyrolysisEconomicsModel(
    feed_rate_tph=feed_rate_tph,
    operating_hours_per_year=op_hours,
    eur_to_usd=eur_to_usd,
    biomass_cost_usd_per_t=biomass_cost,
    energy_cost_usd_per_t=energy_cost,
    labor_cost_usd_per_t=labor_cost,
    maintenance_cost_usd_per_t=maintenance_cost,
    nitrogen_cost_usd_per_t=nitrogen_cost,
    bio_oil_price_usd_per_t=bio_oil_price,
    biochar_price_usd_per_t=biochar_price,
    h_factor=h_factor,
)
econ_results = econ_model.calculate_economics(pred_solid, pred_liquid)

tab_yield, tab_econ, tab_opt, tab_energy, tab_blend, tab_trouble, tab_twin = st.tabs([
    "1. Yield & Net Carbon LCA",
    "2. Cost, Profit & Optimization",
    "3. Reverse Goal-Seeking",
    "4. Self-Sustaining Energy",
    "5. Feedstock Blending",
    "6. Troubleshooting Copilot",
    "7. 24-Hr Shift Digital Twin",
])

with tab_yield:
    st.subheader("Predicted Yield Performance & Mass Balance")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Predicted Biochar (Solid)", f"{pred_solid:.2f}%")
    col2.metric("Predicted Bio-Oil (Liquid)", f"{pred_liquid:.2f}%")
    col3.metric("Derived Gas + Losses", f"{pred_gas_losses:.2f}%")
    col4.metric("Net Carbon Index", f"{lca_results['Net_Carbon_Index_kgCO2_per_ton']:.1f} kg CO2-eq/t")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 3-Slice Mass Balance Donut Chart")
        fig_donut = go.Figure(data=[go.Pie(
            labels=["Biochar (Solid)", "Bio-Oil (Liquid)", "Gas + Losses"],
            values=[pred_solid, pred_liquid, pred_gas_losses],
            hole=0.5,
            marker_colors=["#2b580c", "#e67e22", "#95a5a6"],
        )])
        fig_donut.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=350)
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        st.markdown("### LCA Waterfall / Emissions vs Sequestration")
        emissions = lca_results["Utility_Emissions_kgCO2"]
        sequestration = -lca_results["Soil_Carbon_Storage_Offset_kgCO2"]
        net_total = lca_results["Net_Carbon_Index_kgCO2_per_ton"]

        fig_waterfall = go.Figure(go.Waterfall(
            name="Carbon Balance",
            orientation="v",
            measure=["relative", "relative", "total"],
            x=["Process Emissions", "Soil Carbon Offset", "Net Carbon Footprint"],
            y=[emissions, sequestration, net_total],
            connector={"line": {"color": "rgb(63, 63, 63)"}},
        ))
        fig_waterfall.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=350)
        st.plotly_chart(fig_waterfall, use_container_width=True)

with tab_econ:
    st.subheader("Cost, Revenue, Profit & Economic Optimization (USD)")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total CAPEX", f"${econ_results['capex_usd']/1e6:.2f} M")
    e2.metric("Annual OPEX (Cost)", f"${econ_results['total_annual_opex_usd']/1e6:.2f} M/yr")
    e3.metric("Annual Revenue", f"${econ_results['total_annual_revenue_usd']/1e6:.2f} M/yr")
    pb_val = econ_results["payback_years"]
    pb_str = f"{pb_val:.2f} yrs" if pb_val != float("inf") else "N/A"
    profit_val = econ_results["annual_net_profit_usd"]
    e4.metric("Annual Net Profit", f"${profit_val/1e6:.2f} M/yr", delta=f"Payback: {pb_str}")

    ec1, ec2, ec3 = st.columns(3)
    ec1.metric("Bio-Oil Revenue / yr", f"${econ_results['bio_oil_revenue_usd']/1e6:.2f} M")
    ec2.metric("Biochar Revenue / yr", f"${econ_results['biochar_revenue_usd']/1e6:.2f} M")
    ec3.metric("Ref. Bio-Oil Unit Cost", f"${econ_results['ref_oil_cost_per_t_usd']:.1f} / t")

    biochar_rev_per_t_feed = (pred_solid / 100.0) * biochar_price
    bio_oil_rev_per_t_feed = (pred_liquid / 100.0) * bio_oil_price
    total_prod_cost_per_t_feed = econ_model.get_total_opex_per_t_feed()

    ec_left, ec_right = st.columns(2)

    with ec_left:
        fig_rev_cost = go.Figure(data=[
            go.Bar(
                x=["Biochar revenue", "Bio-oil revenue", "Total production cost"],
                y=[biochar_rev_per_t_feed, bio_oil_rev_per_t_feed, total_prod_cost_per_t_feed],
                marker_color=["#2b580c", "#e67e22", "#c0392b"],
                width=0.45,
            )
        ])
        fig_rev_cost.update_layout(
            title="Revenue vs. Production Cost (USD / ton Biomass)",
            yaxis_title="USD / ton Biomass",
            height=350,
            margin=dict(t=40, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_rev_cost, use_container_width=True)

    with ec_right:
        cost_labels = ["Biomass", "Energy", "Labor", "Maintenance", "Nitrogen"]
        cost_values = [biomass_cost, energy_cost, labor_cost, maintenance_cost, nitrogen_cost]

        fig_cost_breakdown = go.Figure(data=[go.Pie(
            labels=cost_labels,
            values=cost_values,
            hole=0.5,
            marker_colors=["#1f4e78", "#2e7d32", "#c0392b", "#7e57c2", "#d4a017"],
        )])
        fig_cost_breakdown.update_layout(
            title="Cost Breakdown Chart",
            height=350,
            margin=dict(t=40, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_cost_breakdown, use_container_width=True)

    opt_left, opt_right = st.columns(2)

    with opt_left:
        feed_rates_tpd = [1.0, 5.0, 10.0, 20.0, 30.0]
        daily_hours = max(float(op_hours) / 365.0, 1.0)
        net_rev_per_t_feed = (biochar_rev_per_t_feed + bio_oil_rev_per_t_feed) - total_prod_cost_per_t_feed
        profits_at_feed = [net_rev_per_t_feed * (tpd * daily_hours) for tpd in feed_rates_tpd]

        fig_profit_feed = go.Figure(data=[go.Scatter(
            x=[f"{int(tpd)} tons/day" for tpd in feed_rates_tpd],
            y=profits_at_feed,
            mode="lines+markers",
            line=dict(color="#1f77b4", width=2.5),
            marker=dict(size=7),
        )])
        fig_profit_feed.update_layout(
            title="Profit vs. Biomass Feed Rate",
            yaxis_title="Profit (USD)",
            height=360,
            margin=dict(t=40, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_profit_feed, use_container_width=True)

    with opt_right:
        temp_grid = list(range(350, 775, 25))
        opt_profits = []
        opt_oil_yields = []
        opt_char_yields = []

        for t_val in temp_grid:
            row_df = pd.DataFrame([{
                "Carbon": carbon,
                "Hydrogen": hydrogen,
                "Nitrogen": nitrogen,
                "Oxygen": oxygen,
                "Temperature (C )": float(t_val),
                "Heating Rate (C/min)": heating_rate,
                "Moisture (%)": moisture,
                "VM": vm,
                "Ash": ash,
                "FC": fc,
                "Particle Size (mm)": particle_size,
            }])
            s_raw = float(model_char.predict(row_df)[0])
            l_raw = float(model_oil.predict(row_df)[0])
            s_clip = float(np.clip(s_raw, 0.0, 100.0))
            l_clip = float(np.clip(l_raw, 0.0, 100.0))
            if s_clip + l_clip > 100.0:
                tot = s_clip + l_clip
                s_clip = (s_clip / tot) * 100.0
                l_clip = (l_clip / tot) * 100.0

            econ_pt = econ_model.calculate_economics(s_clip, l_clip)
            opt_profits.append(econ_pt["annual_net_profit_usd"] / 1e6)
            opt_char_yields.append(s_clip)
            opt_oil_yields.append(l_clip)

        best_idx = int(np.argmax(opt_profits))
        best_temp = temp_grid[best_idx]
        best_profit_m = opt_profits[best_idx]

        fig_opt = go.Figure()
        fig_opt.add_trace(go.Scatter(
            x=temp_grid,
            y=opt_profits,
            mode="lines+markers",
            name="Annual Net Profit (M USD/yr)",
            line=dict(color="#2980b9", width=2.5),
            customdata=list(zip(opt_oil_yields, opt_char_yields)),
            hovertemplate=(
                "Temp: %{x} C<br>"
                "Net Profit: $%{y:.2f} M/yr<br>"
                "Bio-Oil Yield: %{customdata[0]:.2f}%<br>"
                "Biochar Yield: %{customdata[1]:.2f}%<extra></extra>"
            ),
        ))
        fig_opt.add_trace(go.Scatter(
            x=[best_temp],
            y=[best_profit_m],
            mode="markers",
            name=f"Optimal ({best_temp} C)",
            marker=dict(color="#27ae60", size=12, symbol="star"),
        ))
        fig_opt.update_layout(
            title=f"Economic Optimization (Optimal Temp: {best_temp} C -> ${best_profit_m:.2f} M/yr)",
            xaxis_title="Final Temperature (C)",
            yaxis_title="Annual Net Profit (Million USD / yr)",
            height=360,
            margin=dict(t=40, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_opt, use_container_width=True)

with tab_opt:
    st.subheader("Reverse Goal-Seeking Operating Window Optimizer")
    r1, r2, r3 = st.columns(3)
    with r1:
        goal_type = st.selectbox(
            "Optimization Objective",
            options=["max_bio_oil", "target_profit", "target_carbon"],
        )
        target_val = st.number_input(
            "Target Value (for target_profit in $/yr or target_carbon in t CO2e/yr)",
            value=2000000.0,
            step=100000.0,
        )
    with r2:
        t_min = st.number_input("Search Min Temp (C)", min_value=250.0, max_value=900.0, value=350.0, step=25.0)
        t_max = st.number_input("Search Max Temp (C)", min_value=300.0, max_value=950.0, value=750.0, step=25.0)
    with r3:
        t_steps = st.slider("Temperature Grid Steps", min_value=5, max_value=25, value=13)
        top_n = st.slider("Top Candidates Shown", min_value=5, max_value=25, value=10)

    hr_options = st.multiselect(
        "Heating Rates (C/min)",
        options=[10.0, 20.0, 50.0, 100.0, 250.0, 500.0],
        default=[20.0, 50.0, 100.0, 250.0],
    )
    ps_options = st.multiselect(
        "Particle Sizes (mm)",
        options=[0.5, 1.0, 1.5, 2.0, 4.0],
        default=[0.5, 1.0, 2.0, 4.0],
    )

    if st.button("Run Reverse Goal-Seeking", type="primary"):
        hrs = hr_options if hr_options else [heating_rate]
        pss = ps_options if ps_options else [particle_size]
        temps_grid = np.linspace(min(t_min, t_max), max(t_min, t_max), int(t_steps))

        rows = []
        for t_cand in temps_grid:
            for hr_cand in hrs:
                for ps_cand in pss:
                    c_dict = base_params_dict.copy()
                    c_dict["Temperature (C )"] = float(t_cand)
                    c_dict["Heating Rate (C/min)"] = float(hr_cand)
                    c_dict["Particle Size (mm)"] = float(ps_cand)

                    out = predict_yields_from_dict(c_dict, econ_obj=econ_model, lca_obj=lca_engine)
                    rows.append({
                        "Temperature (C)": round(float(t_cand), 1),
                        "Heating Rate (C/min)": float(hr_cand),
                        "Particle Size (mm)": float(ps_cand),
                        "Bio-Oil Yield (%)": round(out["bio_oil_yield"], 2),
                        "Biochar Yield (%)": round(out["biochar_yield"], 2),
                        "Net Profit ($/yr)": round(out["net_profit_yr"], 2),
                        "Net Carbon (t CO2e/yr)": round(out["net_carbon_t_yr"], 2),
                    })

        df_res = pd.DataFrame(rows)
        if goal_type == "max_bio_oil":
            best_idx = df_res["Bio-Oil Yield (%)"].idxmax()
            df_sorted = df_res.sort_values(by="Bio-Oil Yield (%)", ascending=False)
        elif goal_type == "target_profit":
            err = (df_res["Net Profit ($/yr)"] - target_val).abs()
            best_idx = err.idxmin()
            df_sorted = df_res.assign(_err=err).sort_values(by="_err", ascending=True).drop(columns=["_err"])
        else:
            err = (df_res["Net Carbon (t CO2e/yr)"] - target_val).abs()
            best_idx = err.idxmin()
            df_sorted = df_res.assign(_err=err).sort_values(by="_err", ascending=True).drop(columns=["_err"])

        best_row = df_res.loc[best_idx]
        st.success(
            f"Recommended Operating Recipe -> Temp: {best_row['Temperature (C)']} C | "
            f"Heating Rate: {best_row['Heating Rate (C/min)']} C/min | "
            f"Particle Size: {best_row['Particle Size (mm)']} mm | "
            f"Bio-Oil: {best_row['Bio-Oil Yield (%)']}% | "
            f"Biochar: {best_row['Biochar Yield (%)']}%"
        )

        fig_goal = go.Figure(data=[go.Scatter(
            x=df_res["Temperature (C)"],
            y=df_res["Bio-Oil Yield (%)"],
            mode="markers",
            marker=dict(
                size=9,
                color=df_res["Net Profit ($/yr)"] / 1e6,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Profit (M $/yr)"),
            ),
            text=[
                f"HR: {r['Heating Rate (C/min)']} C/min, PS: {r['Particle Size (mm)']} mm"
                for _, r in df_res.iterrows()
            ],
            hovertemplate=(
                "Temp: %{x} C<br>Bio-Oil: %{y}%<br>%{text}<extra></extra>"
            ),
        )])
        fig_goal.update_layout(
            title="Candidate Operating Space: Temperature vs. Bio-Oil Yield",
            xaxis_title="Temperature (C)",
            yaxis_title="Bio-Oil Yield (%)",
            height=360,
        )
        st.plotly_chart(fig_goal, use_container_width=True)
        st.dataframe(df_sorted.head(top_n).reset_index(drop=True), use_container_width=True)

with tab_energy:
    st.subheader("Self-Sustaining Energy Loop Evaluation")
    en1, en2, en3 = st.columns(3)
    with en1:
        ambient_c = st.number_input("Ambient Temperature (C)", min_value=-10.0, max_value=50.0, value=25.0, step=1.0)
        cp_bio = st.number_input("Biomass Specific Heat (kJ/kg.K)", min_value=0.5, max_value=5.0, value=1.65, step=0.05)
    with en2:
        gas_lhv = st.number_input("Pyrolysis Gas LHV (MJ/kg)", min_value=2.0, max_value=45.0, value=14.0, step=0.5)
        furnace_eff = st.number_input("Combustor Thermal Efficiency", min_value=0.2, max_value=1.0, value=0.75, step=0.05)
    with en3:
        elec_cost = st.number_input("Utility Electricity Cost ($/kWh)", min_value=0.01, max_value=2.0, value=0.12, step=0.01)
        grid_ef_en = st.number_input("Utility Grid Factor (kg CO2/kWh)", min_value=0.05, max_value=2.0, value=0.45, step=0.05)

    m_frac = float(np.clip(moisture / 100.0, 0.0, 0.9))
    d_frac = 1.0 - m_frac
    dt_val = max(0.0, temp - ambient_c)
    dry_heat_kj = d_frac * cp_bio * dt_val
    wet_heat_kj = m_frac * (
        (2.05 * max(0.0, 100.0 - ambient_c))
        + 2260.0
        + (2.05 * max(0.0, temp - 100.0))
    )
    heat_req_mj_kg = (dry_heat_kj + wet_heat_kj) / 1000.0
    gas_avail_mj_kg = (pred_gas_losses / 100.0) * gas_lhv * furnace_eff
    ssr = (gas_avail_mj_kg / heat_req_mj_kg) if heat_req_mj_kg > 0 else np.inf

    usable_mj_kg = min(heat_req_mj_kg, gas_avail_mj_kg)
    annual_feed_kg_en = feed_rate_tph * 1000.0 * op_hours
    saved_kwh_yr = (usable_mj_kg * annual_feed_kg_en) / 3.6
    savings_usd_yr = saved_kwh_yr * elec_cost
    avoided_co2_t_yr = (saved_kwh_yr * grid_ef_en) / 1000.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Self-Sufficiency Ratio", f"{ssr * 100:.1f}%")
    k2.metric("Heat Required", f"{heat_req_mj_kg:.3f} MJ/kg")
    k3.metric("Available Gas Heat", f"{gas_avail_mj_kg:.3f} MJ/kg")
    k4.metric("Annual Energy Savings", f"${savings_usd_yr:,.0f}/yr", delta=f"{avoided_co2_t_yr:,.1f} t CO2/yr")

    if ssr >= 1.0:
        st.success("Status: Energy Self-Sustaining Plant (Pyrolysis gas heat covers thermal duty)")
    else:
        st.warning("Status: Supplemental External Heat Required")

    fig_en = go.Figure(data=[
        go.Bar(
            x=["Thermal Duty Required", "Available Gas Heat", "Usable Self-Supplied Heat"],
            y=[heat_req_mj_kg, gas_avail_mj_kg, usable_mj_kg],
            marker_color=["#d95f02", "#1b9e77", "#7570b3"],
            width=0.45,
        )
    ])
    fig_en.update_layout(
        title="Thermal Energy Balance per kg Feedstock (MJ/kg)",
        yaxis_title="MJ / kg Feedstock",
        height=350,
    )
    st.plotly_chart(fig_en, use_container_width=True)

with tab_blend:
    st.subheader("Smart Feedstock Blending Advisor")
    b1, b2, b3 = st.columns(3)
    with b1:
        feed_a = st.selectbox("Feedstock A", list(DEFAULT_FEEDSTOCK_LIBRARY.keys()), index=0)
    with b2:
        feed_b = st.selectbox("Feedstock B", list(DEFAULT_FEEDSTOCK_LIBRARY.keys()), index=1)
    with b3:
        ratio_a = st.slider("Share of Feedstock A (%)", min_value=0, max_value=100, value=70, step=5)

    wa = ratio_a / 100.0
    wb = 1.0 - wa
    spec_a = DEFAULT_FEEDSTOCK_LIBRARY[feed_a]
    spec_b = DEFAULT_FEEDSTOCK_LIBRARY[feed_b]

    blended_dict = base_params_dict.copy()
    comp_rows = []
    for prop in ["Carbon", "Hydrogen", "Nitrogen", "Oxygen", "Moisture (%)", "VM", "Ash", "FC"]:
        va = float(spec_a[prop])
        vb = float(spec_b[prop])
        vbl = wa * va + wb * vb
        blended_dict[prop] = vbl
        comp_rows.append({
            "Property": prop,
            feed_a: round(va, 2),
            feed_b: round(vb, 2),
            "Blended": round(vbl, 2),
        })

    blended_cost_t = wa * spec_a["cost_usd_per_t"] + wb * spec_b["cost_usd_per_t"]
    blend_pred = predict_yields_from_dict(blended_dict, econ_obj=econ_model, lca_obj=lca_engine)

    m_b1, m_b2, m_b3, m_b4 = st.columns(4)
    m_b1.metric("Blended Bio-Oil Yield", f"{blend_pred['bio_oil_yield']:.2f}%")
    m_b2.metric("Blended Biochar Yield", f"{blend_pred['biochar_yield']:.2f}%")
    m_b3.metric("Blended Ash (%)", f"{blended_dict['Ash']:.2f}%")
    m_b4.metric("Blended Feed Cost", f"${blended_cost_t:.2f}/t")

    df_comp = pd.DataFrame(comp_rows)
    fig_blend_bar = go.Figure()
    fig_blend_bar.add_trace(go.Bar(name=feed_a, x=df_comp["Property"], y=df_comp[feed_a]))
    fig_blend_bar.add_trace(go.Bar(name=feed_b, x=df_comp["Property"], y=df_comp[feed_b]))
    fig_blend_bar.add_trace(go.Bar(name="Blended", x=df_comp["Property"], y=df_comp["Blended"]))
    fig_blend_bar.update_layout(
        barmode="group",
        title="Feedstock Properties Comparison",
        yaxis_title="Percentage (%)",
        height=360,
    )
    st.plotly_chart(fig_blend_bar, use_container_width=True)
    st.dataframe(df_comp, use_container_width=True)

with tab_trouble:
    st.subheader("Interactive Operator Troubleshooting Copilot")
    symptom_choice = st.selectbox(
        "Select Observed Reactor / Process Symptom",
        options=list(TROUBLESHOOTING_PLAYBOOK.keys()),
        format_func=lambda k: TROUBLESHOOTING_PLAYBOOK[k]["symptom_label"],
    )
    play = TROUBLESHOOTING_PLAYBOOK[symptom_choice]

    daily_feed_kg = feed_rate_tph * 1000.0 * 24.0
    avg_price_kg = ((bio_oil_price + biochar_price) / 2.0) / 1000.0
    lost_kg_day = daily_feed_kg * (max(pred_liquid, 1.0) / 100.0) * play["estimated_loss_fraction"]
    loss_usd_day = lost_kg_day * avg_price_kg

    st.metric(
        "Estimated Daily Financial Loss (If Unresolved)",
        f"${loss_usd_day:,.2f}/day",
        delta=f"-{lost_kg_day:,.1f} kg/day impact",
        delta_color="inverse",
    )

    st.markdown("### Chemical / Engineering Root Cause")
    st.info(play["chemical_engineering_cause"])

    st.markdown("### Ordered Corrective Actions")
    for step_txt in play["remedy_steps"]:
        st.write(step_txt)

with tab_twin:
    st.subheader("24-Hour Plant Shift Digital Twin Simulator")
    tw1, tw2, tw3 = st.columns(3)
    with tw1:
        max_safe_t = st.number_input("Max Safe Reactor Temp (C)", min_value=450.0, max_value=950.0, value=620.0, step=10.0)
        corr_t = st.number_input("Control Setpoint Recovery Temp (C)", min_value=350.0, max_value=800.0, value=520.0, step=10.0)
    with tw2:
        t_noise = st.number_input("Temp Fluctuation Std Dev (C)", min_value=0.0, max_value=80.0, value=18.0, step=2.0)
        m_noise = st.number_input("Moisture Fluctuation Std Dev (%)", min_value=0.0, max_value=15.0, value=1.5, step=0.5)
    with tw3:
        spike_delta = st.number_input("Excursion Spike Magnitude (C)", min_value=0.0, max_value=300.0, value=140.0, step=10.0)
        sim_seed = st.number_input("Simulation Seed", min_value=0, max_value=9999, value=42, step=1)

    if st.button("Simulate 24-Hour Shift", type="primary"):
        rng = np.random.default_rng(int(sim_seed))
        spike_hours = [9, 17]
        sim_records = []
        alerts = []

        for hr in range(24):
            raw_t = float(temp) + float(rng.normal(0.0, t_noise))
            if hr in spike_hours:
                raw_t += float(spike_delta)

            m_val = float(np.clip(float(moisture) + float(rng.normal(0.0, m_noise)), 0.0, 80.0))
            intervened = False
            app_t = raw_t
            if raw_t > max_safe_t:
                app_t = float(corr_t)
                intervened = True
                alerts.append(
                    f"Hour {hr:02d}: Temperature excursion ({raw_t:.1f} C > {max_safe_t:.1f} C) -> "
                    f"Control system intervened and stabilized at {app_t:.1f} C."
                )

            p_step = base_params_dict.copy()
            p_step["Temperature (C )"] = app_t
            p_step["Moisture (%)"] = m_val

            pred_s = predict_yields_from_dict(p_step)
            feed_kg_hr = feed_rate_tph * 1000.0
            oil_kg_hr = feed_kg_hr * (pred_s["bio_oil_yield"] / 100.0)
            char_kg_hr = feed_kg_hr * (pred_s["biochar_yield"] / 100.0)
            tot_kg_hr = oil_kg_hr + char_kg_hr

            rev_hr = (oil_kg_hr * (bio_oil_price / 1000.0)) + (char_kg_hr * (biochar_price / 1000.0))
            cost_hr = feed_rate_tph * econ_model.get_total_opex_per_t_feed()
            prof_hr = rev_hr - cost_hr

            sim_records.append({
                "Hour": hr,
                "Raw Temp (C)": round(raw_t, 1),
                "Applied Temp (C)": round(app_t, 1),
                "Moisture (%)": round(m_val, 2),
                "Control Intervened": intervened,
                "Bio-Oil (kg/hr)": round(oil_kg_hr, 2),
                "Biochar (kg/hr)": round(char_kg_hr, 2),
                "Total Output (kg/hr)": round(tot_kg_hr, 2),
                "Hourly Profit ($/hr)": round(prof_hr, 2),
            })

        df_sim = pd.DataFrame(sim_records)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("24h Total Output", f"{df_sim['Total Output (kg/hr)'].sum():,.0f} kg")
        s2.metric("24h Bio-Oil Produced", f"{df_sim['Bio-Oil (kg/hr)'].sum():,.0f} kg")
        s3.metric("24h Net Profit", f"${df_sim['Hourly Profit ($/hr)'].sum():,.0f}")
        s4.metric("Control Interventions", f"{len(alerts)}")

        if alerts:
            st.markdown("### Control System Intervention Log")
            for msg in alerts:
                st.warning(msg)
        else:
            st.info("No thermal excursions exceeded the safety threshold during this 24-hour shift.")

        fig_mpl, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
        ax1.plot(df_sim["Hour"], df_sim["Total Output (kg/hr)"], marker="o", label="Total Output (kg/hr)")
        ax1.plot(df_sim["Hour"], df_sim["Bio-Oil (kg/hr)"], linestyle="--", marker="s", label="Bio-Oil (kg/hr)")
        ax1.set_ylabel("Production (kg/hr)")
        ax1.set_title("24-Hour Shift Digital Twin: Output & Profit")
        ax1.legend(loc="best")
        ax1.grid(True, alpha=0.3)

        ax2.plot(df_sim["Hour"], df_sim["Hourly Profit ($/hr)"], marker="^", color="green", label="Hourly Profit ($/hr)")
        interv_df = df_sim[df_sim["Control Intervened"]]
        if not interv_df.empty:
            ax2.scatter(
                interv_df["Hour"],
                interv_df["Hourly Profit ($/hr)"],
                color="red",
                s=80,
                zorder=5,
                label="Control Intervention",
            )
        ax2.set_xlabel("Shift Hour (0 - 23)")
        ax2.set_ylabel("Profit ($/hr)")
        ax2.legend(loc="best")
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_mpl)

        st.dataframe(df_sim, use_container_width=True)

st.markdown("---")
st.success(f"Model architecture loaded successfully: {best_algo} (Independent Dual-Model Pipeline)")
