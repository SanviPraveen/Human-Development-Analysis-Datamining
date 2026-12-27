import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Human Development Atlas", page_icon="🌍", layout="wide")

st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#102A43,#0F766E);color:#fff;padding:2rem;border-radius:14px;margin-bottom:1.2rem}
.hero h1{color:#fff;margin:0;padding:0;font-size:2.3rem}
.hero p{margin:.5rem 0 0;opacity:.85}
[data-testid="stMetric"]{background:#fff;color:#132A3A;border-left:5px solid #0F766E;border-radius:8px;padding:.8rem 1rem}
[data-testid="stMetric"] *{color:#132A3A}
</style>
<div class="hero"><h1>Human Development Atlas</h1>
<p>Explore how countries live, learn and earn, using data mining and data warehousing</p></div>
""", unsafe_allow_html=True)

SCALE = ["#D1495B", "#EDAE49", "#66A182", "#0F766E"]
FEATURES = {
    "Life_Expectancy": "Life expectancy",
    "Expected_Years_Schooling": "Expected schooling",
    "Mean_Years_Schooling": "Mean schooling",
    "GNI_Per_Capita": "GNI per capita",
}

@st.cache_data
def load_data():
    return tuple(pd.read_csv(p) for p in [
        "datasets/human_development_master.csv",
        "datasets/human_development_trends.csv",
        "mining/outputs/country_clusters.csv",
        "mining/outputs/association_rules.csv",
        "mining/outputs/decision_tree_predictions.csv",
    ])

master, trends, clusters, rules, predictions = load_data()
countries = sorted(master["Country"].dropna().unique())

def download(df, name):
    st.download_button("Download this table (CSV)", df.to_csv(index=False), name, "text/csv")

def default(names):
    return [c for c in ["India", "China", "United States"] if c in names]

page = st.sidebar.radio("Explore", ["Overview", "Compare countries", "Trends",
                                    "Clusters", "Association rules", "Decision tree"])

if page == "Overview":
    hdi = master.dropna(subset=["HDI_Value"])
    best, worst = hdi.loc[hdi["HDI_Value"].idxmax()], hdi.loc[hdi["HDI_Value"].idxmin()]
    a, b, c, d = st.columns(4)
    a.metric("Countries", hdi["Country"].nunique())
    b.metric("Average HDI", f"{hdi['HDI_Value'].mean():.3f}")
    c.metric(f"Highest: {best['Country']}", f"{best['HDI_Value']:.3f}")
    d.metric(f"Lowest: {worst['Country']}", f"{worst['HDI_Value']:.3f}")

    st.subheader("World map of human development")
    fig = px.choropleth(hdi, locations="Country", locationmode="country names",
                        color="HDI_Value", color_continuous_scale=SCALE,
                        projection="natural earth")
    fig.update_layout(height=500, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        order = st.radio("Ranking", ["Top", "Bottom"], horizontal=True)
        n = st.slider("How many countries", 5, 30, 10)
        ranked = hdi.nlargest(n, "HDI_Value") if order == "Top" else hdi.nsmallest(n, "HDI_Value")
        fig = px.bar(ranked, x="HDI_Value", y="Country", orientation="h",
                     color="HDI_Value", color_continuous_scale=SCALE, range_color=[0.3, 1])
        fig.update_layout(yaxis=dict(autorange="reversed"), height=max(400, n * 24), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("**How HDI is spread**")
        st.plotly_chart(px.histogram(hdi, x="HDI_Value", nbins=20,
                        color_discrete_sequence=["#0F766E"]), use_container_width=True)

elif page == "Compare countries":
    st.header("Compare countries")
    picked = st.multiselect("Pick up to 4 countries", countries,
                            default=default(countries), max_selections=4)
    if not picked:
        st.info("Pick at least one country to start comparing.")
    else:
        # percentile rank puts years and income on the same 0-100 scale
        base = master.drop_duplicates("Country").set_index("Country")
        pct = base[list(FEATURES)].rank(pct=True) * 100
        fig = go.Figure()
        for name in picked:
            v = pct.loc[name].tolist()
            labels = list(FEATURES.values())
            fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=labels + labels[:1],
                                          fill="toself", name=name, opacity=.7))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=480)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Each axis shows the percentage of countries at or below that value.")
        table = base.loc[picked].reset_index()
        st.dataframe(table, use_container_width=True, hide_index=True)
        download(table, "comparison.csv")

elif page == "Trends":
    st.header("Trends over time")
    t = trends.copy()
    t["Year"] = pd.to_numeric(t["Year"], errors="coerce")
    t["HDI_Value"] = pd.to_numeric(t["HDI_Value"], errors="coerce")
    t = t.dropna(subset=["Country_UNDP", "Year", "HDI_Value"])
    t["Year"] = t["Year"].astype(int)
    names = sorted(t["Country_UNDP"].unique())
    picked = st.multiselect("Countries", names, default=default(names))
    low, high = int(t["Year"].min()), int(t["Year"].max())
    years = st.slider("Years", low, high, (low, high)) if low < high else (low, high)
    data = t[t["Country_UNDP"].isin(picked) & t["Year"].between(*years)].sort_values("Year")
    if data.empty:
        st.warning("No data for this selection. Add a country or widen the years.")
    else:
        st.plotly_chart(px.line(data, x="Year", y="HDI_Value", color="Country_UNDP",
                                markers=True), use_container_width=True)
        cols = st.columns(len(picked))
        for col, name in zip(cols, picked):
            s = data[data["Country_UNDP"] == name]["HDI_Value"]
            if len(s):
                col.metric(name, f"{s.iloc[-1]:.3f}", f"{s.iloc[-1] - s.iloc[0]:+.3f}")
        download(data[["Country_UNDP", "Year", "HDI_Value"]], "trends.csv")

elif page == "Clusters":
    st.header("K-Means country clusters")
    cd = clusters.copy()
    # name clusters by their average HDI, since K-Means numbering is arbitrary
    means = cd.groupby("Cluster")["HDI_Value"].mean().sort_values()
    levels = ["Lower", "Medium", "Higher"] if len(means) == 3 else [f"Level {i+1}" for i in range(len(means))]
    cd["Group"] = cd["Cluster"].map(dict(zip(means.index, levels)))
    shown = st.multiselect("Show groups", levels, default=levels)
    focus = st.selectbox("Find a country", ["None"] + sorted(cd["Country"].unique()))
    view = cd[cd["Group"].isin(shown)]
    fig = px.scatter(view, x="PCA1", y="PCA2", color="Group", hover_name="Country",
                     hover_data=["HDI_Value", "GDP_Per_Capita"],
                     category_orders={"Group": levels}, color_discrete_sequence=SCALE)
    if focus != "None":
        p = cd[cd["Country"] == focus]
        fig.add_trace(go.Scatter(x=p["PCA1"], y=p["PCA2"], mode="markers+text", text=[focus] * len(p),
                                 textposition="top center", name="Selected",
                                 marker=dict(size=20, symbol="star", color="#102A43")))
    st.plotly_chart(fig, use_container_width=True)
    for col, level, cid in zip(st.columns(len(levels)), levels, means.index):
        col.metric(f"{level}: average HDI {means[cid]:.3f}", f"{(cd['Cluster'] == cid).sum()} countries")
    table = view[["Country", "Group", "HDI_Value", "GDP_Per_Capita"]]
    st.dataframe(table, use_container_width=True, hide_index=True)
    download(table, "clusters.csv")

elif page == "Association rules":
    st.header("Apriori association rules")
    a, b, c = st.columns(3)
    sup = a.slider("Minimum support", 0.0, 1.0, 0.0, 0.01)
    conf = b.slider("Minimum confidence", 0.0, 1.0, 0.5, 0.01)
    lift = c.slider("Minimum lift", 0.0, float(rules["lift"].max()), 1.0)
    word = st.text_input("Search rules", placeholder="Type an indicator name")
    r = rules[(rules["support"] >= sup) & (rules["confidence"] >= conf) & (rules["lift"] >= lift)]
    if word:
        text = r.select_dtypes(exclude="number").astype(str).agg(" ".join, axis=1) if len(r) else pd.Series(dtype=str)
        r = r[text.str.contains(word, case=False, regex=False)] if len(r) else r
    r = r.sort_values("lift", ascending=False)
    st.metric("Matching rules", len(r))
    if r.empty:
        st.info("No rules match. Lower a slider or change the search.")
    else:
        st.plotly_chart(px.scatter(r.head(100), x="support", y="confidence", size="lift", color="lift",
                        color_continuous_scale="Teal",
                        hover_data=[x for x in ["antecedents", "consequents"] if x in r]),
                        use_container_width=True)
        st.dataframe(r, use_container_width=True, hide_index=True)
        download(r, "rules.csv")

else:
    st.header("Decision tree results")
    st.metric("Model accuracy", "74.36%")
    t1, t2, t3 = st.tabs(["Feature importance", "Confusion matrix", "Predictions"])
    with t1:
        path = "mining/outputs/decision_tree_feature_importance.csv"
        if os.path.exists(path):
            imp = pd.read_csv(path).sort_values("Importance")
            st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h",
                            color_discrete_sequence=["#0F766E"]), use_container_width=True)
        else:
            st.info("Feature importance file not found.")
    with t2:
        path = "mining/outputs/decision_tree_confusion_matrix.png"
        if os.path.exists(path):
            st.image(path, width=600)
        else:
            st.info("Confusion matrix image not found.")
    with t3:
        st.dataframe(predictions, use_container_width=True, hide_index=True)
        download(predictions, "predictions.csv")

st.divider()
st.caption("Human Development Pattern Analysis. Data Mining and Data Warehousing project.")