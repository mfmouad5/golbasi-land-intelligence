"""Five-module offline Gölbaşı application, launched through the same-origin gateway."""
import json
from types import SimpleNamespace
import numpy as np

import pandas as pd
import streamlit as st

from webgis.core import (Backend, DISCLAIMER, LABELS, SCENARIOS, STEP5, TITLE,
                         fair_price, result_download)
from webgis.map_view import map_widget
from webgis.evidence_data import model_tables
from webgis import views
from webgis.theme import css

st.set_page_config(page_title="Gölbaşı Land Intelligence | CME434", layout="wide",
                   initial_sidebar_state="auto")
@st.cache_resource
def backend():
    return Backend()


B = backend()
VERSION = B.base
TEAM=["Mouad FADIL","Mamadou Thiandoum","Ezzaldeen SHARAHA","Abdulmalek Alghazawi"]
THEME=st.sidebar.selectbox("Theme",["Light","Dark","System"],index=0)
st.markdown(css(THEME),unsafe_allow_html=True)
PROFILES = {p["id"]:p for p in SCENARIOS["parcel_profiles"]}
BASE = SCENARIOS["baseline"]
PAGES=["Overview","Interactive GIS Map","Dataset Explorer","GIS Feature Explorer",
       "Individual Valuation and Fair Price","Land Search","Scenario Simulator","Land Price Index",
       "Data and Model Management","Scientific Methodology and About"]


def tl(x):
    return f"{x:,.2f}"


def profile_select(label, key):
    return st.selectbox(label,list(PROFILES),format_func=LABELS.get,key=key)


def parcel_defaults(profile):
    return {k:v for k,v in PROFILES[profile].items() if k != "id"}


def explain_profile(profile):
    p = PROFILES[profile]
    st.caption(f"{p['zoning']} · {p['parcel_area_m2']:,} m² · Emsal {p['emsal']:.2f} · Gabari {p['gabari']} m · {p['title_status']}")
    if profile == SCENARIOS["limited_direct_training_support"]:
        st.warning("Compact residential profile: limited direct training support (4 listings, 3 related groups).")


def remembered_map(key, *args, **kwargs):
    point = st.session_state.get(f"{key}_loc")
    map_result = map_widget(*args,key=key,point=point,zoom=st.session_state.get(f"{key}_zoom"),theme=THEME.lower(),**kwargs)
    if map_result and map_result["event"] != st.session_state.get(f"{key}_event"):
        st.session_state[f"{key}_event"] = map_result["event"]
        st.session_state[f"{key}_loc"] = (map_result["lat"],map_result["lon"])
        st.session_state[f"{key}_zoom"] = map_result["zoom"]
        return map_result
    return None


def money_result(result, title="Modeled valuation"):
    st.markdown(f"**{title}**")
    st.caption("Sampled-site support is approximated from the corresponding 30 m grid cell.")
    if "predicted_tl_m2" not in result:
        st.error("No valuation: selected raster coverage is below 95% or required inputs are missing.")
    else:
        a,b,c = st.columns(3)
        a.metric("Asking estimate · TL/m²",tl(result["predicted_tl_m2"]))
        b.metric("Modeled total · TL",tl(result["predicted_total_tl"]))
        c.metric("Fixed-baseline index",f"{result['fixed_baseline_index']:.2f}")
        st.caption(f"Reference-scenario index {result['scenario_reference_index']:.2f} · Approved baseline · {result['model_date_utc'][:10]}")
    notices = []
    if result["predictor_outside_training_range"]:
        notices.append("Predictors outside training range: " + result["out_of_range_predictors"])
    support = result["training_distance_status"]
    if support == "Unavailable":
        notices.append("Sampled-site support unavailable in the corresponding 30 m grid cell")
    elif result["far_from_training_site"]:
        notices.append("Corresponding 30 m grid cell exceeds the 1.48 km sampled-site benchmark")
    if result["raster_partial_coverage"]:
        notices.append("Partial weighted raster coverage")
    if result["osm_selected_query_edge"]:
        notices.append("OSM query-edge uncertainty")
    if notices:
        st.warning(" · ".join(notices))
    st.caption(f"Minimum selected-band coverage {result['raster_weighted_coverage']:.2%} · "
               f"Conservative mask {'passes' if result['conservative_eligible'] else 'excludes this location'}")


def downloads(result, key):
    a,b = st.columns(2)
    a.download_button("Download valuation CSV",result_download(result),"golbasi_valuation.csv","text/csv",key=key+"csv")
    b.download_button("Download valuation GeoJSON",result_download(result,True),"golbasi_valuation.geojson",
                      "application/geo+json",key=key+"geo")


def parcel_widgets(default, prefix):
    a,b,c = st.columns(3)
    result = {}
    for i, (name,label) in enumerate([("zoning","Zoning"),("emsal","Emsal"),("parcel_area_m2","Parcel area · m²"),
                                      ("gabari","Gabari"),("title_status","Title status")]):
        col = (a,b,c)[i%3]
        spec = B.specs[name]
        if spec["type"] == "category":
            choices = spec["training_levels"]
            result[name] = col.selectbox(label,choices,index=choices.index(default[name]),key=prefix+name)
        else:
            result[name] = col.number_input(label,min_value=0.01 if name=="parcel_area_m2" else 0.0,
                                           value=float(default[name]),key=prefix+name)
    return result


def buyer():
    st.header("Individual Valuation and Fair Price")
    profile=profile_select("Index reference profile","buyer_profile")
    event=remembered_map("buyer_map",B.district,version=VERSION.name,scenario=profile,height=320)
    if event:
        st.session_state["chosen_location"]=(event["lat"],event["lon"])
    lat,lon=st.session_state.get("chosen_location",(39.785,32.809))
    starting=parcel_defaults(profile)
    event_key=st.session_state.get("buyer_map_event") or st.session_state.get("explore_map_event") or 0
    key=f"buyer_{profile}_{event_key}"
    with st.form("buyer_form"):
        a,b=st.columns(2)
        lat=a.number_input("Latitude · WGS84",value=float(lat),format="%.6f",step=.0001,key=key+"lat")
        lon=b.number_input("Longitude · WGS84",value=float(lon),format="%.6f",step=.0001,key=key+"lon")
        parcel=parcel_widgets(starting,key)
        a,b=st.columns(2)
        ask=a.number_input("Total asking price · TL",min_value=0.0,value=0.0,step=10000.0,key=key+"asking")
        threshold=b.number_input("Fair-price tolerance · %",min_value=0.0,max_value=100.0,value=15.0,step=1.0)
        submit=st.form_submit_button("Calculate parcel valuation",type="primary")
    if submit:
        st.session_state.pop("buyer_result",None)
        try:
            result=B.estimate(lon,lat,parcel,profile,VERSION)
            if ask>0 and "predicted_tl_m2" in result:
                result.update(fair_price(ask,parcel["parcel_area_m2"],result["predicted_tl_m2"],threshold))
                result["absolute_difference_tl_m2"]=result["asking_tl_m2"]-result["predicted_tl_m2"]
                result["absolute_difference_total_tl"]=ask-result["predicted_total_tl"]
            st.session_state.buyer_result=result
        except ValueError as e:
            st.error(str(e))
    result=st.session_state.get("buyer_result")
    if result and result["model_version"]==VERSION.name:
        money_result(result)
        if "assessment" in result:
            st.info(f"{result['assessment']} · asking {tl(result['asking_tl_m2'])} TL/m² · "
                    f"total {tl(result['asking_total_tl'])} TL · "
                    f"{result['asking_difference_pct']:+.2f}% versus estimate (±{result['threshold_pct']:g}% band).")
        if "absolute_difference_tl_m2" in result:
            st.caption(f"Signed difference: {result['absolute_difference_tl_m2']:+,.2f} TL/m²; "
                       f"{result['absolute_difference_total_tl']:+,.2f} TL total.")
        with st.expander("Extracted features and parcel inputs"):
            vals=B.point(result["longitude"],result["latitude"])
            st.dataframe(pd.Series({k:result[k] if k in result else vals[k] for k in B.specs},name="Value").astype(str))
        downloads(result,"buyer")


def simulator():
    st.header("Scenario Simulator")
    profile=profile_select("Baseline parcel profile","simulation_profile")
    explain_profile(profile)
    mode=st.radio("Scenario input",["Emsal and area","Matched Emsal 0.15 → 0.20","New transport stop","New park"],horizontal=True)
    if mode=="Matched Emsal 0.15 → 0.20":
        profile=BASE
        st.caption("Baseline residential profile · all attributes except Emsal held fixed.")
    if mode=="New park":
        st.info("Park distance is excluded from the verified 19-predictor model. This scenario has no modeled price response.")
        st.caption("A park-responsive model would require separate evaluation and approval.")
        return
    click_target = "Parcel location"
    if mode == "New transport stop":
        click_target = st.radio("Map click sets", ["Parcel location","Proposed stop location"], horizontal=True)
    event=remembered_map("scenario_map",B.district,version=VERSION.name,scenario=profile,height=365)
    if event:
        key = "scenario_stop" if click_target == "Proposed stop location" else "scenario_parcel"
        st.session_state[key]=(event["lat"],event["lon"])
    lat,lon=st.session_state.get("scenario_parcel",st.session_state.get("chosen_location",(39.785,32.809)))
    event_key=st.session_state.get("scenario_map_event") or 0
    with st.form("simulation_form"):
        a,b=st.columns(2)
        lat=a.number_input("Parcel latitude",value=float(lat),format="%.6f",key=f"sim_lat_{event_key}")
        lon=b.number_input("Parcel longitude",value=float(lon),format="%.6f",key=f"sim_lon_{event_key}")
        base=parcel_defaults(profile)
        changed=base.copy()
        stop=None
        a,b=st.columns(2)
        if mode=="Emsal and area":
            changed["emsal"]=a.number_input("Scenario Emsal",min_value=0.0,value=0.30,step=.05)
            changed["parcel_area_m2"]=b.number_input("Scenario area · m²",min_value=1.0,
                                                     value=float(base["parcel_area_m2"]),key=f"sim_area_{profile}")
        elif mode=="Matched Emsal 0.15 → 0.20":
            changed["emsal"]=0.20
        else:
            s_lat,s_lon=st.session_state.get("scenario_stop",(39.790,32.810))
            s_lat=a.number_input("Proposed stop latitude",value=s_lat,format="%.6f",key=f"stop_lat_{event_key}")
            s_lon=b.number_input("Proposed stop longitude",value=s_lon,format="%.6f",key=f"stop_lon_{event_key}")
            stop=(s_lon,s_lat)
        submitted=st.form_submit_button("Compare model responses",type="primary")
    if submitted:
        try:
            first=B.estimate(lon,lat,base,profile,VERSION)
            second=B.estimate(lon,lat,changed,profile,VERSION,stop)
            if stop is not None:
                st.caption(f"Nearest transport: {first['transport_m']:,.0f} m → {second['transport_m']:,.0f} m · Euclidean distance.")
            a,b=st.columns(2)
            with a: money_result(first,"Baseline")
            with b: money_result(second,"Scenario")
            if "predicted_tl_m2" in first and "predicted_tl_m2" in second:
                delta=second["predicted_tl_m2"]-first["predicted_tl_m2"]
                st.success(f"Model response: {delta:+,.2f} TL/m² ({100*delta/first['predicted_tl_m2']:+.2f}%) · "
                           f"{second['fixed_baseline_index']-first['fixed_baseline_index']:+.2f} fixed-baseline index points.")
                st.caption(f"Modeled total difference {second['predicted_total_tl']-first['predicted_total_tl']:+,.2f} TL. "
                           "Scenario responses compare supplied inputs in the fitted model; no causal effect is identified.")
            downloads(second,"scenario")
        except ValueError as e:
            st.error(str(e))


def management():
    st.header("Data and Model Management")
    st.info("The public application serves the approved baseline. Uploads, retraining and version changes are available in the private academic application.")
    st.write("Approved model · LightGBM · 19 predictors · log target")
    st.caption(f"Model date: {VERSION.metadata['model_date_utc'][:10]}")
    st.write("Model SHA-256")
    st.code(VERSION.metadata["model"]["model_sha256"])


def methodology():
    st.header("Scientific Methodology and About")
    metrics=pd.read_csv(STEP5/"model_comparison_pooled.csv").set_index("arm")
    st.subheader("Observed spatial validation")
    st.dataframe(metrics.loc[["nested_selector","LGBM_19_log","median_baseline"],
                             ["r2","rmse_tl_m2","mae_tl_m2"]].rename(columns={
                   "r2":"R²","rmse_tl_m2":"RMSE · TL/m²","mae_tl_m2":"MAE · TL/m²"}),width="stretch")
    folds=pd.read_csv(STEP5/"model_comparison_by_fold.csv")
    st.dataframe(folds.loc[folds.arm=="nested_selector",["fold","n","r2","rmse_tl_m2","mae_tl_m2"]],hide_index=True)
    st.markdown("Five approved outer spatial folds used 5 km blocks, related groups and a 1 km buffer. "
                "Three inner spatial folds isolated tuning and preprocessing. The final fit used all 289 approved listings "
                "and has no independent test set. Negative fold R² and uneven errors limit local generalization.")
    st.subheader("Model interpretation")
    importance=pd.read_csv(STEP5/"shap_importance.csv").head(8).set_index("feature")[["mean_abs_shap"]]
    st.dataframe(importance.rename(columns={"mean_abs_shap":"Held-out mean absolute SHAP · log asking price"}))
    st.caption("Tree SHAP explains the chosen arm on held-out rows. Associations are on the log output scale.")
    st.subheader("Spatial dependence")
    moran=pd.read_csv(STEP5/"global_moran_results.csv")
    st.dataframe(moran[["k","I","p_two_sided","target"]],hide_index=True)
    spatial = json.loads((STEP5/"spatial_summary.json").read_text())
    lisa = spatial["lisa_bh_counts"]
    st.caption(f"Stage 4 LISA at {spatial['unique_sites']} sites after false-discovery-rate adjustment: "
               f"{lisa.get('HH',0)} high–high, {lisa.get('LH',0)} low–high, and {lisa.get('NS',0)} non-significant.")
    st.caption("The raw site-price Moran’s I was 0.385 at k=8 (permutation p=0.0001).")
    st.subheader("Mapping and limitations")
    st.markdown("Approved 30 m EPSG:32636 grid; exact fractional 150 m raster means; true-geometry OSM distances; "
                "minimum 95% valid weighted coverage. Conservative maps also require full raster coverage and no range, "
                "sample-distance or OSM query-edge warning. The 1.48 km rule reflects the 95th percentile of nearest-other-site spacing. "
                "It does not quantify statistical confidence. Listing pins are provisional and the 289 Arsa listings are 11 below the assignment minimum.")
    st.caption("Sources: approved Sentinel-2, VIIRS, SRTM, ESA WorldCover and OSM data · © OpenStreetMap contributors, ODbL.")

    st.subheader("Data collection and reproducibility")
    st.write("Manual collection on 20 December 2026; advertisement dates 21 September–20 December. "
             "Cadastral checks and provisional locations were screened individually. The approved 289 records include unresolved quality flags and two conditional reviews.")
    st.markdown("Model selection used spatially buffered nested validation with a training-median comparator. "
                "The fixed 19-variable LightGBM used the log target and inverse exp without smearing.")
    with st.expander("All candidate scores and selection evidence"):
        st.dataframe(model_tables()[0],hide_index=True)
        st.image(STEP5.parent/"figures/model_comparison.png",caption="Verified out-of-fold model comparison")
    st.caption("Location-level diagnostic charts are available in the private academic workspace.")
    st.subheader("Academic identification")
    st.write(TITLE)
    st.caption("CME434 Geographic Information Systems · Department of Computer Engineering, Karabük University")
    st.write("Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab")
    st.write(", ".join(TEAM))
    st.subheader("Sources and reproducibility")
    st.markdown("Sentinel-2 SR Harmonized, NOAA VIIRS, SRTM, ESA WorldCover, JRC GHSL and "
                "[OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL). "
                "The local launch guide and acceptance report describe reproducing the display from the verified checkpoint.")


def context():
    return SimpleNamespace(theme=THEME, backend=B, version=VERSION,
                           profile=profile_select, parcel=parcel_defaults, describe=explain_profile, result=money_result,
                           map=lambda key,**kwargs:remembered_map(key,B.district,version=VERSION.name,**kwargs))


st.markdown('<div class="gi-identity"><strong>Gölbaşı Land Intelligence</strong><p>'+TITLE+'</p><p>'+
            "CME434 · Karabük University · Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab</p><p>"+
            " · ".join(TEAM)+'</p></div>',unsafe_allow_html=True)
with st.sidebar:
    st.markdown("### Gölbaşı, Ankara")
    st.caption("Public demonstration · hypothetical reference parcels")
    page=st.radio("Workspace",PAGES)
    st.caption(f"Model: Approved baseline · {VERSION.metadata['model_date_utc'][:10]}")
st.caption(DISCLAIMER)
ctx=context()
routes=(lambda:views.overview(THEME),lambda:views.mapping(ctx),lambda:views.dataset(ctx),
        lambda:views.feature(ctx),buyer,lambda:views.land_search(ctx),simulator,
        lambda:views.mapping(ctx,True),management,methodology)
dict(zip(PAGES,routes))[page]()
