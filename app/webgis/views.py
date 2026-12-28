"""Integrated Step 7 analytical modules, separate from the approved model backend."""
from html import escape
import json
import os

import altair as alt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st

from .cartography import (ASSESSMENT_COLOURS, ASSESSMENT_NAMES, INDEX_COLOURS, INDEX_LABELS,
                          INDEX_NAMES, PRICE_COLOURS, price_limits)
from .core import LABELS, SCENARIOS, STEP5
from .evidence_data import BANDS, FEATURES, LAYERS, dictionary, model_tables, vector_layer
from .grid_search import search


def legend(colours, items, label):
    keys="".join(f'<span class="gi-chip"><i class="gi-dot" style="background:{c}"></i>{escape(s)}</span>'
                 for c,s in zip(colours,items))
    st.markdown(f'<div class="gi-legend"><b>{escape(label)}</b><br>{keys}</div>',unsafe_allow_html=True)


def map_legend(kind):
    if kind in ("index","fixed"):
        legend(INDEX_COLOURS,[f"{n} {r}" for n,r in zip(INDEX_NAMES,INDEX_LABELS)],"Price index · transparent = NoData")
    elif kind=="tl":
        low,high=price_limits()
        colors=",".join(PRICE_COLOURS)
        scale="".join(f"<span>{v:,.0f}</span>" for v in np.linspace(low,high,5))
        st.markdown(f'<div class="gi-legend"><b>Predicted unit asking price · TL/m²</b>'
                    f'<div style="height:12px;border-radius:3px;background:linear-gradient(to right,{colors})"></div>'
                    f'<div style="display:flex;justify-content:space-between">{scale}</div>'
                    'Shared p05–p95 colour limits across profiles · values outside limits use end colours · transparent = NoData</div>',
                    unsafe_allow_html=True)


def use_click(event):
    if event:
        st.session_state["chosen_location"]=(event["lat"],event["lon"])
        st.session_state["chosen_listing"]=event.get("listing")


def inputs_at(backend, loc):
    lat,lon=loc
    st.caption(f"WGS84 {lat:.6f}° N, {lon:.6f}° E")
    return backend.point(lon,lat)


@st.cache_data(show_spinner=False)
def aggregate_training():
    evidence=json.loads((STEP5/"overview.json").read_text())
    hist={name:pd.DataFrame(items) for name,items in evidence["histograms"].items()}
    return evidence["shape"],evidence["policy"],hist,pd.DataFrame(evidence["zoning_counts"])


def overview(theme):
    st.header("Overview")
    shape,policy,hist,zones=aggregate_training()
    grid=json.loads((STEP5/"coverage_summary.json").read_text())["coverage_support_counts"]
    model=json.loads((STEP5/"model_summary.json").read_text())
    fields=[("Approved observations",shape[0]),("Prepared predictors",len(policy["baseline"])),
            ("Selected predictors",len(model["selected_predictors"])),("Grid resolution","30 m"),
            ("Complete cells / profile",f"{grid['eligible']:,}"),("Conservative cells",f"{grid['conservative']:,}")]
    for start in range(0,len(fields),3):
        for col,(label,value) in zip(st.columns(3),fields[start:start+3]):
            col.metric(label,value)
    a,b=st.columns([1,1])
    a.image(STEP5.parent/"figures/02-interactive-gis-map.png",caption="Public demonstration of the district valuation surface")
    b.markdown("#### Gölbaşı, Ankara")
    b.write(f"{len(BANDS)} GEE measurements · {len(LAYERS)} OSM accessibility predictors · 5 parcel attributes.")
    b.write("Random Forest, XGBoost and LightGBM evaluated. The selected LightGBM uses a logarithmic target.")
    b.dataframe(zones,width="stretch")
    c,d=st.columns(2)
    for col,key,label in [(c,"unit_tl_m2","Observed asking · TL/m²"),(d,"parcel_area_m2","Parcel area · m²")]:
        col.markdown(f"**{label}**")
        col.bar_chart(hist[key],x="Start",y="Listings",color="#0F766E")
    pooled,_,_=model_tables()
    st.dataframe(pooled.set_index("arm").loc[["nested_selector",model["selected_arm"],"median_baseline"],
                ["r2","rmse_tl_m2","mae_tl_m2"]].rename(index={"nested_selector":"Nested model selection",
                model["selected_arm"]:"Selected configuration · held-out","median_baseline":"Training median baseline"}))
    st.warning("The model estimates asking prices. Pins are provisional, spatial generalization is modest, and the sample is 11 listings short of 300.")


def mapping(ctx,index_only=False):
    st.header("Land Price Index" if index_only else "Interactive GIS Map")
    cols=st.columns([1.25,1,1,1])
    with cols[0]:
        profile=ctx.profile("Reference parcel","price-profile")
    measure=cols[1].selectbox("Map measure",["Scenario index","Fixed-baseline index"] if index_only else
                             ["Predicted unit price","Scenario index","Fixed-baseline index"])
    mask=cols[2].selectbox("Coverage",["Complete","Conservative"])
    kind={"Predicted unit price":"tl","Scenario index":"index","Fixed-baseline index":"fixed"}[measure]
    classes=["All","Low","Middle","High"] if kind=="tl" else ["All",*INDEX_NAMES]
    value=cols[3].selectbox("Mapped value class",classes)
    classification={"Below median":"below","Median tier":"middle","Above median":"above"}.get(value,value.lower())
    ctx.describe(profile)
    med,fixed=ctx.version.medians(profile)
    st.caption(f"Scenario median {med:,.2f} TL/m² · Fixed baseline median {fixed:,.2f} TL/m² · 30 m grid.")
    with st.expander("Layers and map appearance", expanded=False):
        a,b,c=st.columns(3)
        opacity=a.slider("Raster opacity",0.,1.,.80,.05)
        boundary=b.checkbox("District boundary",True)
        support=c.checkbox("Training-support overlay",False)
        a,b,c=st.columns(3)
        online=a.checkbox("Optional online basemap — OpenStreetMap",False)
        sentinel=b.checkbox("Sentinel-2 imagery · 18 Dec 2026",False)
        if online:
            st.caption("Only the visible map uses online tiles. Local layers remain available if the connection fails.")
    map_legend(kind)
    if support:
        st.caption("Support overlay: green retained · amber coverage or applicability flag · red unavailable.")
    mode="safe" if mask=="Conservative" else "full"
    if mode=="full":
        st.caption("Complete coverage retains eligible estimates in weak-support areas.")
    with st.spinner("Loading local map layers…"):
        event=ctx.map("index-map" if index_only else "main-map",scenario=profile,kind=kind,mode=mode,
                      classification=classification,support=support,opacity=opacity,
                      boundary=boundary,online=online,sentinel=sentinel)
    use_click(event)
    loc=st.session_state.get("chosen_location")
    if loc:
        try:
            x=inputs_at(ctx.backend,loc)
            prediction=ctx.backend.estimate(loc[1],loc[0],ctx.parcel(profile),profile,ctx.version)
            ctx.result(prediction,"Reference parcel at selected point")
            with st.expander("Point inputs and extracted spatial measurements"):
                st.dataframe(pd.Series({k:x[k] for k in (*BANDS,*LAYERS.values())},name="Value").to_frame())
        except ValueError as e:
            st.warning(str(e))
    if index_only:
        st.info("Scenario index uses that profile’s complete district median. Fixed-baseline comparisons use the complete baseline median across profiles. Conservative masking preserves the denominator.")
        src=ctx.version.gis/f"{profile}_valuation.tif"
        counts=index_distribution(src,kind,mode)
        st.bar_chart(pd.DataFrame({"Class":INDEX_NAMES,"Cells":counts}),x="Class",y="Cells",color="#0F766E")
        if os.environ.get("GOLBASI_MAP_TRANSPORT") != "streamlit":
            st.download_button("Download scenario GeoTIFF",src.read_bytes(),file_name=src.name,
                               mime="image/tiff",on_click="ignore")


@st.cache_data(max_entries=18,show_spinner=False)
def index_distribution(src,kind,mode):
    from .cartography import index_class
    n=np.zeros(5,dtype=np.int64)
    with rasterio.open(src) as dataset:
        b=(3 if kind=="index" else 5)+(mode=="safe")
        for _,w in dataset.block_windows(b):
            v=dataset.read(b,window=w,masked=True).compressed()
            n+=np.bincount(index_class(v),minlength=5)
    return n


def dataset(ctx):
    st.header("Dataset Explorer")
    shape,_,_,zones=aggregate_training()
    st.info(f"Approved dataset: {shape[0]} observations and {shape[1]} fields. Public access is limited to district-wide aggregates.")
    st.dataframe(zones,hide_index=True)
    st.dataframe(pd.DataFrame(dictionary()).T)


def feature(ctx):
    st.header("GIS Feature Explorer")
    sets={"Remote sensing and terrain · GEE":BANDS,"Accessibility · OpenStreetMap":tuple(LAYERS.values()),
          "Parcel attributes":FEATURES[:5]}
    kind=st.radio("Predictor group",list(sets),horizontal=True)
    name=st.selectbox("Predictor",sets[kind])
    details=dictionary()[name]
    policy=aggregate_training()[1]
    st.subheader(name)
    st.write(details["Description"])
    st.caption(f"{details['Source and period']} · unit: {details['Unit']}")
    if name in BANDS:
        st.write("30 m aligned processing grid. The display shows source pixels; point values are 150 m fractional valid-area means.")
    elif name in LAYERS.values():
        st.write("Distances in EPSG:32636 are to nearest true approved geometry; vectors have no native pixel grid.")
    else:
        st.write("Advertised parcel input. Individual or reference assumptions are entered explicitly.")
    if name not in policy["prespecified_reduced_sensitivity"]:
        st.warning("Excluded from the selected model · "+policy["reduced_exclusions"].get(name,"Fixed reduced feature policy."))
    else:
        st.success("Included in the selected 19-predictor pipeline.")
    summary=json.loads((STEP5/"feature_coverage.json").read_text())[name]
    cover=f" · minimum weighted training coverage {summary['minimum_coverage']:.2%}" if name in BANDS else ""
    st.caption(f"{summary['available']} observations available · {summary['missing']} missing{cover}")
    layers=[]
    if name in LAYERS.values():
        code=next(k for k,v in LAYERS.items() if v==name)
        layers=[(vector_layer(ctx.backend,code),{"color":"#16A398","weight":2,"fillOpacity":.25})]
    event=ctx.map("feature-map",scenario=SCENARIOS["baseline"],kind=name if name in BANDS else "tl",
                  hide_surface=name not in BANDS,context=layers,height=470)
    use_click(event)
    loc=st.session_state.get("chosen_location")
    if loc and name in (*BANDS,*LAYERS.values()):
        try:
            values=inputs_at(ctx.backend,loc)
            st.metric(f"Extracted {name} · {details['Unit']}",f"{values[name]:,.4g}")
            if name in BANDS: st.caption(f"Valid buffer coverage {values['gee_valid_fraction_'+name]:.2%}")
        except ValueError as e:
            st.warning(str(e))
    elif name in FEATURES[:5]:
        st.dataframe(pd.DataFrame(SCENARIOS["parcel_profiles"])[["id",name]],hide_index=True)


def land_search(ctx):
    st.header("Land Search")
    st.info("Grid locations represent hypothetical reference parcels. They do not identify advertised properties.")
    a,b,c=st.columns(3)
    with a: profile=ctx.profile("Reference scenario and area","grid_profile")
    budget=b.number_input("Maximum modeled total · TL",min_value=0,value=0,step=100000)
    unit=c.number_input("Maximum predicted · TL/m²",min_value=0,value=0,step=500)
    a,b,c=st.columns(3)
    mask=a.selectbox("Grid coverage",["Complete","Conservative"])
    category=b.selectbox("Index category",["All",*INDEX_NAMES])
    local=c.checkbox("Only conservative support")
    ctx.describe(profile)
    st.caption("0 means no price limit. Search uses the approved Step 6 grid and reference area.")
    which=None if category=="All" else INDEX_NAMES.index(category)
    size=25
    page=st.number_input("Results page",min_value=1,max_value=200,step=1,value=1)
    with st.spinner("Querying the local grid…"):
        count,frame=search(profile,mask=="Conservative",budget,unit,which,size,page,local)
    st.caption(f"{count:,} matches · page {page:,} of {min(200,max(1,(count+size-1)//size)):,} · ascending predicted TL/m² · up to 5,000 preview results.")
    if frame.empty:
        st.warning("No results on this page. Change the page or widen the filters.")
        return
    frame=frame.assign(listing=[f"Grid {r.grid_row}/{r.grid_col}" for r in frame.itertuples()])
    answer=st.dataframe(frame[["listing","reference_area_m2","predicted_tl_m2","modeled_total_tl","price_index","conservative"]],
                        hide_index=True,on_select="rerun",selection_mode="single-row",key="grid_table")
    if answer.selection.rows:
        result=frame.iloc[answer.selection.rows[0]]
        st.session_state["grid-search-map_loc"]=(result.latitude,result.longitude)
        st.session_state["chosen_listing"]=result.listing
    event=ctx.map("grid-search-map",scenario=profile,listings=frame,height=440)
    use_click(event)
    chosen=st.session_state.get("chosen_listing")
    if chosen in set(frame.listing):
        row=frame[frame.listing==chosen].iloc[0]
        st.info(f"{chosen} · {row.predicted_tl_m2:,.2f} TL/m² · {row.modeled_total_tl:,.2f} TL · index {row.price_index:.2f}")
