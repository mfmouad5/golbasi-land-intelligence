"""Offline Folium map rendered by a small local Streamlit event bridge."""
import json

from branca.element import Element, MacroElement, Template
import folium
import shapely as sh
import streamlit.components.v1 as components

from .core import STAGE
from .tiles import tile_url


component = components.declare_component("golbasi_map", path=str(STAGE/"webgis/component"))


class _Selection(MacroElement):
    _template = Template("""
    {% macro script(this, kwargs) %}
    const golbasiMap = {{this._parent.get_name()}};
    window.golbasiMap = golbasiMap;
    const online = {{this.online}};
    if (online) online.on("tileerror", () => {
      if (document.getElementById("osm-unavailable")) return;
      const control=L.control({position:"bottomleft"});
      control.onAdd=()=>{const el=L.DomUtil.create("div","golbasi-north");el.id="osm-unavailable";
        el.textContent="Online basemap unavailable · local layers available";return el;};
      control.addTo(golbasiMap);
    });
    const reset=L.control({position:"topright"});
    reset.onAdd=()=>{const b=L.DomUtil.create("button","golbasi-north"); b.textContent="Reset extent";
       L.DomEvent.disableClickPropagation(b);b.onclick=()=>golbasiMap.fitBounds({{this.bounds | tojson}},{padding:[18,16]});return b;};
    reset.addTo(golbasiMap);
    document.addEventListener("click", e=>{
      const label=e.target.closest("[data-observation]");
      if(label){e.preventDefault();golbasiSelect({lat:Number(label.dataset.lat),lng:Number(label.dataset.lon)},label.dataset.observation);}
    });
    L.control.scale({imperial:false}).addTo(golbasiMap);
    golbasiMap.attributionControl.setPrefix(false);
    const orientation = L.control({position:"topright"});
    orientation.onAdd = () => {
      const item = L.DomUtil.create("div","golbasi-north");
      item.textContent = "↑ N";
      item.setAttribute("aria-label","Map north");
      return item;
    };
    orientation.addTo(golbasiMap);
    function golbasiSelect(latlng, listing) {
        window.parent.postMessage({type:"golbasi:selection",value:{lat:latlng.lat,lon:latlng.lng,
          listing:listing,zoom:golbasiMap.getZoom(),event:Date.now()}}, window.parent.location.origin);
    }
    golbasiMap.on("click", e => golbasiSelect(e.latlng,null));
    {% for marker, label, popup in this.markers %}
    {% if popup %} {{marker}}.bindPopup({{popup|tojson}}, {maxWidth:230}); {% endif %}
    {{marker}}.on("click", e => {
      L.DomEvent.stopPropagation(e);
      {% if label %} golbasiSelect(e.latlng, {{label | tojson}}); {% endif %}
    });
    {% endfor %}
    {% endmacro %}
    """)

    def __init__(self, markers, bounds, online):
        super().__init__()
        self.markers, self.bounds, self.online = markers, bounds, online or "null"


def build_map(district, version, scenario, kind="tl", mode="full", classification="all",
              point=None, zoom=None, listings=None, support=False, hide_surface=False, opacity=.8, online=False, sentinel=False, boundary=True, context=None, theme="light"):
    left,bottom,right,top = district.bounds
    center = point or ((bottom+top)/2,(left+right)/2)
    fmap = folium.Map(location=center, tiles=None, zoom_start=zoom or 10, min_zoom=8, max_zoom=17,
                      control_scale=False, zoom_snap=.25, zoom_delta=.5, prefer_canvas=True, zoom_control=True,
                      max_bounds=True, min_lat=bottom-.35, max_lat=top+.35,
                      min_lon=left-.35, max_lon=right+.35)
    fmap.default_js = [("leaflet","/geo/assets/leaflet/leaflet.js")]
    fmap.default_css = [("leaflet_css","/geo/assets/leaflet/leaflet.css")]
    dark = theme=="dark"
    fmap.get_root().header.add_child(Element(
        '<meta name="referrer" content="strict-origin-when-cross-origin">' +
        ("<style>html .leaflet-container{background:#111c2d!important;color:#f1f5f9}.golbasi-north{background:#182639!important;color:#f1f5f9!important;border-color:#375063!important}.leaflet-popup-content-wrapper,.leaflet-tooltip,.leaflet-bar a{background:#182639!important;color:#f1f5f9!important}</style>" if dark else "") +
        ("<style>@media(prefers-color-scheme:dark){html .leaflet-container{background:#111c2d!important;color:#f1f5f9}.golbasi-north,.leaflet-bar a,.leaflet-tooltip{background:#182639!important;color:#f1f5f9!important}}</style>" if theme=="system" else "") +

        "<style>.leaflet-container{background:#e9f0e9!important;font:12px system-ui;color:#233630}"
        ".golbasi-north{font-weight:700;background:#f8fbf5;padding:4px 8px;border:1px solid #cddbd2;border-radius:5px}.leaflet-tooltip{border-radius:5px}.leaflet-control-attribution{font-size:10px}</style>"))
    bounds = [[bottom,left],[top,right]]
    if point is None:
        fmap.fit_bounds(bounds,padding=(22,16),max_zoom=11)
    online_id=None
    if online:
        layer=folium.TileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
          attr='© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>',
          bounds=bounds,no_wrap=True,max_zoom=17,control=False,keep_buffer=1).add_to(fmap)
        online_id=layer.get_name()
    if sentinel:
        folium.TileLayer(tile_url(version,scenario,"sentinel","full"),
             attr="Copernicus Sentinel-2 · 18 December 2026",bounds=bounds,no_wrap=True,max_zoom=17,control=False).add_to(fmap)
    local = tile_url(version,scenario,kind,mode,classification)
    if not hide_surface:
        folium.TileLayer(local, attr="Gölbaşı project · © OpenStreetMap contributors (ODbL)",
                         bounds=bounds,no_wrap=True,max_zoom=17,opacity=opacity,control=False).add_to(fmap)
    if support and not hide_surface:
        folium.TileLayer(tile_url(version,scenario,"support",mode), attr="Local support diagnostics",
                         bounds=bounds,no_wrap=True,max_zoom=17,opacity=.62,control=False).add_to(fmap)
    for layer, style in (context or []):
        folium.GeoJson(layer,style_function=lambda _, s=style:s,
            marker=folium.CircleMarker(radius=3,color=style["color"],fill=True)).add_to(fmap)
    if boundary:
        folium.GeoJson(json.loads(sh.to_geojson(district)), style_function=lambda _:{
            "color":"#b5eee9" if dark else "#193648","weight":1.8,"fillOpacity":0,"interactive":False}).add_to(fmap)
    markers = []
    if listings is not None:
        from html import escape
        for (lat, lon), group in listings.groupby(["latitude","longitude"],sort=False):
            entries=list(group.itertuples())
            label=entries[0].listing
            marker_colour=getattr(entries[0],"colour","#af6c2c")
            tooltip=label if len(entries)==1 else f"{len(entries)} observations at this pin"
            node=folium.CircleMarker((lat,lon),radius=5 if len(entries)==1 else 8,color="#142a35",fill=True,
                                    weight=1.2,fill_color=marker_colour,fill_opacity=.95,
                                    bubbling_mouse_events=False,tooltip=tooltip).add_to(fmap)
            links=None
            if len(entries)>1:
                links="<br>".join(f'<button data-observation="{escape(r.listing)}" data-lat="{lat}" data-lon="{lon}">{escape(r.listing)}</button>'
                                  for r in entries)
            markers.append((node.get_name(),label if len(entries)==1 else None,links))
    if point:
        folium.CircleMarker(point,radius=6,weight=2,color="#ffffff",fill=True,
                            fill_color="#102c23",fill_opacity=1,interactive=False).add_to(fmap)
    _Selection(markers,bounds,online_id).add_to(fmap)
    return fmap.get_root().render()


def map_widget(district, *, key, height=540, **kwargs):
    return component(html=build_map(district,**kwargs),height=height,key=key,default=None)
