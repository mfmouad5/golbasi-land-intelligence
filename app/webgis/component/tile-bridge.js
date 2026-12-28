/* Leaflet window requests ride Streamlit's component channel. */
(() => {
  const fallback = L.TileLayer.prototype.createTile;
  const pending = new Map();
  let flight = null, next = 0, timer;
  const host = window.parent.location.origin;

  function post(type, payload) {
    window.parent.postMessage({type, ...payload}, host);
  }

  function queue() {
    clearTimeout(timer);
    if (pending.size && !flight) timer = setTimeout(request, 70);
  }

  function request() {
    if (flight || !pending.size) return;
    const batch = Array.from(pending.entries()).slice(0, 12);
    for (const [url] of batch) pending.delete(url);
    flight = {id: ++next, batch};
    post("golbasi:tiles", {id: flight.id, urls: batch.map(([url]) => url)});
  }

  L.TileLayer.prototype.createTile = function (coords, done) {
    if (!this._url.startsWith("/geo/tiles/")) return fallback.call(this, coords, done);
    const img = document.createElement("img");
    img.alt = "";
    img.setAttribute("role", "presentation");
    const url = this.getTileUrl(coords);
    img.dataset.golbasiTile = url;
    const ready = (png) => {
      if (!png) { done(new Error("Tile could not be rendered"), img); return; }
      img.onload = () => done(null, img);
      img.onerror = () => done(new Error("Tile could not be decoded"), img);
      img.src = "data:image/png;base64," + png;
    };
    const active = flight?.batch.find(([key]) => key === url);
    if (active) active[1].push(ready);
    else if (pending.has(url)) pending.get(url).push(ready);
    else pending.set(url, [ready]);
    queue();
    return img;
  };

  window.addEventListener("message", (event) => {
    if (event.source !== window.parent || event.origin !== host ||
        event.data?.type !== "golbasi:tileData" || event.data.id !== flight?.id) return;
    const result = event.data.tiles;
    for (const [url, callbacks] of flight.batch) {
      for (const ready of callbacks) ready(result[url]);
    }
    flight = null;
    queue();
  });
})();
