"""Exercise public staging with real approved local assets and external traffic blocked."""
import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

PAGES = [
    "Overview", "Interactive GIS Map", "Dataset Explorer", "GIS Feature Explorer",
    "Individual Valuation and Fair Price", "Land Search", "Scenario Simulator",
    "Land Price Index", "Data and Model Management", "Scientific Methodology and About",
]
PEOPLE = ["Mouad FADIL", "Mamadou Thiandoum", "Ezzaldeen SHARAHA", "Abdulmalek Alghazawi",
          "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"]
TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8778")
    parser.add_argument("--chrome", help="Optional existing Chrome executable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    origin = urlsplit(args.base).netloc
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chrome, args=["--disable-background-networking"])
        page = browser.new_page(viewport={"width": 1510, "height": 1280})
        blocked, errors, tiles, switched, websockets = [], [], set(), [], []
        page.on("websocket", lambda event: websockets.append(urlsplit(event.url).path))
        page.set_default_timeout(40_000)

        def network(route):
            url = urlsplit(route.request.url)
            if url.netloc == origin or url.scheme in ("data", "blob"):
                route.continue_()
            else:
                blocked.append(url.netloc)
                route.abort()

        tile_network = []
        page.on("request", lambda req: tile_network.append(req) if "/geo/tiles/" in req.url else None)
        page.route("**/*", network)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("response", lambda response: tiles.add(urlsplit(response.url).path)
                if "/geo/tiles/" in response.url and response.status == 200 else None)
        expect.set_options(timeout=20000)
        begin = time.monotonic()
        page.goto(args.base, wait_until="domcontentloaded")
        def capture_map(name, tile_path):
            frame = page.frame_locator('iframe[src*="golbasi_map"]').last.frame_locator(
                'iframe[title="Interactive Gölbaşı map"]')
            tile = frame.locator(f'img.leaflet-tile-loaded[data-golbasi-tile*="{tile_path}"]').first
            expect(tile).to_be_attached(timeout=45000)
            assert tile.get_attribute("src").startswith("data:image/png;base64,")
            tiles.add(tile.get_attribute("data-golbasi-tile"))
            page.get_by_role("button", name="Stop", exact=True).wait_for(state="hidden")
            page.wait_for_timeout(700)
            page.evaluate("() => document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)")
            page.screenshot(path=args.output / name, full_page=True, animations="disabled")

        for label in PAGES:
            page.get_by_text(label, exact=True).first.click()
            expect(page.get_by_role("heading", name=label, exact=True)).to_be_visible()
            expect(page.locator(".gi-identity")).to_contain_text(TITLE)
            for name in PEOPLE:
                expect(page.locator(".gi-identity")).to_contain_text(name)
            expect(page.get_by_text("Model-based asking-price guidance.", exact=False).first).to_be_visible()
            expect(page.get_by_test_id("stException")).to_have_count(0)
            switched.append(label)
            if label == "Overview":
                first_page_s = round(time.monotonic() - begin, 3)
            if label == "Interactive GIS Map":
                capture_map("interactive-map.png", "/tl/full/")
                page.get_by_test_id("stSelectbox").filter(has_text="Coverage").get_by_role("combobox").click()
                page.get_by_role("option", name="Conservative").click()
                capture_map("conservative-map.png", "/tl/safe/")
                frame = page.frame_locator('iframe[src*="golbasi_map"]').last.frame_locator(
                    'iframe[title="Interactive Gölbaşı map"]')
                frame.locator(".leaflet-container").evaluate("() => window.golbasiMap.setView([39.785,32.809],12)")
                expect(frame.locator('img.leaflet-tile-loaded[data-golbasi-tile*="/12/"]').first).to_be_attached(timeout=45000)
            if label == "GIS Feature Explorer":
                frame = page.frame_locator('iframe[src*="golbasi_map"]').last.frame_locator(
                    'iframe[title="Interactive Gölbaşı map"]')
                expect(frame.locator('img.leaflet-tile-loaded[data-golbasi-tile*="/ndvi/"]').first).to_be_attached(timeout=45000)
                frame.locator(".leaflet-container").evaluate(
                    "() => window.golbasiMap.fire('click', {latlng: L.latLng(39.785,32.809)})")
                expect(page.get_by_text("Extracted ndvi",exact=False).first).to_be_visible()
                page.get_by_text("Accessibility · OpenStreetMap",exact=True).click()
                expect(page.get_by_text("Distances in EPSG:32636",exact=False)).to_be_visible()
                expect(page.get_by_text("Extracted dist_main_road",exact=False).first).to_be_visible()
            if label == "Land Search":
                expect(page.get_by_text("matches · page",exact=False)).to_be_visible(timeout=45000)
                expect(page.get_by_text("Grid locations represent hypothetical",exact=False)).to_be_visible()
            if label == "Individual Valuation and Fair Price":
                page.get_by_role("button", name="Calculate parcel valuation").click()
                expect(page.get_by_text("Modeled valuation", exact=True)).to_be_visible()
                with page.expect_download() as downloaded:
                    page.get_by_role("button", name="Download valuation CSV").click()
                csv = Path(downloaded.value.path()).read_text()
                assert all(k in csv for k in ("unit_price_unit", "model_version", "predicted_total_tl"))
                with page.expect_download() as downloaded:
                    page.get_by_role("button", name="Download valuation GeoJSON").click()
                geojson = json.loads(Path(downloaded.value.path()).read_text())
                assert geojson["type"] == "FeatureCollection" and len(geojson["features"]) == 1
                properties = geojson["features"][0]["properties"]
                assert properties["predicted_tl_m2"] > 0 and properties["model_version"] == "approved"
                assert properties["data_mode"] == "reference valuation"
                assert not set(properties) & {"point_id", "URL", "İlan No", "nearest_training_site_m"}
                page.get_by_role("spinbutton", name="Latitude · WGS84").fill("39.548041")
                page.get_by_role("spinbutton", name="Longitude · WGS84").fill("32.680109")
                page.get_by_role("spinbutton", name="Longitude · WGS84").press("Tab")
                page.get_by_role("button", name="Calculate parcel valuation").click()
                expect(page.get_by_text("exceeds the 1.48 km sampled-site benchmark", exact=False)).to_be_visible()
                expect(page.get_by_test_id("stException")).to_have_count(0)
            if label == "Scenario Simulator":
                expect(page.get_by_role("button", name="Compare model responses")).to_be_visible()
                page.get_by_text("Matched Emsal 0.15 → 0.20", exact=True).click()
                page.get_by_role("button", name="Compare model responses").click()
                expect(page.get_by_text("Model response:", exact=False)).to_be_visible()
                page.get_by_text("New transport stop", exact=True).click()
                page.get_by_role("button", name="Compare model responses").click()
                expect(page.get_by_text("Nearest transport:", exact=False)).to_be_visible()
                expect(page.get_by_text("Model response:", exact=False)).to_be_visible()
                page.get_by_text("New park", exact=True).click()
                expect(page.get_by_text("This scenario has no modeled price response.", exact=False)).to_be_visible()
                expect(page.get_by_role("button", name="Compare model responses")).to_have_count(0)
            if label == "Land Price Index":
                expect(page.get_by_text("Fixed-baseline comparisons use", exact=False)).to_be_visible()
                capture_map("land-price-index.png", "/index/full/")
                expect(page.get_by_role("button",name="Download scenario GeoTIFF")).to_have_count(0)
            if label == "Data and Model Management":
                expect(page.get_by_text("Uploads, retraining and version changes", exact=False)).to_be_visible()
                expect(page.locator('input[type="file"]')).to_have_count(0)

        assert tiles and not errors and not blocked, (tiles, errors, blocked)
        assert "/_stcore/stream" in websockets
        assert not any("/geo/tiles/" in item.url for item in tile_network)
        assert page.request.get(args.base + "/_stcore/health").status == 200
        schema = page.request.get(args.base + "/_stcore/agent/openapi.json")
        assert schema.status == 200 and schema.json()["info"]["x-streamlit-agent-api"] == "disabled"
        for path in ("/app/static/assets.json", "/runtime.zip", "/model/final_pipeline.joblib"):
            response = page.request.get(args.base + path)
            mime = response.headers.get("content-type", "")
            assert response.status == 404 or (response.status == 200 and mime.startswith("text/html"))
        (args.output / "summary.json").write_text(json.dumps(
            {"pages": switched, "first_overview_seconds": first_page_s, "zoomed_real_tiles": True, "map_click_extracted_ndvi_and_road_distance": True, "grid_search": True, "team_identity_verified_on_all_pages": True,
             "successful_unique_tiles": len(tiles), "blocked_external_requests": blocked,
             "javascript_exceptions": errors, "uploads_disabled": True, "sampled_site_support_warning": True, "csv_download": True, "geojson_download": True, "raw_scenario_geotiff_download_hidden": True, "matched_emsal_computed": True, "new_transport_computed": True, "streamlit_websocket": True, "agent_api_disabled": True, "no_raw_asset_routes": True}, indent=2) + "\n")
        browser.close()


if __name__ == "__main__":
    main()
