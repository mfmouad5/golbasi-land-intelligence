"""Exercise public staging with real approved local assets and external traffic blocked."""
import argparse
import json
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
        blocked, errors, tiles, switched = [], [], set(), []
        page.set_default_timeout(40_000)

        def network(route):
            url = urlsplit(route.request.url)
            if url.netloc == origin or url.scheme in ("data", "blob"):
                route.continue_()
            else:
                blocked.append(url.netloc)
                route.abort()

        page.route("**/*", network)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("response", lambda response: tiles.add(urlsplit(response.url).path)
                if "/geo/tiles/" in response.url and response.status == 200 else None)
        expect.set_options(timeout=20000)
        page.goto(args.base, wait_until="domcontentloaded")
        def capture_map(name, tile_path):
            frame = page.frame_locator('iframe[src*="golbasi_map"]').last.frame_locator(
                'iframe[title="Interactive Gölbaşı map"]')
            tile = frame.locator(f'img.leaflet-tile-loaded[src*="{tile_path}"]').first
            expect(tile).to_be_attached(timeout=24000)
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
            if label == "Interactive GIS Map":
                capture_map("interactive-map.png", "/tl/full/")
                page.get_by_test_id("stSelectbox").filter(has_text="Coverage").get_by_role("combobox").click()
                page.get_by_role("option", name="Conservative").click()
                capture_map("conservative-map.png", "/tl/safe/")
            if label == "Individual Valuation and Fair Price":
                page.get_by_role("button", name="Calculate parcel valuation").click()
                expect(page.get_by_text("Modeled valuation", exact=True)).to_be_visible()
                with page.expect_download() as downloaded:
                    page.get_by_role("button", name="Download valuation CSV").click()
                csv = Path(downloaded.value.path()).read_text()
                assert all(k in csv for k in ("unit_price_unit", "model_version", "predicted_total_tl"))
                page.get_by_role("spinbutton", name="Latitude · WGS84").fill("39.548041")
                page.get_by_role("spinbutton", name="Longitude · WGS84").fill("32.680109")
                page.get_by_role("spinbutton", name="Longitude · WGS84").press("Tab")
                page.get_by_role("button", name="Calculate parcel valuation").click()
                expect(page.get_by_text("exceeds the 1.48 km sampled-site benchmark", exact=False)).to_be_visible()
                expect(page.get_by_test_id("stException")).to_have_count(0)
            if label == "Scenario Simulator":
                expect(page.get_by_role("button", name="Compare model responses")).to_be_visible()
                page.get_by_text("New park", exact=True).click()
                expect(page.get_by_text("This scenario has no modeled price response.", exact=False)).to_be_visible()
                expect(page.get_by_role("button", name="Compare model responses")).to_have_count(0)
            if label == "Land Price Index":
                expect(page.get_by_text("Fixed-baseline comparisons use", exact=False)).to_be_visible()
                capture_map("land-price-index.png", "/index/full/")
            if label == "Data and Model Management":
                expect(page.get_by_text("Uploads, retraining and version changes", exact=False)).to_be_visible()
                expect(page.locator('input[type="file"]')).to_have_count(0)
        assert tiles and not errors and not blocked, (tiles, errors, blocked)
        assert page.request.get(args.base + "/_stcore/upload_file").status == 404
        (args.output / "summary.json").write_text(json.dumps(
            {"pages": switched, "team_identity_verified_on_all_pages": True,
             "successful_unique_tiles": len(tiles), "blocked_external_requests": blocked,
             "javascript_exceptions": errors, "uploads_disabled": True, "sampled_site_support_warning": True, "csv_download": True}, indent=2) + "\n")
        browser.close()


if __name__ == "__main__":
    main()
