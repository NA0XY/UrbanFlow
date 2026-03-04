"""
============================================================================
  UrbanFlow — Empirical Ground Truth Validation Pipeline
  Script:  data_pipeline/build_empirical_validation.py
  Purpose: Replaces synthetic SCS-CN ground truth with real-world, validated 
           flooded locations mapped to our H3 spatial grid.
           
  Open-Source Pilliars:
    1. BBMP Flooding Locations Dataset (via OpenCity)
    2. DuckDuckGo News Headline Scraper (e.g. "Bengaluru flood")
    3. HuggingFace NER (dslim/bert-base-NER) for Location Extraction
    4. Nominatim (OSMnx) for Geocoding text to (lat, lon)
============================================================================
"""

import argparse
import sys
import os
import time
import yaml
import requests
import dateparser
import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
from termcolor import colored
from tqdm import tqdm
from bs4 import BeautifulSoup
from shapely.geometry import Point

try:
    import osmnx as ox
    HAS_OSMNX = True
except ImportError:
    HAS_OSMNX = False

try:
    from transformers import pipeline
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

# Import environment-aware path manager
from config_utils import get_config_path, get_data_dir

CONFIG_PATH = get_config_path()
DATA_DIR    = get_data_dir()
DATA_RAW_DIR       = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)["cities"]


# ════════════════════════════════════════════════════════════════════
#  ADAPTER 1 — OFFICIAL BBMP VULNERABLE LOCATIONS
# ════════════════════════════════════════════════════════════════════

BBMP_CSV_URL = "https://data.opencity.in/dataset/282d8c39-380d-45bf-ad3f-58caba15cbf6/resource/bf35d5dd-2820-4ea5-af5a-b2839b2ba1ae/download/bbmp-flood-prone-areas.csv"

def fetch_bbmp_data(city_key):
    """
    Downloads and parses the BBMP flood-prone areas dataset from OpenCity.
    BBMP explicitly maps the 226+ identified vulnerable spots.
    """
    print(colored("\n═══════════════════════════════════════════════════════", "cyan"))
    print(colored("  ADAPTER 1 — Official KSNDMC/BBMP Records", "cyan", attrs=["bold"]))
    print(colored("═══════════════════════════════════════════════════════\n", "cyan"))
    
    if city_key != "bengaluru":
        print(colored(f"   ℹ️  BBMP dataset is Bengaluru-specific. Skipping for {city_key}.", "yellow"))
        return pd.DataFrame(columns=["location_name", "lat", "lon", "source", "date"])

    dest_path = DATA_RAW_DIR / city_key / "bbmp_flood_prone.csv"
    
    if not dest_path.exists():
        print("   📥 Downloading BBMP Flooding Locations dataset from OpenCity...")
        try:
            resp = requests.get(BBMP_CSV_URL, timeout=30)
            resp.raise_for_status()
            with open(dest_path, "wb") as f:
                f.write(resp.content)
            print(colored("   ✔ Download successful.", "green"))
        except Exception as e:
            print(colored(f"   [!] Failed to download BBMP CSV: {e}", "red"))
            return pd.DataFrame(columns=["location_name", "lat", "lon", "source", "date"])

    print("   🗃️  Parsing BBMP data...")
    try:
        df = pd.read_csv(dest_path)
        # Standardize OpenCity columns (they often change slightly, check headers)
        col_mapping = {}
        for c in df.columns:
            cl = c.lower()
            if "lat" in cl: col_mapping[c] = "lat"
            elif "lon" in cl or "lng" in cl: col_mapping[c] = "lon"
            elif "location" in cl or "area" in cl: col_mapping[c] = "location_name"
            
        df = df.rename(columns=col_mapping)
        
        if "lat" not in df.columns or "lon" not in df.columns:
            # Fallback if coordinates are missing: we will geocode the text locations later
            df["lat"] = np.nan
            df["lon"] = np.nan
            
        if "location_name" not in df.columns:
            # Try to combine Zone and Ward if explicit location is missing
            cols = [c for c in df.columns if "ward" in c.lower() or "zone" in c.lower()]
            if cols:
                df["location_name"] = df[cols].astype(str).agg(' '.join, axis=1)
            else:
                df["location_name"] = "Unknown Bengaluru location"

        df = df[["location_name", "lat", "lon"]].copy()
        df["source"] = "Official BBMP"
        df["date"] = pd.Timestamp("2023-05-01") # Date the dataset was popularized
        
        # Clean invalid coordinates
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
        df = df.dropna(subset=["location_name"])
        
        print(colored(f"   ✔ Loaded {len(df)} vulnerable locations from official records.", "green"))
        return df

    except Exception as e:
        print(colored(f"   [!] Error parsing BBMP CSV: {e}", "red"))
        return pd.DataFrame(columns=["location_name", "lat", "lon", "source", "date"])


# ════════════════════════════════════════════════════════════════════
#  ADAPTER 2 — DuckDuckGo News Scraper & HF NER
# ════════════════════════════════════════════════════════════════════

def scrape_duckduckgo_news(city_key, max_pages=3):
    """
    Scrapes DuckDuckGo HTML output for headlines referencing flooding.
    """
    print(colored("\n═══════════════════════════════════════════════════════", "cyan"))
    print(colored("  ADAPTER 2 — DuckDuckGo News NLP Pipeline", "cyan", attrs=["bold"]))
    print(colored("═══════════════════════════════════════════════════════\n", "cyan"))

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    }
    
    query = f"{city_key} (flood OR flooded OR waterlogged OR submerged OR inundation)"
    snippets = []
    
    print(f"   📰 Scraping DDG HTML News for: '{query}'")
    for page in range(max_pages):
        try:
            # Using the HTML lite version of DDG avoids heavy JS blocking
            url = "https://html.duckduckgo.com/html/"
            payload = {'q': query, 's': page * 30} # standard offset
            
            resp = requests.post(url, data=payload, headers=headers, timeout=10)
            if resp.status_code != 200:
                time.sleep(2)
                continue
                
            soup = BeautifulSoup(resp.text, 'html.parser')
            results = soup.find_all('div', class_='result__snippet')
            
            for res in results:
                text = res.get_text(strip=True)
                if len(text) > 30: # Filter out short junk
                    snippets.append(text)
                    
            print(f"     -> Page {page+1}: Found {len(results)} snippets")
            time.sleep(1.5) # gentle bot
            
        except Exception as e:
            print(colored(f"   [!] Scraper error on page {page}: {e}", "yellow"))
            break
            
    # Deduplicate
    snippets = list(set(snippets))
    print(colored(f"   ✔ Scraped {len(snippets)} unique news snippets.", "green"))
    return snippets


def extract_locations_with_ner(snippets, city_key):
    """
    Passes snippets through a HuggingFace NER pipeline to extract street-level locations.
    """
    if not HAS_TRANSFORMERS:
        print(colored("   [!] transformers library not installed. Skipping NLP extraction.", "yellow"))
        return pd.DataFrame(columns=["location_name", "lat", "lon", "source", "date"])

    if not snippets:
        return pd.DataFrame(columns=["location_name", "lat", "lon", "source", "date"])

    print("   🧠 Booting HuggingFace NER Model (dslim/bert-base-NER)...")
    try:
        # Check if GPU is available in Colab
        device = 0 if torch.cuda.is_available() else -1
        if device == 0:
            print(colored("      ⚡ GPU Detected! Accelerating NLP...", "magenta"))
            
        ner = pipeline(
            "ner", 
            model="dslim/bert-base-NER", 
            aggregation_strategy="simple",
            device=device
        )
    except Exception as e:
        print(colored(f"   [!] Failed to load NER model: {e}", "red"))
        return pd.DataFrame(columns=["location_name", "lat", "lon", "source", "date"])

    print("   🔍 Extracting locations from text...")
    extracted_locations = []
    
    # Process in chunks to avoid blowing up memory if dataset gets large
    for snippet in tqdm(snippets, desc="     NLP Progress", ncols=80, unit="doc"):
        try:
            entities = ner(snippet)
            # Filter for Location (LOC) tags with high confidence
            locs = [ent['word'] for ent in entities if ent['entity_group'] == 'LOC' and ent['score'] > 0.8]
            
            if locs:
                # Basic context parsing for dates 
                # (A full prod system would use an LLM, but we are fully open-source here)
                date_str = None
                if "yesterday" in snippet.lower():
                    date_str = "yesterday"
                elif "2024" in snippet or "2023" in snippet or "2022" in snippet:
                    date_str = dateparser.parse(snippet, fuzzy=True)
                
                # Default to a recent major flood event if no date found
                dt = pd.to_datetime(date_str) if date_str else pd.Timestamp("2024-05-01")

                for loc in locs:
                    # Filter out obvious false positives and country names
                    if len(loc) > 3 and loc.lower() not in ["india", "karnataka", "asia", "south"]:
                        extracted_locations.append({
                            "location_name": f"{loc}, {city_key}",
                            "lat": np.nan,
                            "lon": np.nan,
                            "source": "DuckDuckGo NLP",
                            "date": dt
                        })
        except Exception:
            continue

    df_news = pd.DataFrame(extracted_locations).drop_duplicates(subset=["location_name"])
    print(colored(f"   ✔ NLP Extracted {len(df_news)} targeted flood locations.", "green"))
    return df_news


# ════════════════════════════════════════════════════════════════════
#  GEOCODER & H3 SPATIAL MAPPER
# ════════════════════════════════════════════════════════════════════

def geocode_and_map_to_hex(df_empirical, hex_gdf, bbox):
    """
    Takes the aggregated text locations, geocodes them using OpenStreetMap (Nominatim),
    and maps the resulting lat/lons to our H3 hex grid.
    """
    print(colored("\n═══════════════════════════════════════════════════════", "cyan"))
    print(colored("  GEOCODER & H3 SPATIAL MAPPING", "cyan", attrs=["bold"]))
    print(colored("═══════════════════════════════════════════════════════\n", "cyan"))

    if not HAS_OSMNX:
        print(colored("   [!] osmnx not installed. Cannot geocode empirical text locations.", "red"))
        return hex_gdf

    df_missing_coords = df_empirical[df_empirical["lat"].isna() | df_empirical["lon"].isna()].copy()
    df_has_coords = df_empirical[~df_empirical["lat"].isna() & ~df_empirical["lon"].isna()].copy()

    print(f"   🗺️  Geocoding {len(df_missing_coords)} text locations via OSM Nominatim...")
    
    # Needs a custom short timeout so Nominatim doesn't hang forever
    ox.settings.timeout = 10 
    
    geocoded_lats = []
    geocoded_lons = []
    
    for loc in tqdm(df_missing_coords["location_name"], desc="     Geocoding", ncols=80):
        try:
            # Geocode returns (lat, lon)
            coords = ox.geocode(loc)
            geocoded_lats.append(coords[0])
            geocoded_lons.append(coords[1])
            time.sleep(1.1) # strictly respect Nominatim's 1 req/sec policy
        except Exception:
            geocoded_lats.append(np.nan)
            geocoded_lons.append(np.nan)
            
    df_missing_coords["lat"] = geocoded_lats
    df_missing_coords["lon"] = geocoded_lons
    
    # Recombine
    df_final = pd.concat([df_has_coords, df_missing_coords]).dropna(subset=["lat", "lon"])
    
    # Filter bounds
    mask = (df_final["lat"] >= bbox["south"]) & (df_final["lat"] <= bbox["north"]) & \
           (df_final["lon"] >= bbox["west"])  & (df_final["lon"] <= bbox["east"])
    df_final = df_final[mask]
    
    print(colored(f"   ✔ Geocoding complete. {len(df_final)} points fall within {bbox['name']} bounds.", "green"))

    if df_final.empty:
        print(colored("   [!] Zero valid empirical points extracted. Exiting mapper.", "red"))
        hex_gdf["empirical_flood_count"] = 0
        return hex_gdf

    print("   🔗 Spatially joining Empirical Ground Truth to H3 Grid...")
    
    # Convert points to GeoDataFrame
    points = [Point(lon, lat) for lon, lat in zip(df_final["lon"], df_final["lat"])]
    gdf_empirical = gpd.GeoDataFrame(df_final, geometry=points, crs="EPSG:4326")
    
    # Ensure CRS matches
    if hex_gdf.crs != "EPSG:4326":
        gdf_empirical = gdf_empirical.to_crs(hex_gdf.crs)

    # Spatial Join
    joined = gpd.sjoin(hex_gdf, gdf_empirical, how="left", predicate="intersects")
    
    # Group by hex_id to count incidents
    counts = joined.groupby("hex_id").size().reset_index(name="empirical_flood_count")
    
    # Zero out hexagons with no floods (instead of giving them a count of 1 due to the left join retaining all rows)
    counts.loc[joined.groupby('hex_id')["index_right"].first().isna().values, "empirical_flood_count"] = 0

    hex_gdf = hex_gdf.merge(counts, on="hex_id", how="left")
    hex_gdf["empirical_flood_count"] = hex_gdf["empirical_flood_count"].fillna(0).astype(np.int32)

    total_vuln = (hex_gdf["empirical_flood_count"] > 0).sum()
    print(colored(f"   ✔ Spatial mapping complete. Tagged {total_vuln} unique hexagons with real-world flood events.", "green"))
    
    return hex_gdf


# ════════════════════════════════════════════════════════════════════
#  ORCHESTRATOR
# ════════════════════════════════════════════════════════════════════

def build_empirical_validation(city_key):
    print(colored(f"\n🔬 UrbanFlow Empirical Validation Pipeline: {city_key.upper()}", "cyan", attrs=["bold"]))
    print(colored("=" * 60, "cyan"))

    cities_config = load_config()
    if city_key not in cities_config:
        sys.exit(colored(f"Error: '{city_key}' not in configs.", "red"))

    bbox = cities_config[city_key]["bbox"]
    bbox["name"] = cities_config[city_key]["name"]
    
    # Load base grid
    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    if not hex_path.exists():
        sys.exit(colored(f"Error: {hex_path.name} not found. Run generate_hex_grid.py first.", "red"))

    print(f"   📂 Loading hex grid from {hex_path.name} ...")
    hex_gdf = gpd.read_file(hex_path)

    # Execute Adapters
    df_bbmp = fetch_bbmp_data(city_key)
    snippets = scrape_duckduckgo_news(city_key)
    df_news = extract_locations_with_ner(snippets, city_key)

    # Merge Raw Text Locations
    df_empirical_raw = pd.concat([df_bbmp, df_news], ignore_index=True)
    if df_empirical_raw.empty:
        print(colored("\n[!] Pipeline failed to extract any empirical data from BBMP or News.", "red"))
        sys.exit(1)

    # Geocode and spatially map to hexagons
    hex_gdf = geocode_and_map_to_hex(df_empirical_raw, hex_gdf, bbox)

    # Filter to only the flooded hexagons to serve as the new ground truth table
    empirical_gt = hex_gdf[hex_gdf["empirical_flood_count"] > 0].copy()

    # Save outputs
    output_path = DATA_RAW_DIR / city_key / f"{city_key}_empirical_ground_truth.geojson"
    print(colored(f"\n💾 Saving Empirical Ground Truth to {output_path.name}", "green"))
    empirical_gt.to_file(output_path, driver="GeoJSON")
    
    print(colored("\n" + "=" * 60, "yellow"))
    print(colored("  📊  EMPIRICAL GROUND TRUTH AUDIT", "yellow", attrs=["bold"]))
    print(colored("=" * 60, "yellow"))
    print(f"   Total valid text locations extracted:  {len(df_empirical_raw)}")
    print(f"   Total H3 Hexagons mapped as flooded:   {len(empirical_gt)}")
    print(f"     -> From BBMP / Official Data:        {len(df_bbmp)}")
    print(f"     -> From NLP Media Extraction:        {len(df_news)}")
    print(colored("\n✅ Phase 3.5: Empirical Validation Framework Active.\n", "green", attrs=["bold"]))

def main():
    parser = argparse.ArgumentParser(description="UrbanFlow — Empirical Ground Validation Pipeline")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    args = parser.parse_args()
    build_empirical_validation(args.city.lower())

if __name__ == "__main__":
    main()
