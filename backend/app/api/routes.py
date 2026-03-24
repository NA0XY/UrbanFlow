import random

import h3
from fastapi import APIRouter

router = APIRouter()

CITY_CENTERS = {
    "bangalore": (12.9716, 77.5946),
    "bengaluru": (12.9716, 77.5946),
    "chennai": (13.0827, 80.2707),
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "hyderabad": (17.3850, 78.4867),
}


def generate_mock_geojson(lat, lng, resolution=8, ring_size=10):
    center_hex = h3.latlng_to_cell(lat, lng, resolution)
    hexes = h3.grid_disk(center_hex, ring_size)

    features = []
    for hex_id in hexes:
        boundary = h3.cell_to_boundary(hex_id)
        coordinates = [[vertex_lng, vertex_lat] for vertex_lat, vertex_lng in boundary]
        if coordinates and coordinates[0] != coordinates[-1]:
            coordinates.append(coordinates[0])

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [coordinates],
            },
            "properties": {
                "hex_id": hex_id,
                "flood_prob": random.random(),
            },
        }
        features.append(feature)

    return {
        "type": "FeatureCollection",
        "features": features,
    }


@router.get("/predict/{city_name}")
async def predict(city_name: str):
    city_key = city_name.lower()
    if city_key not in CITY_CENTERS:
        return {"error": "City not supported"}

    lat, lng = CITY_CENTERS[city_key]
    return generate_mock_geojson(lat, lng, 8, 10)
