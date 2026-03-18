import h3
from fastapi import APIRouter
import random

router = APIRouter()

def generate_mock_geojson(lat, lng, resolution=8, ring_size=10):
    # Get the central hex and surrounding k rings
    center_hex = h3.geo_to_h3(lat, lng, resolution)
    hexes = h3.k_ring(center_hex, ring_size)
    
    features = []
    for h in hexes:
        # Get the boundary coordinates (returns lat, lng, need to flip for geojson lng, lat)
        boundary = h3.h3_to_geo_boundary(h, geo_json=True)
        prob = random.random() # mock probability
        
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [boundary]
            },
            "properties": {
                "hex_id": h,
                "flood_prob": prob
            }
        }
        features.append(feature)
        
    return {
        "type": "FeatureCollection",
        "features": features
    }

@router.get("/predict/{city_name}")
async def predict(city_name: str):
    if city_name.lower() == "bangalore":
        return generate_mock_geojson(12.9716, 77.5946, 8, 10)
    elif city_name.lower() == "chennai":
        return generate_mock_geojson(13.0827, 80.2707, 8, 10)
    else:
        return {"error": "City not supported"}

