# API must handle /predict/{city_name}
from fastapi import APIRouter

router = APIRouter()

@router.get("/predict/{city_name}")
async def predict(city_name: str):
    return {"city": city_name, "prediction": "Not implemented"}
