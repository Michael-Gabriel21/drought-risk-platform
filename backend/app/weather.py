import requests
from fastapi import HTTPException

NIGERIA_REGIONS = {
    "kano": {"name": "Kano (Sudan Savanna)", "lat": 12.0022, "lon": 8.5920, "baseline_ndvi": 0.24},
    "maiduguri": {"name": "Maiduguri, Borno (Sahel)", "lat": 11.8311, "lon": 13.1510, "baseline_ndvi": 0.19},
    "sokoto": {"name": "Sokoto (Semi-Arid North)", "lat": 13.0059, "lon": 5.2476, "baseline_ndvi": 0.21},
    "abuja": {"name": "Abuja, FCT (Guinea Savanna)", "lat": 9.0765, "lon": 7.3986, "baseline_ndvi": 0.48},
    "ibadan": {"name": "Ibadan, Oyo (Derived Savanna)", "lat": 7.3775, "lon": 3.9470, "baseline_ndvi": 0.61},
    "lagos": {"name": "Lagos (Coastal Forest)", "lat": 6.5244, "lon": 3.3792, "baseline_ndvi": 0.58},
}


def fetch_live_climate(lat: float, lon: float) -> dict:
    """Fetches current precipitation, 2m temperature, and topsoil moisture from Open-Meteo."""
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=precipitation,temperature_2m,soil_moisture_0_to_1cm"
    )
    try:
        res = requests.get(url, timeout=10)
        res.raise_for_status()
        current = res.json()["current"]
        return {
            "precipitation": float(current.get("precipitation", 0.0)),
            "temperature": float(current.get("temperature_2m", 28.0)),
            "soil_moisture": float(current.get("soil_moisture_0_to_1cm", 0.15)),
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Open-Meteo upstream error: {exc}")