import time
import requests

NIGERIA_REGIONS = {
    "kano": {
        "name": "Kano (Sudan Savanna)",
        "lat": 12.0022,
        "lon": 8.5920,
        "baseline_ndvi": 0.24,
        "fallback_climate": {"precipitation": 0.0, "temperature": 29.5, "soil_moisture": 0.05},
    },
    "maiduguri": {
        "name": "Maiduguri, Borno (Sahel)",
        "lat": 11.8311,
        "lon": 13.1510,
        "baseline_ndvi": 0.19,
        "fallback_climate": {"precipitation": 0.0, "temperature": 31.0, "soil_moisture": 0.04},
    },
    "sokoto": {
        "name": "Sokoto (Semi-Arid North)",
        "lat": 13.0059,
        "lon": 5.2476,
        "baseline_ndvi": 0.21,
        "fallback_climate": {"precipitation": 0.0, "temperature": 30.5, "soil_moisture": 0.045},
    },
    "abuja": {
        "name": "Abuja, FCT (Guinea Savanna)",
        "lat": 9.0765,
        "lon": 7.3986,
        "baseline_ndvi": 0.48,
        "fallback_climate": {"precipitation": 1.2, "temperature": 27.5, "soil_moisture": 0.18},
    },
    "ibadan": {
        "name": "Ibadan, Oyo (Derived Savanna)",
        "lat": 7.3775,
        "lon": 3.9470,
        "baseline_ndvi": 0.61,
        "fallback_climate": {"precipitation": 2.5, "temperature": 26.8, "soil_moisture": 0.24},
    },
    "lagos": {
        "name": "Lagos (Coastal Forest)",
        "lat": 6.5244,
        "lon": 3.3792,
        "baseline_ndvi": 0.58,
        "fallback_climate": {"precipitation": 3.0, "temperature": 27.2, "soil_moisture": 0.28},
    },
}

_CLIMATE_CACHE: dict[tuple[float, float], tuple[float, dict]] = {}
CACHE_TTL_SECONDS = 900  # 15 minutes


def _nearest_fallback(lat: float, lon: float) -> dict:
    closest = min(
        NIGERIA_REGIONS.values(),
        key=lambda r: (r["lat"] - lat) ** 2 + (r["lon"] - lon) ** 2,
    )
    return dict(closest["fallback_climate"])


def fetch_live_climate(lat: float, lon: float) -> dict:
    """Fetches live climate data from Open-Meteo with 15-min caching and 429 rate-limit fallback."""
    cache_key = (round(lat, 2), round(lon, 2))
    now = time.time()

    if cache_key in _CLIMATE_CACHE:
        cached_at, cached_data = _CLIMATE_CACHE[cache_key]
        if now - cached_at < CACHE_TTL_SECONDS:
            return cached_data

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=precipitation,temperature_2m,soil_moisture_0_to_1cm"
    )
    headers = {"User-Agent": "NigeriaDroughtEarlyWarning/1.0"}

    try:
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        current = res.json()["current"]
        data = {
            "precipitation": float(current.get("precipitation", 0.0)),
            "temperature": float(current.get("temperature_2m", 28.0)),
            "soil_moisture": float(current.get("soil_moisture_0_to_1cm", 0.15)),
        }
        _CLIMATE_CACHE[cache_key] = (now, data)
        return data
    except Exception:
        if cache_key in _CLIMATE_CACHE:
            return _CLIMATE_CACHE[cache_key][1]
        return _nearest_fallback(lat, lon)