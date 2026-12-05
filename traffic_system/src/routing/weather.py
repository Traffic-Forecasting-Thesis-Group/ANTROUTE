"""Observed weather collection and its explicitly estimated routing effects."""
import os
import time
from datetime import datetime, timezone

import requests
from shapely.geometry import shape

from .network import WeatherEffect


HEAVY_RAIN_MM_PER_H = 7.5  # configs/study_assumptions.json weather_category_thresholds_mm_per_h


class MissingWeatherObservation(ValueError):
    """Neither precipitation nor a description is available; the hour is not assumed clear."""


def weather_condition(observation: dict) -> str:
    """Category of one hourly observation. precip is a 1-hour accumulation in mm.

    heavy_rain >= 7.5 mm/h, rain > 0 mm/h, clear 0 mm/h. A rain description raises the category even when
    precipitation reads 0, and decides it alone when precipitation is missing.
    """
    current = observation.get("current", {})
    raw = current.get("precip")
    description = " ".join(current.get("weather_descriptions") or []).lower()
    if raw in (None, "") and not description.strip():
        raise MissingWeatherObservation("Weather observation has neither precipitation nor a description")
    precipitation = None if raw in (None, "") else float(raw)
    if (precipitation is not None and precipitation >= HEAVY_RAIN_MM_PER_H) or "heavy rain" in description or "torrential" in description:
        return "heavy_rain"
    if (precipitation is not None and precipitation > 0) or any(word in description for word in ("rain", "drizzle", "thunder")):
        return "rain"
    return "clear"


def observed_effect(observation: dict, scenarios: dict) -> WeatherEffect:
    """Assumed severity and travel-time multiplier of the observation's category (not calibrated)."""
    return WeatherEffect.model_validate(scenarios[weather_condition(observation)])


def _current_response(key: str, query: str, city: str):
    """Retry temporary throttling only, respecting bounded Retry-After guidance."""
    for attempt in range(3):
        try:
            response = requests.get("https://api.weatherstack.com/current", params={
                "access_key": key, "query": query, "units": "m",
            }, timeout=10)
        except requests.RequestException:
            raise RuntimeError(f"Weather connection failed for {city}") from None
        if response.status_code != 429 or attempt == 2:
            return response
        try:
            code = response.json().get("error", {}).get("code")
        except (ValueError, AttributeError):
            code = None
        if code == 104:  # Monthly allowance: another immediate request cannot resolve it.
            return response
        try:
            delay = float(response.headers.get("Retry-After", 2))
        except (ValueError, TypeError):
            return response
        if not 0 <= delay <= 30:
            return response  # Leave longer deferrals to the next scheduled collection.
        time.sleep(max(2, delay))


def fetch_current_weather(boundaries: dict) -> dict:
    key = os.getenv("WEATHERSTACK_API_KEY", "")
    if not key:
        raise ValueError("WEATHERSTACK_API_KEY is not configured")
    observations = {}
    for index, (city, geometry) in enumerate(boundaries.items()):
        if index:
            time.sleep(1.1)  # Avoid a burst of five provider requests at each hourly capture.
        point = shape(geometry).representative_point()
        response = _current_response(key, f"{point.y},{point.x}", city)
        if response.status_code != 200:
            raise RuntimeError(f"Weather request failed for {city}: HTTP {response.status_code}")
        try:
            data = response.json()
        except ValueError:
            raise RuntimeError(f"Invalid weather response for {city}") from None
        if "error" in data:
            error = data["error"]
            # The numeric code is safe to report; provider messages can reflect credentials.
            code = error.get("code")
            code = code if isinstance(code, int) else "unknown"
            raise RuntimeError(f"Weather provider rejected request: code {code}")
        if not data.get("current"):
            raise RuntimeError(f"Weather observation missing for {city}")
        observations[city] = {
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "query_coordinates": [point.x, point.y],
            "location": data.get("location", {}), "current": data["current"],
        }
    return {"source": "Weatherstack", "cities": observations}
