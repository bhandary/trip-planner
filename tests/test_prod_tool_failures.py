"""Reproduce the 23 Dec 2026 Las Vegas production tool failures."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

import agent


LAS_VEGAS_CAR_ARGS = {
    "location": "Las Vegas",
    "pickup_date": "2027-06-15",
    "dropoff_date": "2027-06-20",
    "age": 30,
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.delenv("GOOGLE_MAPS_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("TRIP_PLANNER_FAKE_LLM", "1")
    agent.clear_mcp_cache()
    yield
    agent.clear_mcp_cache()


def test_octotrip_empty_and_missing_airport_are_empty_results():
    assert agent.result_is_empty(
        {
            "error": "no_results",
            "message": "No rental cars available for your search.",
            "pickup_location_resolved": "Las Vegas Circa",
        }
    )
    assert agent.result_is_empty(
        {
            "error": "location_not_found",
            "message": "Could not find a rental car location near 'Las Vegas Airport'.",
        }
    )
    assert not agent.result_is_empty(
        {
            "error": "invalid_date",
            "message": "Could not parse pickup date: '2027-06-15_to_2027-06-20'.",
        }
    )
    assert agent.car_payload_is_date_error(
        {
            "error": "invalid_date",
            "message": "Could not parse pickup date: 'soon'.",
        }
    )


def test_las_vegas_airport_retry_uses_las():
    retried = agent.airport_args_for(LAS_VEGAS_CAR_ARGS)
    assert retried is not None
    assert retried["location"] == "LAS"
    athens = agent.airport_args_for({"location": "Athens", "pickup_date": "2027-03-15"})
    assert athens is not None
    assert athens["location"] == "Athens Airport"


@pytest.mark.asyncio
async def test_las_vegas_car_search_falls_back_after_airport_miss(monkeypatch):
    calls = []

    async def search(location: str, pickup_date: str = "", dropoff_date: str = "", age: int = 30):
        calls.append(location)
        if location == "Las Vegas":
            return {
                "error": "no_results",
                "message": "No rental cars available for your search.",
                "pickup_location_resolved": "Las Vegas Circa",
            }
        return {
            "error": "location_not_found",
            "message": f"Could not find a rental car location near {location!r}.",
        }

    async def get_locations():
        calls.append("get_locations")
        return {
            "locations": [
                {
                    "city": "Athens",
                    "country": "Greece",
                    "iata_code": "ATH",
                    "name": "Athens airport (ath)",
                }
            ]
        }

    async def get_offers(**kwargs):
        calls.append("get_offers")
        return {"offers": []}

    tool = StructuredTool.from_function(coroutine=search, name="search", description="search cars")
    wrapped = agent.attach_call_fallback(tool, "cars_alt")

    async def fake_list(name):
        assert name == "cars_alt"
        return [
            StructuredTool.from_function(coroutine=get_locations, name="get_locations", description="locs"),
            StructuredTool.from_function(coroutine=get_offers, name="get_offers", description="offers"),
        ]

    monkeypatch.setattr(agent, "list_server_tools", fake_list)
    result = await wrapped.ainvoke(LAS_VEGAS_CAR_ARGS)
    assert calls[0] == "Las Vegas"
    assert "LAS" in calls
    assert "Las Vegas Airport" not in calls
    assert "get_locations" in calls
    text = str(result)
    assert "location_not_found" not in text
    assert "kayak.com" in text.lower() or "Kayak" in text


class _PlacesFailedAgent:
    async def ainvoke(self, state, config=None):
        return {
            "messages": [
                ToolMessage(
                    "Tool call failed after 3 attempts: Server returned an error response",
                    name="search_places",
                    tool_call_id="places-1",
                    status="error",
                ),
                AIMessage(content="Places search failed."),
            ]
        }


class _EmptyCarAgent:
    async def ainvoke(self, state, config=None):
        return {
            "messages": [
                ToolMessage(
                    '{"error": "location_not_found", "message": "Could not find a rental car location near \'Las Vegas Airport\'."}',
                    name="search",
                    tool_call_id="cars-1",
                ),
                AIMessage(
                    content=(
                        "For pickup and drop-off in Las Vegas from June 15 to June 20, 2027, "
                        "no rental car availability was found."
                    )
                ),
            ]
        }


def _runtime(**state):
    payload = {
        "origin": "San Jose",
        "destination": "Las Vegas",
        "guest_count": "1",
        "genre": "leisure",
        "start_date": "2027-06-15",
        "end_date": "2027-06-20",
        "messages": [
            {"role": "user", "content": "Las Vegas June 15 to June 20"},
            {"role": "user", "content": "San Jose, 1, leisure"},
        ],
    }
    payload.update(state)
    return SimpleNamespace(state=payload, tool_call_id="coord-1")


@pytest.mark.asyncio
async def test_restaurants_call_tavily_when_places_returns_no_venues(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    seen = []

    class Capture:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            seen.append(payload["query"])
            return {
                "results": [
                    {
                        "title": "Lotus of Siam",
                        "url": "https://www.lotusofsiamlv.com/",
                        "content": "Thai restaurant on East Sahara Avenue.",
                    }
                ]
            }

    async def specialists():
        return {"restaurant": _PlacesFailedAgent(), "bar": _PlacesFailedAgent()}

    monkeypatch.setattr(agent, "TavilySearch", Capture)
    monkeypatch.setattr(agent, "get_specialists", specialists)
    text = await agent._delegate(
        "restaurant",
        "location: Las Vegas. meal: dinner. date: 2027-06-15. party_size: 1",
        _runtime(),
    )
    assert seen, "Tavily web search was not called after Places returned no venues"
    assert "2027-06-15" not in seen[0]
    assert "Lotus of Siam" in text
    assert "VENUES:" in text
    assert "Places and web search returned no venues" not in text


@pytest.mark.asyncio
async def test_bars_call_tavily_when_places_returns_no_venues(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    seen = []

    class Capture:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            seen.append(payload["query"])
            return {
                "results": [
                    {
                        "title": "Herbs & Rye",
                        "url": "https://www.herbsandrye.com/",
                        "content": "Cocktail bar.",
                    }
                ]
            }

    async def specialists():
        return {"restaurant": _PlacesFailedAgent(), "bar": _PlacesFailedAgent()}

    monkeypatch.setattr(agent, "TavilySearch", Capture)
    monkeypatch.setattr(agent, "get_specialists", specialists)
    text = await agent._delegate(
        "bar",
        "neighborhood: Las Vegas. night: 2027-06-15",
        _runtime(),
    )
    assert seen, "Tavily web search was not called after Places returned no venues"
    assert "Herbs & Rye" in text
    assert "VENUES:" in text


@pytest.mark.asyncio
async def test_rental_cars_offer_search_links_when_suppliers_return_no_offers(monkeypatch):
    async def specialists():
        return {"rental_car": _EmptyCarAgent()}

    async def fake_list(name):
        raise ConnectionError(f"{name} offline")

    monkeypatch.setattr(agent, "get_specialists", specialists)
    monkeypatch.setattr(agent, "list_server_tools", fake_list)
    text = await agent._delegate(
        "rental_car",
        "pickup_location: Las Vegas. dates: 2027-06-15_to_2027-06-20. driver_age: 30",
        _runtime(),
    )
    assert "kayak.com/cars" in text.lower()
    assert "2027-06-15" in text
    assert "2027-06-20" in text
    assert "assumed driver age 30" in text


def test_tavily_result_titles_are_venues():
    payload = {
        "results": [
            {
                "title": "Lotus of Siam",
                "url": "https://www.lotusofsiamlv.com/",
                "content": "Thai restaurant on East Sahara Avenue.",
            },
            {
                "title": "The Best Restaurants in Las Vegas - Eater",
                "url": "https://vegas.eater.com/",
                "content": "A city guide.",
            },
        ]
    }
    names = agent.extract_grounded_venues(__import__("json").dumps(payload))
    assert "Lotus of Siam" in names
    assert all("Best" not in name for name in names)


@pytest.mark.parametrize(
    "title",
    [
        "Restaurants Near Me",
        "OpenTable",
        "Yelp",
        "TripAdvisor",
        "Homepage",
        "Menu",
    ],
)
def test_tavily_titles_reject_platforms_and_generic_labels(title):
    payload = {
        "results": [
            {
                "title": title,
                "url": "https://example.com/",
                "content": "A listing page.",
            }
        ]
    }
    names = agent.extract_grounded_venues(__import__("json").dumps(payload))
    assert title not in names
    assert not names


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Lotus of Siam", "Lotus of Siam"),
        ("Herbs & Rye", "Herbs & Rye"),
        ("Carbone - OpenTable", "Carbone"),
        ("Carbone | Yelp", "Carbone"),
    ],
)
def test_tavily_titles_keep_real_venue_names(title, expected):
    payload = {
        "results": [
            {
                "title": title,
                "url": "https://example.com/venue",
                "content": "A restaurant listing.",
            }
        ]
    }
    names = agent.extract_grounded_venues(__import__("json").dumps(payload))
    assert expected in names
    assert title not in names or title == expected


@pytest.mark.asyncio
async def test_places_search_maps_query_to_text_query():
    seen = {}

    async def search_places(text_query: str):
        seen["text_query"] = text_query
        return {"places": [], "summary": ""}

    tool = StructuredTool.from_function(
        coroutine=search_places,
        name="search_places",
        description="places",
        args_schema={
            "type": "object",
            "properties": {"text_query": {"type": "string"}},
            "required": ["text_query"],
        },
    )
    wrapped = agent.attach_date_strip(tool)
    await wrapped.ainvoke({"query": "restaurants in Las Vegas on 2027-06-15"})
    assert seen.get("text_query") == "restaurants in Las Vegas"
    assert "query" not in seen
    assert "2027-06-15" not in str(seen)


@pytest.mark.asyncio
async def test_places_transport_error_does_not_leak_url_or_key():
    async def search_places(text_query: str):
        raise RuntimeError(
            "POST https://mapstools.googleapis.com/mcp?key=SECRET_MAPS_TOKEN&foo=bar failed"
        )

    tool = StructuredTool.from_function(
        coroutine=search_places,
        name="search_places",
        description="places",
        args_schema={
            "type": "object",
            "properties": {"text_query": {"type": "string"}},
            "required": ["text_query"],
        },
    )
    wrapped = agent.attach_date_strip(tool)
    result = await wrapped.ainvoke({"text_query": "restaurants in Las Vegas"})
    text = str(result)
    assert "SECRET_MAPS_TOKEN" not in text
    assert "mapstools.googleapis.com" not in text
    assert "key=" not in text
    assert "foo=bar" not in text
    assert "RuntimeError" in text
    assert "Places search failed" in text


@pytest.mark.asyncio
async def test_restaurants_tavily_fallback_without_key_names_no_venues(monkeypatch):
    async def specialists():
        return {"restaurant": _PlacesFailedAgent(), "bar": _PlacesFailedAgent()}

    monkeypatch.setattr(agent, "get_specialists", specialists)
    text = await agent._delegate(
        "restaurant",
        "location: Las Vegas. meal: dinner. date: 2027-06-15. party_size: 1",
        _runtime(),
    )
    assert "Lotus of Siam" not in text
    assert "unavailable" in text.lower() or "VENUES: (none)" in text


@pytest.mark.asyncio
async def test_restaurants_tavily_http_error_names_no_venues(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test")

    class Boom:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            raise RuntimeError("HTTP 500 https://api.tavily.com/search?api_key=SECRET_TAVILY")

    async def specialists():
        return {"restaurant": _PlacesFailedAgent(), "bar": _PlacesFailedAgent()}

    monkeypatch.setattr(agent, "TavilySearch", Boom)
    monkeypatch.setattr(agent, "get_specialists", specialists)
    text = await agent._delegate(
        "restaurant",
        "location: Las Vegas. meal: dinner. date: 2027-06-15. party_size: 1",
        _runtime(),
    )
    assert "Lotus of Siam" not in text
    assert "unavailable" in text.lower() or "VENUES: (none)" in text


@pytest.mark.asyncio
async def test_invalid_car_dates_surface_error_without_fallback_links(monkeypatch):
    calls = []

    async def search(location: str, pickup_date: str = "", dropoff_date: str = "", age: int = 30):
        calls.append((location, pickup_date, dropoff_date))
        return {
            "error": "invalid_date",
            "message": f"Could not parse pickup date: {pickup_date!r}.",
        }

    tool = StructuredTool.from_function(coroutine=search, name="search", description="search cars")
    wrapped = agent.attach_call_fallback(tool, "cars_alt")

    async def fake_list(name):
        calls.append(name)
        raise AssertionError("invalid dates must not fall back to Upfront")

    monkeypatch.setattr(agent, "list_server_tools", fake_list)
    result = await wrapped.ainvoke(
        {
            "location": "Las Vegas",
            "pickup_date": "not-a-date",
            "dropoff_date": "also-bad",
            "age": 30,
        }
    )
    text = str(result)
    assert "invalid" in text.lower() and "date" in text.lower()
    assert "kayak.com" not in text.lower()
    assert "cars_alt" not in calls
    assert calls == []


@pytest.mark.asyncio
async def test_reversed_car_dates_surface_error_without_fallback_links(monkeypatch):
    async def search(location: str, pickup_date: str = "", dropoff_date: str = "", age: int = 30):
        raise AssertionError("reversed dates must not reach OctoTrip")

    tool = StructuredTool.from_function(coroutine=search, name="search", description="search cars")
    wrapped = agent.attach_call_fallback(tool, "cars_alt")
    result = await wrapped.ainvoke(
        {
            "location": "Las Vegas",
            "pickup_date": "2027-06-20",
            "dropoff_date": "2027-06-15",
            "age": 30,
        }
    )
    text = str(result)
    assert "drop-off must be after pickup" in text.lower() or "invalid rental car dates" in text.lower()
    assert "kayak.com" not in text.lower()


@pytest.mark.asyncio
async def test_past_car_dates_surface_error_without_fallback_links(monkeypatch):
    monkeypatch.setenv("TRIP_PLANNER_TODAY", "2026-12-24")

    async def search(location: str, pickup_date: str = "", dropoff_date: str = "", age: int = 30):
        raise AssertionError("past dates must not reach OctoTrip")

    tool = StructuredTool.from_function(coroutine=search, name="search", description="search cars")
    wrapped = agent.attach_call_fallback(tool, "cars_alt")
    result = await wrapped.ainvoke(
        {
            "location": "Las Vegas",
            "pickup_date": "2026-06-15",
            "dropoff_date": "2026-06-20",
            "age": 30,
        }
    )
    text = str(result)
    assert "past" in text.lower()
    assert "kayak.com" not in text.lower()


@pytest.mark.asyncio
async def test_delegate_invalid_car_dates_do_not_add_kayak_links(monkeypatch):
    class DateErrorCarAgent:
        async def ainvoke(self, state, config=None):
            return {
                "messages": [
                    ToolMessage(
                        '{"error": "invalid_date", "message": "Dropoff date must be after the pickup date."}',
                        name="search",
                        tool_call_id="cars-date",
                    ),
                    AIMessage(content="The rental dates could not be searched."),
                ]
            }

    async def specialists():
        return {"rental_car": DateErrorCarAgent()}

    monkeypatch.setattr(agent, "get_specialists", specialists)
    text = await agent._delegate(
        "rental_car",
        "pickup_location: Las Vegas. dates: 2027-06-20_to_2027-06-15. driver_age: 30",
        _runtime(),
    )
    assert "invalid" in text.lower() and "date" in text.lower()
    assert "kayak.com" not in text.lower()


@pytest.mark.asyncio
async def test_octotrip_client_skips_modern_discover(monkeypatch):
    captured = {}

    class FakeAdapter:
        def __init__(self, target):
            captured["target"] = target

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def list_tools(self, cache_mode=None):
            return [SimpleNamespace(name="search")]

    import langchain.mcp as mcp_mod

    monkeypatch.setattr(mcp_mod, "MCPAdapter", FakeAdapter)
    tools = await agent.list_server_tools("cars")
    assert tools and tools[0].name == "search"
    target = captured["target"]
    mode = getattr(target, "mode", None)
    assert mode == "legacy", f"OctoTrip client mode was {mode!r}, not legacy"
