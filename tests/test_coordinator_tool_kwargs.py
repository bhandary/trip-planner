"""Coordinator tools must accept the flat kwargs a hosted model actually sends."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import agent

SCREENSHOT_RESTAURANTS = {
    "location": "Bengaluru",
    "meal": "all-day",
    "date": "2027-02-06",
    "party_size": "1",
    "dietary_needs": "",
}
SCREENSHOT_BARS = {
    "neighborhood": "Bengaluru",
    "night": "2027-02-05",
    "venue_type": "bar",
}
SIBLING_FLAT_KWARGS = {
    "search_flights": {
        "origin": "SFO",
        "destination": "Bengaluru",
        "dates": "2027-02-05 to 2027-02-08",
    },
    "search_hotels": {
        "destination": "Bengaluru",
        "dates": "2027-02-05 to 2027-02-08",
        "guests": "1",
        "rooms": "1",
        "preferences": "",
    },
    "suggest_rental_cars": {
        "pickup_location": "Bengaluru",
        "dates": "2027-02-05 to 2027-02-08",
        "driver_age": "30",
    },
    "suggest_restaurants": SCREENSHOT_RESTAURANTS,
    "suggest_bars": SCREENSHOT_BARS,
}

SPECIALIST_TOOLS = tuple(SIBLING_FLAT_KWARGS)


@pytest.fixture(autouse=True)
def _offline_tools(monkeypatch):
    monkeypatch.delenv("GOOGLE_MAPS_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("TRIP_PLANNER_FAKE_LLM", "1")
    agent.clear_mcp_cache()

    async def fake_list(name):
        raise ConnectionError(f"{name} offline in test")

    monkeypatch.setattr(agent, "list_server_tools", fake_list)
    yield
    agent.clear_mcp_cache()


def _schema(tool) -> dict:
    return tool.tool_call_schema.model_json_schema()


class _OneToolModel(agent.FakeTripModel):
    """Call one coordinator tool with the given kwargs, then stop."""

    tool_name: str = ""
    tool_args: dict = {}

    def _respond(self, messages):
        names = agent._tool_names(self.bound_tools)
        called = agent._called_tools(messages)
        system = agent._system_text(messages)
        coordinator = "trip planner coordinator" in system or (
            "update_state" in names and "search_flights" in names
        )
        if coordinator:
            if self.tool_name in names and self.tool_name not in called:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": self.tool_name,
                            "args": dict(self.tool_args),
                            "id": f"call_{self.tool_name}",
                            "type": "tool_call",
                        }
                    ],
                )
            blobs = [
                f"{message.name}: {message.content}"
                for message in messages
                if isinstance(message, ToolMessage)
            ]
            return AIMessage(content="\n".join(blobs) or "done")
        return AIMessage(content="specialist notes")


async def _invoke_through_graph(tool_name: str, tool_args: dict) -> ToolMessage:
    model = _OneToolModel(tool_name=tool_name, tool_args=tool_args)
    planner = agent.create_agent(
        model,
        tools=agent.COORDINATOR_TOOLS,
        system_prompt=agent.COORDINATOR_PROMPT,
        state_schema=agent.TripState,
        name="trip_planner",
    )
    final = await planner.ainvoke(
        {"messages": [{"role": "user", "content": "Plan Bengaluru"}]},
        config={"recursion_limit": 12},
    )
    matches = [
        message
        for message in final["messages"]
        if isinstance(message, ToolMessage) and message.name == tool_name
    ]
    assert matches, f"{tool_name} was not invoked"
    return matches[0]


def test_specialist_schemas_expose_flat_fields_not_a_required_request():
    expected = {
        "search_flights": {"origin", "destination", "dates"},
        "search_hotels": {"destination", "dates", "guests", "rooms"},
        "suggest_rental_cars": {"pickup_location", "dates"},
        "suggest_restaurants": {"location", "meal", "date", "party_size"},
        "suggest_bars": {"neighborhood", "night", "venue_type"},
    }
    tools = {tool.name: tool for tool in agent.COORDINATOR_TOOLS}
    for name, fields in expected.items():
        schema = _schema(tools[name])
        properties = set(schema.get("properties") or {})
        required = set(schema.get("required") or [])
        assert fields <= properties, f"{name} schema missing {fields - properties}"
        assert "request" not in required, f"{name} still requires request"
        assert "runtime" not in properties


def test_already_flat_tools_keep_their_schemas():
    tools = {tool.name: tool for tool in agent.COORDINATOR_TOOLS}
    update_schema = _schema(tools["update_state"])
    assert set(update_schema["required"]) == {
        "origin",
        "destination",
        "guest_count",
        "genre",
    }
    search_schema = _schema(tools["web_search"])
    assert set(search_schema["required"]) == {
        "query",
        "search_number",
        "max_search_number",
    }


@pytest.mark.asyncio
async def test_suggest_restaurants_accepts_screenshot_kwargs():
    message = await _invoke_through_graph("suggest_restaurants", SCREENSHOT_RESTAURANTS)
    assert "request: Field required" not in str(message.content)
    assert "Field required" not in str(message.content)
    assert getattr(message, "status", "success") != "error"


@pytest.mark.asyncio
async def test_suggest_bars_accepts_screenshot_kwargs():
    message = await _invoke_through_graph("suggest_bars", SCREENSHOT_BARS)
    assert "request: Field required" not in str(message.content)
    assert "Field required" not in str(message.content)
    assert getattr(message, "status", "success") != "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", SPECIALIST_TOOLS)
async def test_specialist_tools_accept_flat_kwargs(tool_name):
    message = await _invoke_through_graph(tool_name, SIBLING_FLAT_KWARGS[tool_name])
    assert "request: Field required" not in str(message.content)
    assert "Field required" not in str(message.content)
    assert getattr(message, "status", "success") != "error"


@pytest.mark.asyncio
async def test_specialist_tools_still_accept_a_request_string():
    message = await _invoke_through_graph(
        "suggest_restaurants",
        {"request": "Bengaluru restaurants for 1 on 2027-02-06"},
    )
    assert "Field required" not in str(message.content)
    assert getattr(message, "status", "success") != "error"


@pytest.mark.asyncio
async def test_web_search_coerces_string_counters():
    result = await agent.web_search.ainvoke(
        {"query": "lisbon events", "search_number": "1", "max_search_number": "3"}
    )
    assert "TAVILY_API_KEY" in result["error"]
