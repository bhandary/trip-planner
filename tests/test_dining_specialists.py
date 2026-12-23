"""Dated trips must still call restaurant and bar specialists."""

from __future__ import annotations

import re

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import agent

GOA_TRIP = "personal trip to Goa from Bangalore, Feb 7 to Feb 9, 1 guest"
RESTAURANT = "Time Out Market"
BAR = "Park Bar"


class _VenueAgent:
    def __init__(self, heading: str, prose: str):
        self.heading = heading
        self.prose = prose

    async def ainvoke(self, state, config=None):
        evidence = f"## {self.heading}\ncheck hours before going"
        return {
            "messages": [
                ToolMessage(evidence, name="search_places", tool_call_id=f"place_{self.heading}"),
                AIMessage(content=self.prose),
            ]
        }


class FactsFollowingModel(agent.FakeTripModel):
    """Coordinator that searches only the specialists named in the facts note."""

    def _coordinate(self, messages, names, user):
        called = agent._called_tools(messages)
        destination = agent._infer_destination(user)
        if "update_state" in names and "update_state" not in called:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "update_state",
                        "args": {
                            "origin": agent._infer_origin(user),
                            "destination": destination,
                            "guest_count": agent._infer_guests(user),
                            "genre": "personal",
                        },
                        "id": "call_update_state",
                        "type": "tool_call",
                    }
                ],
            )
        for name in _searches_from_facts(messages):
            if name not in names or name in called:
                continue
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": name,
                        "args": agent._fake_specialist_args(
                            name,
                            user or f"Plan the trip to {destination}.",
                            destination,
                            agent._infer_guests(user),
                        ),
                        "id": f"call_{name}",
                        "type": "tool_call",
                    }
                ],
            )
        sections = []
        for message in messages:
            if isinstance(message, ToolMessage):
                title = getattr(message, "name", None) or "tool"
                sections.append(f"{title}: {agent._message_text(message.content)}")
        body = "\n\n".join(sections) if sections else "No specialist results."
        return AIMessage(content=f"Trip plan for {destination}\n\n{body}")


def _searches_from_facts(messages) -> list[str]:
    note = agent._latest_facts_note(messages).lower()
    if not note:
        return [
            "search_flights",
            "search_hotels",
            "suggest_rental_cars",
            "suggest_restaurants",
            "suggest_bars",
        ]
    order: list[str] = []
    if "flight" in note:
        order.append("search_flights")
    if "hotel" in note:
        order.append("search_hotels")
    if "car" in note:
        order.append("suggest_rental_cars")
    if "restaurant" in note:
        order.append("suggest_restaurants")
    if re.search(r"\bbars?\b", note):
        order.append("suggest_bars")
    return order


@pytest.fixture(autouse=True)
def _offline_dining(monkeypatch):
    monkeypatch.delenv("GOOGLE_MAPS_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("TRIP_PLANNER_FAKE_LLM", "1")
    agent.set_planner_today(None)
    agent.clear_mcp_cache()

    async def fake_list(name):
        raise ConnectionError(f"{name} offline in test")

    monkeypatch.setattr(agent, "list_server_tools", fake_list)

    original = agent.get_specialists

    async def specialists_with_venues():
        specialists = dict(await original())
        specialists["restaurant"] = _VenueAgent(RESTAURANT, f"Dinner at {RESTAURANT}.")
        specialists["bar"] = _VenueAgent(BAR, f"Drinks at {BAR}.")
        return specialists

    monkeypatch.setattr(agent, "get_specialists", specialists_with_venues)
    yield
    agent.clear_mcp_cache()
    agent.set_planner_today(None)


def _planner():
    return agent.create_agent(
        FactsFollowingModel(),
        tools=agent.COORDINATOR_TOOLS,
        system_prompt=agent.COORDINATOR_PROMPT,
        state_schema=agent.TripState,
        middleware=[agent.capture_middleware, agent.coordinator_postcheck_middleware],
        name="trip_planner",
    )


@pytest.mark.asyncio
async def test_dated_trip_calls_dining_specialists_and_returns_venues():
    planner = _planner()
    final = await planner.ainvoke(
        {"messages": [{"role": "user", "content": GOA_TRIP}]},
        config={"recursion_limit": 40},
    )
    called = {
        call["name"]
        for message in final["messages"]
        if isinstance(message, AIMessage)
        for call in (message.tool_calls or [])
    }
    assert "suggest_restaurants" in called
    assert "suggest_bars" in called

    tools = {
        message.name: message
        for message in final["messages"]
        if isinstance(message, ToolMessage)
    }
    for name in ("suggest_restaurants", "suggest_bars"):
        assert name in tools, f"{name} was not invoked"
        assert getattr(tools[name], "status", "success") != "error"
        assert "Field required" not in str(tools[name].content)
        assert "specialist failed" not in str(tools[name].content)

    assert RESTAURANT in str(tools["suggest_restaurants"].content)
    assert BAR in str(tools["suggest_bars"].content)
    assert "VENUES:" in str(tools["suggest_restaurants"].content)
    assert "VENUES:" in str(tools["suggest_bars"].content)

    text = agent.final_text(final)
    assert RESTAURANT in text
    assert BAR in text
    facts = [
        agent._message_text(getattr(message, "content", ""))
        for message in final["messages"]
        if agent._message_text(getattr(message, "content", "")).startswith("Resolved trip facts:")
    ]
    assert facts, "dated trip did not inject a facts note"
    assert "restaurant" in facts[-1].lower()
    assert re.search(r"\bbars?\b", facts[-1].lower())
