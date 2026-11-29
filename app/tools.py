"""Tools the support agent can call, backed by a fake in-memory order store."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.retriever import Retriever

ORDERS: dict[str, dict[str, Any]] = {
    "BC-1001": {"item": "Wireless earbuds", "category": "in-ear audio", "price": 2499,
                "status": "Delivered", "days_since_delivery": 5},
    "BC-1002": {"item": "Bluetooth speaker", "category": "audio", "price": 3999,
                "status": "Shipped", "expected_in_days": 2},
    "BC-1003": {"item": "14-inch laptop", "category": "laptop", "price": 54999,
                "status": "Delivered", "days_since_delivery": 40},
    "BC-1004": {"item": "Smartwatch", "category": "wearable", "price": 6999,
                "status": "Delivered", "days_since_delivery": 12},
    "BC-1005": {"item": "Phone charger", "category": "accessory", "price": 899,
                "status": "Cancelled"},
}

RETURN_WINDOW_DAYS = 30
IN_EAR_RETURN_WINDOW_DAYS = 14
DAMAGED_REFUND_RATE = 0.8

_retriever: Retriever | None = None


def get_order_status(order_id: str) -> dict[str, Any]:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"error": f"Order {order_id} not found"}
    return {"order_id": order_id.strip().upper(), **order}


def calculate_refund(order_id: str, condition: str = "good") -> dict[str, Any]:
    """Refund rules from POL-RET-01 and POL-RET-02."""
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"error": f"Order {order_id} not found"}
    if order["status"] != "Delivered":
        return {"eligible": False, "reason": f"Order is {order['status'].lower()}, not delivered"}

    window = IN_EAR_RETURN_WINDOW_DAYS if order["category"] == "in-ear audio" else RETURN_WINDOW_DAYS
    if order["days_since_delivery"] > window:
        return {"eligible": False, "reason": f"Return window of {window} days has passed", "policy": "POL-RET-01"}

    rate = DAMAGED_REFUND_RATE if condition.lower() == "damaged" else 1.0
    return {
        "eligible": True,
        "refund_amount": round(order["price"] * rate),
        "refund_percent": int(rate * 100),
        "policy": "POL-RET-02",
    }


def search_help_center(query: str) -> dict[str, Any]:
    global _retriever
    _retriever = _retriever or Retriever()
    return {"results": [chunk.render() for chunk in _retriever.retrieve(query, top_k=2)]}


TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_order_status": get_order_status,
    "calculate_refund": calculate_refund,
    "search_help_center": search_help_center,
}

TOOL_DESCRIPTIONS = {
    "get_order_status": "Look up an order's item, price, status and days since delivery by order ID.",
    "calculate_refund": (
        "Calculate whether an order can be returned and the refund amount. "
        "condition must be 'good' (undamaged, all accessories included) or 'damaged' (damaged or missing accessories)."
    ),
    "search_help_center": "Search BrightCart help-center policies for a topic.",
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": TOOL_DESCRIPTIONS["get_order_status"],
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. BC-1001"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": TOOL_DESCRIPTIONS["calculate_refund"],
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID, e.g. BC-1001"},
                    "condition": {"type": "string", "enum": ["good", "damaged"],
                                  "description": "Condition of the returned item"},
                },
                "required": ["order_id", "condition"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_help_center",
            "description": TOOL_DESCRIPTIONS["search_help_center"],
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to search for"}},
                "required": ["query"],
            },
        },
    },
]


def run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"Unknown tool {name}"}
    try:
        return function(**arguments)
    except TypeError as error:
        return {"error": f"Bad arguments for {name}: {error}"}
