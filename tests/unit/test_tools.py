"""Refund and order tools: business rules from POL-RET-01 and POL-RET-02."""

import pytest

from app.tools import calculate_refund, get_order_status, run_tool, search_help_center

pytestmark = pytest.mark.offline


def test_order_lookup_is_case_insensitive():
    assert get_order_status(" bc-1002 ")["status"] == "Shipped"


def test_unknown_order_returns_error():
    assert "error" in get_order_status("BC-9999")


def test_full_refund_inside_window():
    assert calculate_refund("BC-1001", "good") == {
        "eligible": True, "refund_amount": 2499, "refund_percent": 100, "policy": "POL-RET-02"
    }


def test_damaged_item_gets_80_percent():
    result = calculate_refund("BC-1004", "damaged")
    assert result["refund_amount"] == 5599 and result["refund_percent"] == 80


def test_return_window_passed():
    result = calculate_refund("BC-1003", "good")
    assert result["eligible"] is False and "30 days" in result["reason"]


def test_in_ear_audio_has_14_day_window():
    from app.tools import ORDERS

    original = ORDERS["BC-1001"]["days_since_delivery"]
    ORDERS["BC-1001"]["days_since_delivery"] = 15
    try:
        assert calculate_refund("BC-1001")["eligible"] is False
    finally:
        ORDERS["BC-1001"]["days_since_delivery"] = original


@pytest.mark.parametrize("order_id", ["BC-1002", "BC-1005"])
def test_undelivered_orders_are_not_refundable(order_id):
    assert calculate_refund(order_id)["eligible"] is False


def test_help_center_search_returns_policy_text():
    results = search_help_center("failed delivery attempts")["results"]
    assert any("POL-SHP-03" in r for r in results)


def test_run_tool_handles_unknown_tool_and_bad_arguments():
    assert "Unknown tool" in run_tool("delete_everything", {})["error"]
    assert "Bad arguments" in run_tool("get_order_status", {"wrong": 1})["error"]
