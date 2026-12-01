"""The three tools of the support agent. All data is made up and kept in memory."""

from __future__ import annotations

from langchain_core.tools import tool

ARTICLES: dict[str, str] = {
    "password": (
        "To reset your password, open Settings and choose Forgot password. "
        "We email a reset link that expires after 30 minutes."
    ),
    "email": (
        "To change your email address, open Settings, then Profile. "
        "You must confirm the new address from the verification message."
    ),
    "delete": (
        "To delete your account, open Settings, then Privacy. "
        "Deletion is permanent after a 14 day grace period."
    ),
    "refund": (
        "Refunds are available within 30 days of purchase. "
        "The money returns to the original payment method in 5 to 7 business days."
    ),
    "invoice": (
        "Invoices are listed under Billing, then History. You can download each invoice as a PDF."
    ),
    "charge": (
        "A duplicate charge is usually a temporary authorization hold. "
        "Holds disappear within 3 business days."
    ),
    "subscription": (
        "You can cancel your subscription under Billing, then Plan. "
        "Access continues until the end of the billing period."
    ),
    "crash": (
        "If the app crashes, update to the latest version and restart your device. "
        "If it still crashes, reinstall the app."
    ),
    "sync": (
        "If sync is stuck, check your connection, then sign out and sign in again. "
        "Sync resumes automatically."
    ),
    "notification": (
        "To fix missing notifications, enable them in device settings "
        "and turn off battery saver for the app."
    ),
    "shipping": (
        "Standard shipping takes 3 to 5 business days. Express shipping takes 1 to 2 business days."
    ),
    "security": (
        "Turn on two factor authentication under Settings, then Security. "
        "We recommend an authenticator app."
    ),
}

ORDERS: dict[str, str] = {
    "A1001": "Order A1001 has shipped and arrives on Thursday.",
    "A1002": "Order A1002 is being packed and ships tomorrow.",
    "A1003": "Order A1003 was delivered on Monday.",
    "A1004": "Order A1004 is delayed by the carrier and arrives next week.",
    "A1005": "Order A1005 was cancelled and refunded.",
}


@tool
def search_kb(topic: str) -> str:
    """Look up the help article for a topic."""
    return ARTICLES.get(topic, "No article found for that topic.")


@tool
def get_order_status(order_id: str) -> str:
    """Return the current status of an order."""
    return ORDERS.get(order_id.upper(), f"Order {order_id} was not found.")


@tool
def create_ticket(summary: str, priority: str) -> str:
    """Open a support ticket for a human agent."""
    number = 1000 + sum(summary.encode("utf-8")) % 9000
    return f"Ticket T-{number} created with {priority} priority."
