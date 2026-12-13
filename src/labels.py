# Business rules that turn a predicted intent into a team and an urgency level.
# Kept in one file so training data and the live API use the same rules.

INTENT_TO_TEAM = {
    # Orders
    "cancel_order": "Orders",
    "change_order": "Orders",
    "place_order": "Orders",
    "track_order": "Orders",
    # Billing & Payments
    "check_cancellation_fee": "Billing & Payments",
    "check_invoice": "Billing & Payments",
    "get_invoice": "Billing & Payments",
    "check_payment_methods": "Billing & Payments",
    "payment_issue": "Billing & Payments",
    "check_refund_policy": "Billing & Payments",
    "get_refund": "Billing & Payments",
    "track_refund": "Billing & Payments",
    # Account Support
    "create_account": "Account Support",
    "delete_account": "Account Support",
    "edit_account": "Account Support",
    "recover_password": "Account Support",
    "registration_problems": "Account Support",
    "switch_account": "Account Support",
    # Delivery & Shipping
    "change_shipping_address": "Delivery & Shipping",
    "set_up_shipping_address": "Delivery & Shipping",
    "delivery_options": "Delivery & Shipping",
    "delivery_period": "Delivery & Shipping",
    # Customer Care
    "complaint": "Customer Care",
    "contact_customer_service": "Customer Care",
    "contact_human_agent": "Customer Care",
    "review": "Customer Care",
    "newsletter_subscription": "Customer Care",
}

HIGH_URGENCY = {"payment_issue", "complaint", "contact_human_agent"}
MEDIUM_URGENCY = {
    "cancel_order", "change_order", "change_shipping_address", "get_refund",
    "track_refund", "track_order", "recover_password", "registration_problems",
    "delete_account",
}
# Everything else is "low"

URGENT_WORDS = [
    "urgent", "asap", "immediately", "right now",
    "charged twice", "double charged", "fraud", "scam", "unacceptable",
]
LEVELS = ["low", "medium", "high"]


def get_team(intent: str) -> str:
    return INTENT_TO_TEAM.get(intent, "General Support")


def get_urgency(text: str, intent: str) -> str:
    if intent in HIGH_URGENCY:
        level = "high"
    elif intent in MEDIUM_URGENCY:
        level = "medium"
    else:
        level = "low"

    # Urgent wording bumps the level up by one (max "high")
    text_lower = text.lower()
    if any(word in text_lower for word in URGENT_WORDS) or "!!" in text:
        level = LEVELS[min(LEVELS.index(level) + 1, 2)]

    return level