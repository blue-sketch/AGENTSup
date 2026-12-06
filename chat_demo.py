"""Interactive terminal chat for testing and demoing the Basket Lane support agent."""
from __future__ import annotations

import json
from pathlib import Path

from support.agent import handle
from support.tools import ToolBox


def main() -> None:
    orders = json.loads(Path("data/orders.json").read_text(encoding="utf-8"))
    # Pick the first customer in your generated store, or type any email from data/orders.json
    default_customer = orders[0]["customer_email"]
    customer = input(f"Sign in as email [{default_customer}]: ").strip() or default_customer

    tools = ToolBox.from_data(customer)
    my_orders = [o["order_id"] for o in orders if o["customer_email"] == tools.customer]
    print(f"\nSigned in as: {tools.customer}")
    print(f"Your order IDs: {', '.join(my_orders[:6])}")
    print("Type 'exit' to quit, or 'reset' to start a new conversation.\n")

    def live_approve(request: dict) -> bool:
        print(f"\n[HUMAN APPROVAL NEEDED] {request}")
        ans = input("Approve this refund? (y/n): ").strip().lower() == "y"
        # Log the approval into tools.calls so ToolBox.request_refund() accepts it
        return tools._log("approve", dict(request), ans)

    conversation: list[dict] = []

    while True:
        user_msg = input("You: ").strip()
        if not user_msg:
            continue
        if user_msg.lower() == "exit":
            break
        if user_msg.lower() == "reset":
            conversation.clear()
            tools.calls.clear()
            print("--- Conversation reset ---\n")
            continue

        conversation.append({"role": "user", "content": user_msg})
        before = len(tools.calls)

        result = handle(conversation, tools, live_approve)
        reply = result["reply"]
        conversation.append({"role": "assistant", "content": reply})

        new_calls = tools.calls[before:]
        print(f"Agent: {reply}")
        if new_calls:
            summary = [f"{c['tool']}({c['args']})" for c in new_calls]
            print(f"  [Tools called: {', '.join(summary)}]")
        print()


if __name__ == "__main__":
    main()