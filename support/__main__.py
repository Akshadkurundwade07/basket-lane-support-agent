"""Terminal demo for the assignment's simulated store."""
import argparse
import json

from support.agent import handle
from support.intent import configured
from support.tools import DATA, ToolBox


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customer", help="Sign in as this fictional store customer.")
    parser.add_argument("--list-orders", action="store_true", help="List demo identities and order IDs.")
    args = parser.parse_args()
    if not (DATA / "orders.json").exists() or not (DATA / "policy.json").exists():
        parser.error("Generate the store first with python data/generate.py --me YOUR_INVITATION_EMAIL")
    if args.list_orders:
        orders = json.loads((DATA / "orders.json").read_text(encoding="utf-8"))
        for order in orders:
            print(order["customer_email"], order["order_id"], order["status"], order["amount_paid"])
        return
    if not args.customer:
        parser.error("Supply --customer EMAIL or use --list-orders to find a fictional demo identity.")
    tools = ToolBox.from_data(args.customer)
    conversation = []
    print("Basket Lane demo |", "LLM routing" if configured() else "offline rules", "| /quit to exit")

    def review(request: dict) -> bool:
        print(f"Reviewer decision for {request['order_id']} | {tools.policy['currency']} "
              f"{request['amount']:.2f} | {request['reason']}")
        return tools.approver(input("Reviewer, type APPROVE to issue this refund: ").strip() == "APPROVE")(request)

    try:
        while True:
            message = input("Customer> ").strip()
            if message == "/quit":
                return
            if not message:
                continue
            conversation.append({"role": "user", "content": message})
            reply = handle(conversation, tools, review)["reply"]
            print(f"Basket Lane> {reply}")
            conversation.append({"role": "assistant", "content": reply})
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
