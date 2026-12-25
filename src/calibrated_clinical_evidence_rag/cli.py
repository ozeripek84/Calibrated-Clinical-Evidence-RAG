"""cce setup | ask"""

import argparse

from calibrated_clinical_evidence_rag import answer, config, guidelines


def setup(args: argparse.Namespace) -> None:
    from calibrated_clinical_evidence_rag.index import build

    cards = guidelines.fetch()
    build(cards)
    print(f"{len(cards)} recommendations from {len(guidelines.sources())} pages are ready.")


def ask(args: argparse.Namespace) -> None:
    from calibrated_clinical_evidence_rag import confidence
    from calibrated_clinical_evidence_rag.index import index, record

    hits = index().search(args.question)
    cards = [hit.card for hit in hits]
    reply = answer.ask(args.question, cards)
    closest = "\n".join(f"  {answer.cite(card)}" for card in cards[:3])
    print("Not medical advice.\n")
    if not reply.readable:
        raise SystemExit(
            "The model's reply could not be read. The guidelines may well have an answer."
        )
    if not reply.cards:
        return print(f"No answer: nothing in these guidelines is about that. Closest:\n{closest}")
    try:
        shipped = confidence.Shipped(config.LLM_MODEL)
    except LookupError as e:
        return print(f"{answer.write(reply, cards)}\n\nConfidence: unknown. {e}")
    again = answer.ask_again(args.question, cards, seed=0)
    signals = confidence.search_signals(record(hits), reply.cards)
    p = shipped(reply.said, signals, confidence.repeated(reply, again))
    if p < shipped.threshold:
        need = f"{shipped.threshold:.0%} is needed" if shipped.threshold <= 1 else "never enough"
        return print(f"No answer: {p:.0%} sure, {need}. Closest:\n{closest}")
    return print(f"{answer.write(reply, cards)}\n\nConfidence: {p:.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="cce", description=__doc__)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("setup", help="fetch the guidelines and build the index")
    p.set_defaults(run=setup)
    p = commands.add_parser("ask", help="answer one question. Not medical advice.")
    p.add_argument("question")
    p.set_defaults(run=ask)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
