"""cce setup | ask"""

import argparse

from calibrated_clinical_evidence_rag import answer, guidelines


def setup(args: argparse.Namespace) -> None:
    from calibrated_clinical_evidence_rag.index import build

    cards = guidelines.fetch()
    build(cards)
    print(f"{len(cards)} recommendations from {len(guidelines.sources())} pages are ready.")


def ask(args: argparse.Namespace) -> None:
    from calibrated_clinical_evidence_rag.index import index

    hits = index().search(args.question)
    cards = [hit.card for hit in hits]
    reply = answer.ask(args.question, cards)
    print(answer.write(reply, cards))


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
