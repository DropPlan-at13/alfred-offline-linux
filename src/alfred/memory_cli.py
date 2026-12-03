"""Inspect and manage ALFRED's memory. Usage: alfred-memory <command>

  list                    facts stored about you (with provenance)
  add "<text>"            store a fact you state (sensitive content is refused)
  forget <id>             delete one fact
  search "<words>"        search past conversations
  conversations           recent conversations
  audit                   the memory change log
  export                  all facts as JSON
  clear                   delete ALL facts (asks you to type CONFIRM)
"""
from __future__ import annotations

import argparse
import json
import sys

from alfred.config.settings import load_settings
from alfred.memory.setup import open_memory


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="alfred-memory", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("conversations")
    sub.add_parser("audit")
    sub.add_parser("export")
    sub.add_parser("clear")
    p_add = sub.add_parser("add"); p_add.add_argument("text")
    p_forget = sub.add_parser("forget"); p_forget.add_argument("id", type=int)
    p_search = sub.add_parser("search"); p_search.add_argument("words", nargs="+")
    args = ap.parse_args(argv)

    store = open_memory(load_settings())
    if args.cmd == "list":
        facts = store.list_facts()
        if not facts:
            print("No facts stored.")
        for f in facts:
            print(f"{f.id:>4}  [{f.provenance}]  {f.text}   (updated {f.updated_at})")
    elif args.cmd == "add":
        r = store.add_fact(args.text)
        print(r.message)
        return 0 if r.status in ("added", "duplicate", "updated") else 1
    elif args.cmd == "forget":
        ok = store.delete_fact(args.id)
        print(f"Deleted fact {args.id}." if ok else f"No fact {args.id}.")
        return 0 if ok else 1
    elif args.cmd == "search":
        rows = store.search_messages(" ".join(args.words), limit=20)
        for r in rows:
            print(f"[conv {r['conversation_id']} {r['created_at']}] {r['role']}: {r['content']}")
        if not rows:
            print("No matches.")
    elif args.cmd == "conversations":
        for c in store.recent_conversations(20):
            print(f"conv {c['id']:>4}  {c['started_at']}  {c['channel']:<5}  {c['messages']} messages")
    elif args.cmd == "audit":
        for row in store.audit(100):
            print(f"{row['at']}  {row['action']:<16} fact={row['fact_id']}  {row['detail'] or ''}")
    elif args.cmd == "export":
        print(json.dumps([f.__dict__ for f in store.list_facts()], indent=2))
    elif args.cmd == "clear":
        n = len(store.list_facts())
        typed = input(f"This deletes {n} fact(s). Type CONFIRM to continue: ").strip()
        if typed != "CONFIRM":
            print("Cancelled.")
            return 1
        store.clear_all()
        print("All facts deleted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
