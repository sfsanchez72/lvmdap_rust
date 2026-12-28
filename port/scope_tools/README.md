Regenerates docs/pending_scope.md and port/pending_scope_counts.json, given a PENDING list (stage<TAB>id) exported from the ledger.
Run with REF = the pinned 2.1.6 tree:

    python3 -I scan.py REF pending.tsv scan.json
    python3 -I reach.py REF
    python3 classify.py
    python3 final.py
    python3 -I gui.py REF
    python3 doc.py docs/pending_scope.md port/pending_scope_counts.json

final.py holds the reviewed manual classes for the live non-GUI items. gui.py splits GUI-script methods into B/C by a
source test.
