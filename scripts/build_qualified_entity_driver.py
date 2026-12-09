"""Create a distinct AR3 driver, without modifying the frozen AR2/AR3 v1 driver."""

from argparse import ArgumentParser
from pathlib import Path


def build_driver(base, extra):
    changes = (
        ('    args = parser.parse_args()\n',
         '    parser.add_argument("--audit-diagnostic-summary", type=Path, required=True)\n'
         '    parser.add_argument("--qualification-seeds", type=int, default=8)\n'
         '    args = parser.parse_args()\n'
         '    if args.mode != "dagger" or args.qualification_seeds < 1:\n'
         '        parser.error("Qualified audit driver requires dagger and positive qualification count")\n'),
        ('    source_manifest, dataset, models = verify_source(args, vocab)\n',
         '    source_manifest, dataset, models = verify_source(args, vocab)\n'
         '    args.audit_engine_info = verify_qualified_engine(args, source_manifest)\n'),
        ('        verified = audit(args, cpu, teacher if args.teacher_device == "cuda" else None)\n',
         '        verified = qualified_audit(args, cpu, teacher if args.teacher_device == "cuda" else None, initial)\n'),
        ('    if verified["status"] != "passed" or not verified["checks"] or not all(c["passed"] for c in verified["checks"]):\n',
         '    validate_qualified_report(args, verified)\n'
         '    if verified["status"] != "passed" or not verified["checks"] or not all(c["passed"] for c in verified["checks"]):\n'),
        ('    return dict(audit=verified["status"], dataset=dict(train_labels=dict(tg), validation_labels=dict(vg)),\n',
         '    return dict(audit=verified["status"], audit_protocol=verified["protocol"],\n'
         '                audit_engine_info=verified["audit_engine_info"],\n'
         '                dataset=dict(train_labels=dict(tg), validation_labels=dict(vg)),\n'),
        ('if __name__ == "__main__":\n', extra.rstrip() + '\n\n\nif __name__ == "__main__":\n'),
    )
    for old, new in changes:
        if base.count(old) != 1:
            raise ValueError(f"Qualified driver marker missing or ambiguous: {old!r}")
        base = base.replace(old, new)
    compile(base, "<qualified-entity-driver>", "exec")
    return base


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    result = build_driver((root / "study_entity_followup.py").read_text(encoding="utf-8"),
                          (root / "qualified_entity_audit.py").read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(result, encoding="utf-8", newline="\n")
