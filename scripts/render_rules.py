"""Write docs/rules.md from configs/rules.yaml (to review with the advisor)."""
from pathlib import Path

from hif.sim.rules import rules_markdown

out = Path(__file__).resolve().parents[1] / "docs" / "rules.md"
out.write_text(
    "# Violence rules (generator v2)\n\n"
    "Generated from `configs/rules.yaml`. Edit the YAML, then run "
    "`python scripts/render_rules.py`.\n\n"
    "Shapes and directions come from the meeting with Eran Treister on 2026-12-14. "
    "All numbers are placeholders.\n\n" + rules_markdown(),
    encoding="utf-8",
)
print(f"wrote {out}")
