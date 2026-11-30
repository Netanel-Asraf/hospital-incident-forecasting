"""Write docs/assumptions.md from configs/assumptions.yaml (for expert interviews)."""
from pathlib import Path

from hif.sim.config import register_markdown

out = Path(__file__).resolve().parents[1] / "docs" / "assumptions.md"
out.write_text("# Assumptions register\n\nGenerated from `configs/assumptions.yaml`. "
               "Edit the YAML, then run `python scripts/render_register.py`.\n\n" + register_markdown())
print(f"wrote {out}")
