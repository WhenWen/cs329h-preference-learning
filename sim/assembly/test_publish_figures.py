"""Regression for the r21129 Path-plus-str publication crash. Run on CPU hosts."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from publish93 import realdata_figures


def main():
    with TemporaryDirectory() as td:
        root = Path(td)
        resdir = root / "results"
        resdir.mkdir()
        fetched = root / "fetch" / "r21129"
        fetched.mkdir(parents=True)
        shared = root / "shared"
        (shared / "figures").mkdir(parents=True)
        (resdir / "n97-real-data.json").write_text(json.dumps({"rows": [
            {"node": "n23", "final_read": "r_fixture"},
            {"node": "n21", "final_read": None},
        ]}))
        cache = root / "realdata" / "r_fixture"
        cache.mkdir(parents=True)
        (cache / ".done").write_text("")
        png = b"PNG fixture: preserve exact bytes"
        pdf = b"PDF fixture: preserve exact bytes"
        (cache / "pooled.png").write_bytes(png)
        (cache / "pooled.pdf").write_bytes(pdf)
        (cache / "only-png.png").write_bytes(png)
        with patch("subprocess.run", side_effect=AssertionError("cached figures must not refetch")):
            links = realdata_figures(resdir, fetched, shared)
            assert len(links) == 2
            assert (shared / "figures/n97-n23-pooled.png").read_bytes() == png
            assert (shared / "figures/n97-n23-pooled.pdf").read_bytes() == pdf
            assert (shared / "figures/n97-n23-only-png.png").read_bytes() == png
            assert not (shared / "figures/n97-n23-only-png.pdf").exists()
            assert any("../figures/n97-n23-pooled.png" in s and "pooled real-data dynamics" in s for s in links)
            assert realdata_figures(resdir, fetched, shared) == links
    out = Path(os.environ["LOOP_RUN_DIR"])
    (out / "result.json").write_text(json.dumps({"metrics": {"publication_figure_copy_pass": 1, "idempotent_copy_pass": 1}}))
    print("PNG/PDF publication, PNG-only, cached retrieval, and idempotent copy passed", flush=True)


if __name__ == "__main__":
    main()
