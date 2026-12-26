"""Continue the unfinished Colab runs on Kaggle (free 30 GPU-h/week) from the checkpoint sets rescued on Colab.

Same experiment, other platform: the notebook is built from the SAME cells as colab/notebooks/<tag>.ipynb
(make_colab_notebook.py: CONFIG, SETUP, DATA, CHECK, LIBCELL, TRAIN, PLOTS, SUMMARY); only the platform glue changes:
  * paths: /content -> /kaggle/working (input/work/out) and the dataset is attached as a Kaggle input (no download);
  * resume: the rescued set (results/<tag>/resume/<key>__*) + state.json are packed into one private Kaggle dataset
    <user>/aap-colab-resume (one folder per tag); a prelude cell copies them to the flat names the TRAIN cell restores
    from (/kaggle/working/resume__<key>__...), exactly as run_colab.sh uploads them on Colab;
  * output: Kaggle keeps /kaggle/working/out; fetch it with `kaggle kernels output`.

Usage (inside the colab-cli container):
  python3 make_kaggle_resume.py dataset            # build kaggle_resume/dataset/ (+ metadata) from results/*/resume
  python3 make_kaggle_resume.py kernel <tag> ...   # build kaggle_resume/kernels/<tag>/ (notebook + metadata)
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "kaggle_resume"
USER = "trungdngl"
RESUME_DS = f"{USER}/aap-colab-resume"
DATA_DS = "quocdatlam/ppe-unified-v1fix-v11"
WHEELS_DS = f"{USER}/aap-offline-wheels"       # make_wheels.sh: ultralytics/rfdetr/pycocotools for Python 3.13

PRELUDE = '''# ---- Kaggle glue: rescued checkpoint set -> the flat files the TRAIN cell restores from ----
import glob, os, shutil
TAG = {tag!r}
src = [d for d in glob.glob(f"/kaggle/input/**/{{TAG}}", recursive=True) if os.path.isdir(d)]
assert src, f"attach the dataset {resume_ds} (folder {{TAG}}/ not found under /kaggle/input)"
src = src[0]; os.makedirs("/kaggle/working", exist_ok=True)
for f in sorted(os.listdir(src)):
    p = os.path.join(src, f)
    if f == "state.json": shutil.copy(p, "/kaggle/working/resume_state.json")
    elif "__" in f: shutil.copy(p, f"/kaggle/working/resume__{{f}}")
print("resume files:", sorted(os.listdir("/kaggle/working")))
'''


def dataset():
    d = OUT / "dataset"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    tags = []
    for tag_dir in sorted((HERE / "results").glob("h*")):
        files = [f for f in (tag_dir / "resume").glob("*__*") if ".part" not in f.name]
        if not files:
            continue
        t = d / tag_dir.name
        t.mkdir()
        for f in files:
            shutil.copy2(f, t / f.name)
        if (tag_dir / "state.json").exists():
            shutil.copy2(tag_dir / "state.json", t / "state.json")
        ep = sorted((tag_dir / "resume").glob("*.epoch"))
        tags.append((tag_dir.name, ep[0].read_text().strip() if ep else "?"))
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": "aap-colab-resume", "id": RESUME_DS, "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    (d / "README.md").write_text("Checkpoint sets rescued from Colab (private). " +
                                 ", ".join(f"{t}: epoch {e}" for t, e in tags) + "\n")
    print("dataset folder:", d, tags)


def kernel(tag):
    nb = json.loads((HERE / "notebooks" / f"{tag}.ipynb").read_text(encoding="utf-8"))
    cells = nb["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    # cells: 0 CONFIG 1 SETUP 2 DOWNLOAD 3 DATA 4 CHECK 5 LIBCELL 6 TRAIN 7 PLOTS 8 SUMMARY
    def src(c):
        return "".join(c["source"]).replace("/content/", "/kaggle/working/").replace('"/content"', '"/kaggle/working"')
    cfg = src(code[0])
    assert '"/kaggle/working/input"' in cfg, "CONFIG paths changed - update make_kaggle_resume.py"
    # dataset is an attached input: point INPUT at /kaggle/input so DATA finds both variants without a download
    cfg = cfg.replace('INPUT, WORK, OUT = "/kaggle/working/input"', 'INPUT, WORK, OUT = "/kaggle/input"')
    setup = src(code[1]).replace("`colab new --gpu T4`", "Kaggle settings: Accelerator GPU T4")
    # this Kaggle account has no Internet in kernels: install from the attached wheel dataset, no index
    pip_online = '[sys.executable, "-m", "pip", "install", "-q", *_pkgs]'
    assert pip_online in setup, "SETUP pip line changed - update make_kaggle_resume.py"
    # the wheel folder: wherever the ultralytics wheel was unpacked (Kaggle flattens/renames uploaded folders)
    setup = setup.replace(pip_online, '[sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", '
                                      '__import__("os").path.dirname(__import__("glob").glob('
                                      '"/kaggle/input/**/ultralytics-*.whl", recursive=True)[0]), *_pkgs]')
    setup = setup.replace('"kaggle", ', "")                        # the Kaggle CLI is not needed on Kaggle
    download = ("# dataset attached as Kaggle input (no download)\n"
                "print(sorted(glob.glob(f'{INPUT}/**/data.yaml', recursive=True)))\n")
    body = [PRELUDE.format(tag=tag, resume_ds=RESUME_DS), cfg, setup, download] + [src(c) for c in code[3:]]
    md = (f"# {tag} — resume on Kaggle from the Colab checkpoint set\n"
          "Generated by colab/make_kaggle_resume.py from colab/notebooks/" + tag + ".ipynb (same cells, Kaggle paths).")
    out_nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)}] +
              [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                "source": s.splitlines(keepends=True)} for s in body],
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
    d = OUT / "kernels" / tag
    d.mkdir(parents=True, exist_ok=True)
    slug = f"aap-resume-{tag.replace('_', '-')}"
    (d / f"{slug}.ipynb").write_text(json.dumps(out_nb, indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [DATA_DS, RESUME_DS, WHEELS_DS], "competition_sources": [], "kernel_sources": []},
        indent=1))
    print("kernel folder:", d, "id", f"{USER}/{slug}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["dataset"]:
        dataset()
    elif sys.argv[1:2] == ["kernel"]:
        for t in sys.argv[2:]:
            kernel(t)
    else:
        sys.exit(__doc__)
