"""Validate the actual LP6 artifacts and produce an archive integrity index."""
from pathlib import Path
from freeze_history import ROOT, OUT, sha, dump, verify
from sealed import read

def main():
    verify()
    state=read(OUT/"summary.json")
    independent=state["paired"]
    assert independent["paired"]["n"]==sum(independent["paired"]["transitions"].values())
    episodes=read(OUT/"org-layout-results.json")
    secondary=read(OUT/"secondary-results.json")
    assert len(episodes)==sum(x["n"] for x in independent["marginals"].values())
    assert len({(r["task"],r["policy"],r["seed"]) for r in secondary})==len(secondary)
    paths=[]
    for section in ("reports","configs","figures","scripts","videos","runs"):
        paths.extend(p for p in (ROOT/section/"lp6").rglob("*") if p.is_file()
                     and p.name not in ("delivery-sha256.json","controller.lock") and "__pycache__" not in p.parts)
    reports=sorted((ROOT/"reports/lp6").glob("*.md"))
    figures=sorted((ROOT/"figures/lp6").glob("*.png"))
    videos=sorted((ROOT/"videos/lp6").glob("*.mp4"))
    assert len(reports)==15 and len(figures)==10 and len(videos)>=2
    for png in figures:
        check=png.read_bytes()
        assert check.startswith(bytes.fromhex("89504e470d0a1a0a")) and len(check)>10000
    for video in videos:
        assert video.read_bytes()[4:8]==b"ftyp"
    for f in videos:
        assert sha(f)==sha(ROOT/"videos/lp5"/f.name)
    dump(OUT/"delivery-sha256.json",dict(org_episodes=len(episodes),secondary_episodes=len(secondary),report_count=len(reports),
       figure_count=len(figures),video_count=len(videos),files={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}))
    print(f"Verified {len(episodes)} sealed and {len(secondary)} additional Isaac episodes, {len(paths)} archived files.")

if __name__=="__main__":main()
