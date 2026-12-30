"""Locate available thesis evidence relevant to policy retention and critic fitting."""
from pathlib import Path
from re import compile, I

from dataset import OUT, ROOT

areas=("Graduation-Thesis/chapters","Graduation-Thesis/audits","4-Graduation-Research-Summary",
       "2C-NeedlePick-Demo","3B-RandomLayout-DDPGBC","3C-RandomLayout-Extension",
       "3D-Final-Evaluation","非复现工作归档","毕设文本工作")
repo=ROOT.parent
precise=compile(r"TD3.?BC|TD[ /_\-]*MC|Monte Carlo|Critic.{0,12}校准|回报拟合|BC.{0,8}退化",I)
context=compile(r"Q[- _]?filter|Critic|行为克隆|退化|保持|价值函数",I)
specific=[]
context_lines=[]
for name in areas:
    for path in sorted((repo/name).rglob("*")):
        if path.suffix.lower() not in (".md",".tex",".txt",".py") or path.stat().st_size>300000:
            continue
        relative=path.relative_to(repo)
        if any(piece.startswith(".") or piece in ("build","logs","videos","checkpoints") for piece in relative.parts):
            continue
        for i,line in enumerate(path.read_text(errors="replace").splitlines(),1):
            ref=f"{relative}:{i} {line[:360]}"
            if precise.search(line):
                specific.append(ref)
            elif context.search(line) and len(context_lines)<100:
                context_lines.append(ref)
(OUT/"thesis-literature.txt").write_text("Specific references\n"+"\n".join(specific)+
    "\n\nRelated historic context\n"+"\n".join(context_lines),encoding="utf-8")
