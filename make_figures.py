"""Build the nine standalone SVGs from the public measurements (Python 3.10+)."""
import argparse
import csv
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#122B40", "#435C70", "#DDE7ED"
TEAL, BLUE, RUST, LIGHT = "#00796F", "#3262A5", "#B34224", "#9BB7CE"


def rows(name):
    with (ROOT / "data" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8"))


def pct(value, base):
    return 100 * (float(value) / float(base) - 1)


class Plot:
    def __init__(self, number, group, title, subtitle, height):
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {height}" '
            f'width="1040" height="{height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.rect(0, 0, 1040, height, "#FFFFFF")
        self.rect(0, 0, 8, height, TEAL)
        self.text(40, 36, f"VEGAFORGE   /   {number:02}   ·   {group.upper()}", 16, TEAL, 700)
        self.text(1000, 36, "MI50   ·   32 GB   /   gfx906", 16, MUTED, 400, "end")
        self.text(40, 79, title, 32, INK, 700)
        self.text(40, 111, subtitle, 19, MUTED)

    def text(self, x, y, val, size=18, color=INK, weight=400, anchor="start"):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                          f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(val))}</text>')

    def rect(self, x, y, w, h, color, r=0):
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                          f'fill="{color}" rx="{r}"/>')

    def line(self, x, y, u, v, color=GRID, w=1, dash="none"):
        self.parts.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                          f'stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>')

    def point(self, x, y, color, square=False):
        if square:
            self.rect(x-6, y-6, 12, 12, color, 1)
        else:
            self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="white" '
                              f'stroke="{color}" stroke-width="3.5"/>')

    def legend(self, x, y, color, title):
        self.rect(x, y-13, 16, 16, color, 2)
        self.text(x+25, y, title, 17, MUTED, 700)

    def finish(self, note):
        self.line(40, self.height-55, 1000, self.height-55)
        self.text(40, self.height-22, note, 17, MUTED)
        return "\n".join(self.parts + ["</g>", "</svg>", ""])


def ar():
    z = read("profiling/ar")
    g = Plot(1, "Autoregressive decode", "Long prompts shift the cost toward attention",
             "Two traces with speculation off. The left panel groups kernels. The right isolates direct FP16 reads.", 564)
    g.text(40, 163, "2K  /  GPU time per token (ms)", 20, INK, 700)
    labels = ["FFN gate/up", "FFN down", "Attention + GDN in", "Final norm + head",
              "Attention + GDN out", "Full attention", "GDN core", "Other"]
    for i, (lab, t) in enumerate(zip(labels, z["kernel_ms_per_token_2048"].values(), strict=True)):
        y = 200 + 39*i
        g.text(40, y+6, lab)
        g.rect(232, y-10, t*30, 20, TEAL if i==5 else BLUE, 2)
        g.text(243+t*30, y+6, f"{t:.2f}", 17, INK, 700)
    g.line(620, 142, 620, 486)
    g.text(659, 163, "Direct F16 share of GPU busy time", 19, INK, 700)
    for i, d in enumerate(z["attention_trace"]):
        v = 100*d["direct_f16_ms"]/d["busy_ms"]
        x = 738 + i*166
        g.rect(x-41, 440-v*5, 82, v*5, TEAL, 3)
        g.text(x, 429-v*5, f"{v:.2f}%", 22, TEAL, 700, "middle")
        g.text(x, 473, f'{d["input_tokens"]//1024}K', 19, INK, 700, "middle")
    g.line(660, 440, 985, 440, MUTED)
    return g.finish("32 steady tokens at left. Two 128-token outputs at right, measuring the direct kernel without the combine step.")


def candidates(mode):
    ar_mode = mode == "AR"
    data = [d for d in rows("profiling/candidates") if d["mode"] == mode]
    title = ("Sharing KV reads helped with the right split count" if ar_mode
             else "Direct FP16 paid off when six heads shared reads")
    h = 260+len(data)*46
    g = Plot(2 if ar_mode else 4, mode+" kernel changes", title,
             "Reduction in time for the named operation. Bars to the left of zero indicate a slowdown.", h)
    scale, zero = (18, 720) if ar_mode else (4.35, 648)
    g.text(40, 158, "Change", 17, MUTED, 700)
    g.text(330, 158, "Test", 17, MUTED, 700)
    g.text(zero, 158, "0", 17, MUTED, 700, "middle")
    g.text(1000, 158, "Time saved", 17, MUTED, 700, "end")
    for i, d in enumerate(data):
        y = 194 + i*46
        t = float(d["time_saved_pct"])
        color = RUST if t<0 else TEAL
        if i%2==0:
            g.rect(30, y-21, 980, 42, "#F3F7FA", 3)
        g.text(40, y+6, d["operation"], 18)
        g.text(330, y+6, d["sample"], 17, MUTED)
        g.rect(min(zero,zero+scale*t), y-10, abs(t*scale), 20, color)
        g.text(1000, y+6, f"{t:+.2f}%", 19, color, 700, "end")
    g.line(zero, 168, zero, h-82, MUTED, 1.4)
    return g.finish("Fixed inputs use paired microbenchmarks. Traces compare mean times in requests with 65,536 input tokens.")


def mtp():
    g = Plot(3, "MTP profiling", "Verification attention grows from 3.5 to 69.4 ms",
             "Time per MTP3 cycle (ms) in the baseline trace. The five AWQ projection groups stay near 29 ms.", 491)
    fields = ["verify_awq_ms", "verify_attention_ms", "draft_head_ms", "other_ms"]
    colors = [INK, TEAL, LIGHT, GRID]
    for x, c, label in zip([40,250,525,749], colors, ["Verify AWQ", "Verify attention", "Draft head", "Other + gaps"]):
        g.legend(x, 156, c, label)
    for i, r in enumerate(rows("profiling/mtp")):
        y = 218 + i*84
        g.text(40, y+7, f'{int(r["input_tokens"])//1024}K', 20, INK, 700)
        x = 116
        for field, color in zip(fields, colors):
            t = float(r[field])
            w = t*6.08
            g.rect(x,y-24,w,48,color)
            if w>50:
                g.text(x+w/2,y+6,f"{t:.2f}",16,"white" if color in (INK,TEAL) else INK,700,"middle")
            else:
                g.text(x+w/2,y-32,f"{t:.2f}",16,TEAL,700,"middle")
            x += w
        g.text(x+13,y+6,f'{float(r["cycle_ms"]):.1f}',20,INK,700)
    return g.finish("Mean after skipping two startup cycles. The 2K, 16K and 64K traces contain 35, 35 and 34 steady cycles.")


def speed():
    src = read("p2/comparisons")
    items = [r for r in src if r["profile"] != "mtp_off"]
    items.sort(key=lambda r:r["input_tokens"])
    g = Plot(5, "Decode throughput", "Code generation sped up while short chat slowed down",
             "Change in tokens/s against each mode’s own control. One active request, up to 256 output tokens.", 553)
    g.legend(40, 153, BLUE, "Autoregressive")
    g.legend(252, 153, TEAL, "MTP3")
    g.legend(412, 153, RUST, "Slowdown")
    g.text(997, 153, "Higher is faster", 17, MUTED, 400, "end")
    base, unit = 357, 9.55
    for t in [-5,0,5,10,15]:
        y = base-unit*t
        g.line(90, y, 1005, y, MUTED if t==0 else GRID)
        g.text(77,y+5,f"{t}%",16,MUTED,400,"end")
    for i, r in enumerate(items):
        x = 155+i*130
        match = next((a for a in src if a["profile"]=="mtp_off" and a["fixture"]==r["fixture"]),None)
        for j, case in enumerate([match,r]):
            cx = x + (j*2-1)*29
            if not case:
                g.text(cx,base-10,"n/a",16,MUTED,400,"middle")
                continue
            v = case["gain_pct"]
            col = RUST if v < 0 else [BLUE,TEAL][j]
            end = base-v*unit
            g.rect(cx-20,min(base,end),40,abs(base-end),col,1)
            g.text(cx,end+(-10 if v>0 else 19),f"{v:+.1f}",17,col,700,"middle")
        lab = ["Chat","2K code","2K Korean","16K","32K","64K","128K"][i]
        g.text(x,460,lab,18,INK,700,"middle")
        g.text(x,484,f'n = {r["n_per_arm"]}',16,MUTED,400,"middle")
    return g.finish("n is requests per arm. Chat used 201 input tokens. The 128K total includes 130,816 input and 256 output tokens.")


def matchers():
    g = Plot(6,"Lookup comparison","Two matchers and an MTP-only control on one task",
             "Tokens/s with extended reasoning. Both search methods used the same worker implementation.",463)
    g.legend(40,154,BLUE,"All generated tokens")
    g.legend(290,154,TEAL,"Answer segment")
    for i,d in enumerate(rows("p3/matchers")):
        y = 207 + 77*i
        g.text(40,y+6,d["method"],19,INK,700)
        for j,k in enumerate(["overall_tg","answer_tg"]):
            t = float(d[k])
            w = t*14.1
            yt = y+(2*j-1)*15
            g.rect(270,yt-12,w,24,[BLUE,TEAL][j],2)
            g.text(282+w,yt+6,f"{t:.2f}",18,INK,700)
    return g.finish("One natural completion per setting. Output lengths differed. Only the search function changed between matchers.")


def genre():
    g = Plot(7,"Lookup before the state fix","Lookup increased throughput on five of sixteen tasks",
             "Change in overall tokens/s with Lookup enabled. Each mark compares one pair of natural completions.",536)
    g.point(47,151,BLUE)
    g.text(64,157,"English")
    g.point(193,151,TEAL,True)
    g.text(210,157,"Korean")
    g.text(996,157,"1 pair per task",17,MUTED,400,"end")
    zero, step = 457, 37
    for t in [-5,0,5,10]:
        x = zero+t*step
        g.line(x,177,x,439,MUTED if t==0 else GRID,1.5)
        g.text(x,465,f"{t}%",17,MUTED,400,"middle")
    for i,k in enumerate(["prose","coding","fiction","guide"]):
        y = 210 + 65*i
        g.text(40,y+6,k.title(),19,INK,700)
        g.line(176,y,1000,y,GRID)
        count = {"ko":0, "en":0}
        for r in rows("p3/genre"):
            if r["category"]==k:
                v = pct(r["on_tg"],r["off_tg"])
                ko = r["language"]=="ko"
                offset = 8+16*count[r["language"]]
                count[r["language"]] += 1
                g.point(zero+step*v,y+(offset if ko else -offset),TEAL if ko else BLUE,ko)
    return g.finish("Pre-fix build. The geometric mean change was +0.10%. Fourteen of sixteen pairs produced different outputs.")


def answer():
    g = Plot(8,"Lookup after the state fix","A faster answer can have little effect on full generation",
             "Three diagnostic pairs. The right column shows reasoning tokens as a share of the original output.", 491)
    g.legend(40,156,BLUE,"Overall speed change")
    g.legend(295,156,TEAL,"Answer speed change")
    g.text(782,156,"Reasoning share",18,INK,700)
    g.line(744,132,744,399)
    src = rows("p3/answer-window")
    for i in range(3):
        off,on = src[2*i:2*i+2]
        y = 213 + 78*i
        g.text(40,y+6,off["workload"],18,INK,700)
        for j,key in enumerate(["overall_tg","answer_tg"]):
            t = pct(on[key],off[key])
            cy = y+(j*2-1)*16
            col = RUST if t<0 else [BLUE,TEAL][j]
            g.rect(min(206,206+5.2*t),cy-10,5.2*abs(t),20,col)
            g.text(220+max(0,5.2*t),cy+6,f"{t:+.2f}%",17,col,700)
        share = 100*int(off["thinking_tokens"])/int(off["total_tokens"])
        g.rect(782,y-12,151,24,GRID)
        g.rect(782,y-12,share*1.51,24,MUTED)
        g.text(1007,y+6,f"{share:.1f}%",17,INK,700,"end")
    g.line(206,181,206,399,MUTED)
    return g.finish("Code used a matched build. Fiction and guide reuse earlier OFF runs. All three use a single pair per input.")


def final():
    g = Plot(9,"Final comparison","Length-specific settings led on all six code inputs",
             "Generation after the first token (tokens/s). Each series used the same input IDs at each size.", 550)
    data = [r for r in rows("p5/comparisons") if r["fixture"].startswith("legacy-")]
    for j,(key,col,lab,dash) in enumerate([
            ("p2_selected_tg",TEAL,"Length-specific","none"),
            ("b1_tg",BLUE,"Baseline","10 6"),("unified_tg",RUST,"Unified + Lookup","3 6")]):
        x = [42,336,558][j]
        g.line(x,147,x+49,147,col,4,dash)
        g.text(x+60,153,lab,18,INK,700)
        coords = [(124+i*153,418-3.42*float(d[key])) for i,d in enumerate(data)]
        if j==0:
            for t in [0,20,40,60]:
                y = 418-3.42*t
                g.line(80,y,975,y)
                g.text(63,y+6,str(t),17,MUTED,400,"end")
        for a,b in zip(coords,coords[1:]):
            g.line(*a,*b,col,3.5,dash)
        for i,(x,y) in enumerate(coords):
            g.point(x,y,col,j==2)
            if j==0:
                g.text(x,y-16,f'{float(data[i][key]):.2f}',18,TEAL,700,"middle")
                g.text(x,448,f'{int(data[i]["input"]):,}',18,INK,700,"middle")
                g.text(x,475,'n = '+data[i]['runs'],16,MUTED,400,"middle")
    return g.finish("Input tokens, equally spaced categories. Run counts per configuration include earlier matched measurements.")


def build():
    return {
        "01-ar-profile":ar(), "02-ar-changes":candidates("AR"), "03-mtp-profile":mtp(),
        "04-mtp-changes":candidates("MTP"), "05-decode":speed(), "06-matchers":matchers(),
        "07-genre":genre(), "08-answer":answer(), "09-final":final(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check tracked figures without writing files")
    args = parser.parse_args()
    figures = build()
    for name, svg in figures.items():
        path = ROOT / "figures" / (name+".svg")
        if args.check:
            if path.read_text(encoding="utf-8") != svg:
                raise SystemExit(f"Figure differs from generated data: {name}")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(svg, encoding="utf-8", newline="\n")
    print(f"{len(figures)} figures", "verified" if args.check else "written")


if __name__ == "__main__":
    main()
