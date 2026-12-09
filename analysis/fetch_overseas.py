"""Download winning numbers of other 6/45 lotteries (numbers only) into data/overseas/*.csv"""
import csv, json, os, re, sys, time, urllib.request

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "data", "overseas")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"])}
MON3 = {k[:3]: v for k, v in MONTHS.items()}


def get(url):
    for attempt in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40).read().decode("utf-8", "ignore")
        except Exception as e:
            err = e; time.sleep(2)
    print("  failed:", url, err)
    return ""


def save(name, rows):
    rows = sorted(set(rows))
    with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["date", "n1", "n2", "n3", "n4", "n5", "n6"]); w.writerows(rows)
    print(f"{name}: {len(rows)} draws, {rows[0][0]} ~ {rows[-1][0]}")


def australia(game):
    rows = []
    for y in range(1986, 2027):
        t = get(f"https://australia.national-lottery.com/{game}/results-archive-{y}")
        for blk in re.findall(r"<tr>.*?</tr>", t, flags=re.S):
            m = re.search(r"/results/(\d{2})-(\d{2})-(\d{4})", blk)
            balls = [int(x) for x in re.findall(r'class="[^"]*\bball dark ball"[^>]*>\s*(\d+)\s*<', blk)]
            if m and len(balls) == 6:
                rows.append((f"{m.group(3)}-{m.group(2)}-{m.group(1)}", *sorted(balls)))
        time.sleep(0.3)
    return rows


def philippines():
    rows = []
    urls = ["https://www.lottopcso.com/6-45-lotto-result-history-and-summary/"] + [f"https://www.lottopcso.com/6-45-lotto-result-history-summary-year-{y}/" for y in range(2010, 2027)]
    for u in urls:
        t = get(u)
        for blk in re.findall(r"<tr.*?</tr>", t, flags=re.S):
            txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", blk))
            m = re.search(r"([A-Za-z]{3})[a-z]*\.? (\d{1,2}), (\d{4}).*?((?:\d{1,2}-){5}\d{1,2})", txt)
            if m and m.group(1).lower() in MON3:
                nums = sorted(int(x) for x in m.group(4).split("-"))
                if len(set(nums)) == 6:
                    rows.append((f"{m.group(3)}-{MON3[m.group(1).lower()]:02d}-{int(m.group(2)):02d}", *nums))
        time.sleep(0.3)
    return rows


def vietnam():
    t = get("https://raw.githubusercontent.com/vietvudanh/vietlott-data/main/data/power645.jsonl")
    return [(d["date"], *sorted(d["result"])) for d in (json.loads(x) for x in t.splitlines() if x.strip())]


save("vietnam_mega645.csv", vietnam())
save("philippines_mega645.csv", philippines())
for g in ("saturday-lotto", "monday-lotto", "wednesday-lotto"):
    r = australia(g)
    if r: save(f"australia_{g.replace('-', '_')}.csv", r)
