from prep import data
import requests, random, json, concurrent.futures

names = "reason_math_qwen climbmix dclm finephrase_faq finephrase_table finephrase_tutorial finephrase_math ufw_qa finepdfs math code reason_omi2 reason_web reason_stem reason_nmath reason_ncode nemo_mc nemo_gen nemo_fact".split()


def get(repo):
    r = requests.get("https://huggingface.co/api/datasets/" + repo, timeout=30).json()
    return r["sha"], [s["rfilename"] for s in r["siblings"]]


with concurrent.futures.ThreadPoolExecutor(6) as p:
    jobs = {r: p.submit(get, r) for r in set(data.SOURCES[n][0] for n in names)}
    out = {}
    for n in names:
        r, prefix, suffix, *_ = data.SOURCES[n]
        rev, files = jobs[r].result()
        f = sorted(x for x in files if x.startswith(prefix) and x.endswith(suffix))
        random.Random(0).shuffle(f)
        print(n, len(f), f[:1], flush=True)
        out[n] = [r, rev, f[:100]]
json.dump(out, open("catalog.json", "w"), indent=1)
