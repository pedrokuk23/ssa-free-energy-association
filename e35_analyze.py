"""Analysis of the campaign-level rounding test (e35_perturbed_rerun.py, run35_circ.sh; audit revision 4, R4-03).
For each EPS: per-draw comparison of the re-run tracklet rows (target M, neighbour Mn, false-alarm F, confuser F3) with
the archived e17K3 rows (stored at 7 significant digits), decision changes per method under the analysis rule
(1 if F_t < F_n, 0.5 on a tie, 0 otherwise), and the corrected E6c primary (e27_circ_analyze.py) recomputed with the
re-run tracklet rows in place of the archived ones (full-state rows unchanged).
Usage: python e35_analyze.py [EPS,...]   Output: e35_summary.json"""
import sys, json, glob
import numpy as np

METH = ["UKF", "GM", "CTRL", "CTRLu", "iso_lin", "lin_learn", "learn", "IMM", "CTRLp", "IMMl", "IMMd"]
GROUPS = ["meo", "qzss", "leo"]
dec = lambda t, n: 1.0 if t < n else (0.5 if t == n else 0.0)

def rows(pat):
    out = {}
    for f in sorted(glob.glob(pat)):
        D = json.load(open(f))
        if not D["meta"]["complete"]:
            raise SystemExit(f"incomplete: {f}")
        for r in D["rows"]:
            out[r["eid"]] = r
    return out

def compare(eps):
    res = dict(eps=eps, groups={})
    for g in GROUPS:
        A = rows(f"e17K3_e17sel_{g}_tracklet_s0.05_seed17_c*of*.json")
        B = rows(f"e35_eps{eps:g}_e17sel_{g}_tracklet_s0.05_seed17_c*of*.json")
        if not B:
            continue
        n = dict(events=0, draws=0, draws_identical=0, flips={m: 0 for m in METH}, net={m: 0.0 for m in METH}, maxdiff={m: 0.0 for m in METH},
                 n_changed_01={m: 0 for m in METH}, n_changed_1={m: 0 for m in METH}, missing=[], flip_list=[])
        for eid, rb in B.items():
            ra = A.get(eid)
            if ra is None or len(ra["draws"]) != len(rb["draws"]):
                n["missing"].append(eid); continue
            n["events"] += 1
            for k, (da, db) in enumerate(zip(ra["draws"], rb["draws"])):
                n["draws"] += 1
                n["draws_identical"] += int(all(da.get(s) == db.get(s) for s in ("M", "Mn", "F", "F3")))
                for m in METH:
                    if m not in da["M"] or m not in db["M"]:
                        continue
                    dm = max(abs(da[s][m] - db[s][m]) for s in ("M", "Mn"))
                    n["maxdiff"][m] = max(n["maxdiff"][m], dm)
                    n["n_changed_01"][m] += int(dm > 0.1); n["n_changed_1"][m] += int(dm > 1.0)
                    if dec(da["M"][m], da["Mn"][m]) != dec(db["M"][m], db["Mn"][m]):
                        n["flips"][m] += 1; n["net"][m] += dec(db["M"][m], db["Mn"][m]) - dec(da["M"][m], da["Mn"][m])
                        if m in ("learn", "CTRLu", "lin_learn"):
                            n["flip_list"].append([eid, k, m, da["M"][m], da["Mn"][m], db["M"][m], db["Mn"][m]])
        res["groups"][g] = n
    tot = {m: sum(n["flips"][m] for n in res["groups"].values()) for m in METH}
    res["total_draws"] = sum(n["draws"] for n in res["groups"].values())
    res["total_identical"] = sum(n["draws_identical"] for n in res["groups"].values())
    res["total_flips"] = tot
    res["net_change_correct"] = {m: sum(n["net"][m] for n in res["groups"].values()) for m in METH}
    res["by_group"] = {g: dict(draws=n["draws"], identical=n["draws_identical"], flips_learn=n["flips"]["learn"], net_learn=n["net"]["learn"],
                               flips_lin=n["flips"]["lin_learn"], flips_CTRLu=n["flips"]["CTRLu"], maxdiff_learn=round(n["maxdiff"]["learn"], 3),
                               maxdiff_lin=round(n["maxdiff"]["lin_learn"], 3), changed_gt1_learn=n["n_changed_1"]["learn"]) for g, n in res["groups"].items()}
    # primary with the re-run tracklet rows
    src = open("e27_circ_analyze.py").read()
    src = src.replace('json.dump(res, open("e27_circ_summary.json", "w"), indent=1)', "")
    src = src.replace('glob.glob(f"e17K3_e17sel_{g}_{meas}_s0.05_seed17_c*of*.json")',
                      'glob.glob((f"e35_eps{EPS:g}_" if meas == "tracklet" else "e17K3_") + f"e17sel_{g}_{meas}_s0.05_seed17_c*of*.json")')
    src = src.replace('print("E6c', '0 and print("E6c').replace('print("por regime', '0 and print("por regime')
    gl = {"__name__": "e35", "EPS": eps}
    exec(compile(src, "e27_circ_analyze.py", "exec"), gl)
    p = gl["res"]["primary"]
    res["primary"] = {k: p[k] for k in ("mu", "ci", "lower_one_sided_95", "p_one", "success") if k in p}
    for k in ("primary_by_meas", "by_meas"):
        if k in gl["res"]:
            res[k] = gl["res"][k]
    return res

if __name__ == "__main__":
    eps_list = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1e-15").split(",")]
    out = {}
    for e in eps_list:
        r = compare(e); out[f"{e:g}"] = r
        print(f"EPS {e:g}: draws {r['total_draws']}, identical to archive {r['total_identical']}, "
              f"decision changes {json.dumps(r['total_flips'])}")
        print("  net change in correct decisions:", json.dumps(r["net_change_correct"]))
        print("  by group:", json.dumps(r["by_group"]))
        print("  primary:", json.dumps(r["primary"]))
    json.dump(out, open("e35_summary.json", "w"), indent=1)
