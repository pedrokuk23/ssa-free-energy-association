"""Campaign-level rounding test of the corrected E6c tracklet scores (audit revision 4, R4-03).
Re-runs e17_scoreK3.py unchanged (same events, seeds, draws and settings) with the predicted covariance of the
iterated posterior linearization scaled by (1+EPS) in e11_numeric.ev. EPS=0 is a plain rerun (determinism check
against the archived e17K3 rows on the same machine); EPS=1e-15 is a rounding-level perturbation.
Output: e35_eps<EPS>_<events>_<meas>_s<s>_seed<seed>_c<i>of<n>.json (same row format as e17K3_*).
Usage: EPS=1e-15 EVENTS=... MEAS=tracklet CHUNK=i/n [CONF=...] python e35_perturbed_rerun.py 0.05 17"""
import os, sys
os.environ["EXTRA"] = "1"; os.environ["EXTRA2"] = "1"
import e11_numeric as X
EPS = float(os.environ.get("EPS", "1e-15"))
if EPS != 0.0:
    _ev0 = X.ev
    def _ev(meas, z, R, mT, PT, it=2):
        return _ev0(meas, z, R, mT, PT * (1.0 + EPS), it)
    X.ev = _ev
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e17_scoreK3.py")).read()
old = 'fn = f"e17K3_{tag}'
assert old in src
src = src.replace(old, 'fn = f"e35_eps%g_{tag}' % EPS)
src = src.replace("meta=dict(complete=True,", "meta=dict(eps=%r, complete=True," % EPS)
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(compile(src, "e17_scoreK3.py", "exec"), {"__name__": "__main__", "__file__": "e17_scoreK3.py"})
