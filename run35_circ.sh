# Revision 4 (R4-03): campaign-level rounding test of the corrected E6c tracklet scores. Re-runs every e17sel tracklet
# scoring of run22_circ.sh with e35_perturbed_rerun.py: EPS=1e-15 (predicted covariance scaled by 1+1e-15) and EPS=0
# (determinism check against the archived e17K3 rows on the same machine). Run in ~/workspace/ssa_entropy_circ.
source ~/venv/bin/activate; cd ~/workspace/ssa_entropy_circ
export USE_GPU=1 K1=41 KDRAW=20 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CIRC_MEAN=1 EQ_SQRT=1
G="LABELS=data/labels_gnss.json PRIOR_CLASS=MEO,GEO,IGSO T_DAYS=2"
k(){ local eps=$1 g=$2 c=$3 n=$4 ev=$5 cf=$6 env0
  if [ $g = leo ]; then env0="T_DAYS=1"; elif [ $g = meo ]; then env0="$G A_REF=26.56e6"; else env0="$G A_REF=42.164e6"; fi
  env $env0 EPS=$eps EVENTS=$ev ${cf:+CONF=$cf} MEAS=tracklet CHUNK=$c/$n python e35_perturbed_rerun.py 0.05 17 > log35_${eps}_${ev%.json}_$c.txt 2>&1
  echo FIM >> log35_${eps}_${ev%.json}_$c.txt; }
echo "inicio $(date)" > log35_status.txt
for e in 1e-15 0; do
  for c in 0 1 2; do k $e meo $c 3 e17sel_meo.json e21_conf_meo.json & done
  (k $e qzss 0 1 e17sel_qzss.json e21_conf_qzss.json; k $e leo 0 1 e17sel_leo.json) &
done
wait; echo "fim $(date)" >> log35_status.txt
