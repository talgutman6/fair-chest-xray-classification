#!/usr/bin/env bash
# Download the 12 NIH ChestX-ray14 image archives (official NIH Box links), 4 in parallel, resumable.
# Usage: bash preprocessing/download_nih.sh data/NIH/archives      (about 42 GB)
OUT="$1"
links=(
vfk49d74nhbxq3nqjg0900w5nvkorp5c i28rlmbvmfjbl8p2n3ril0pptcmcu9d1 f1t00wrtdk94satdfb9olcolqx20z2jp
0aowwzs5lhjrceb3qp67ahp0rd1l1etg v5e3goj22zr6h8tzualxfsqlqaygfbsn asi7ikud9jwnkrnkj99jnpfkjdes7l6l
jn1b4mw4n6lnh74ovmcjb8y48h8xj07n tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj
l6nilvfa9cg3s28tqv1qc1olm3gnz54p hhq8fkdgvcari67vfhs7ppg2w6ni4jze ioqwiy20ihqwyr8pf4c24eazhh281pbu
)
dl() { i=$1; id=$2; fn=$(printf "%s/images_%02d.tar.gz" "$OUT" "$i")
  for t in 1 2 3 4 5; do
    curl -sL -A "Mozilla/5.0" --retry 5 --retry-delay 10 -C - -o "$fn" "https://nihcc.box.com/shared/static/$id.gz" && gzip -t "$fn" 2>/dev/null && { echo "OK $fn $(stat -c %s "$fn")"; return 0; }
    echo "retry $t $fn"; sleep 15
  done; echo "FAILED $fn"; }
export -f dl; export OUT
for i in "${!links[@]}"; do echo "$((i+1)) ${links[$i]}"; done | xargs -P 4 -n 2 bash -c 'dl "$0" "$1"'
echo "ALL DONE"
