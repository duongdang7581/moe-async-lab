#!/usr/bin/env bash
# So đầu ra của gpuctl bản Python và bản C++ trên cùng các kịch bản giả lập.
#
#   bash cpp/gpuctl/tests/compare_with_python.sh          (cần python3 và pyyaml, và đã build bản C++)
#   GPUCTL_BIN=/đường/dẫn/gpuctl bash .../compare_with_python.sh
#
# Mỗi bản chạy trong một thư mục tạm riêng. Đường dẫn thư mục tạm, giờ tạo và tên chương trình được
# chuẩn hóa trước khi so, phần còn lại phải giống nhau từng byte (kể cả UUID và ID container giả).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
CPP=${GPUCTL_BIN:-$REPO/cpp/gpuctl/build/gpuctl}
SPECS=$HERE/specs
WORK=$(mktemp -d)
fails=0

[ -x "$CPP" ] || { echo "chưa có $CPP, hãy build trước (cmake -B build && cmake --build build)"; exit 1; }
python3 -c "import yaml" 2>/dev/null || { echo "cần python3 và pyyaml (pip install pyyaml)"; exit 1; }

norm() {  # $1 = thư mục tạm, thay bằng DIR
  sed -e "s#$1#DIR#g" -e "s#$WORK#WORK#g" -e "s#sudo python3 -m gpuctl#sudo GPUCTL#g" \
      -e "s#python -m gpuctl#GPUCTL#g" -e "s#$CPP#GPUCTL#g" -e "s#dựng lúc [0-9-]* [0-9:]*#dựng lúc T#g"
}

# scenario <tên> <file mẫu trong examples/ | specs | none> <none | conflict> "<lệnh 1>;<lệnh 2>;..."
scenario() {
  local name=$1 example=$2 prep=$3 cmds=$4
  local py=$WORK/$name-py cc=$WORK/$name-cc c d
  mkdir -p "$py" "$cc"
  for d in "$py" "$cc"; do
    if [ "$example" = specs ]; then cp "$SPECS"/*.yml "$d/"
    elif [ "$example" != none ]; then cp "$REPO/examples/$example" "$d/stack.yml"; fi
    if [ "$prep" = conflict ]; then  # container trùng tên có sẵn trên máy giả, tạo bằng bản Python
      (cd "$d" && PYTHONPATH=$REPO python3 -c "
from gpuctl.simulator import SimShell
SimShell('rtx4090', '.', echo=lambda *_: None).run(['docker','run','-d','--name','workers-worker2','img'], mutate=True)")
    fi
  done
  : > "$py.log"; : > "$cc.log"
  IFS=';' read -ra list <<< "$cmds"
  for c in "${list[@]}"; do
    # shellcheck disable=SC2086
    (cd "$py" && echo "### $c" && PYTHONPATH=$REPO python3 -m gpuctl $c </dev/null 2>&1; echo "-> exit $?") | norm "$py" >> "$py.log"
    # shellcheck disable=SC2086
    (cd "$cc" && echo "### $c" && "$CPP" $c </dev/null 2>&1; echo "-> exit $?") | norm "$cc" >> "$cc.log"
  done
  for d in "$py" "$cc"; do  # máy giả lúc cuối cũng phải giống nhau
    [ -f "$d/.gpuctl/sim-machine.json" ] && python3 -c \
      "import json,sys; print(json.dumps(json.load(open(sys.argv[1])), sort_keys=True))" \
      "$d/.gpuctl/sim-machine.json" | norm "$d" >> "$d.log"
  done
  if diff -u "$py.log" "$cc.log" > "$WORK/$name.diff"; then
    echo "giống  $name ($(grep -c '^###' "$py.log") lệnh)"
  else
    echo "KHÁC   $name"; head -60 "$WORK/$name.diff"; fails=$((fails + 1))
  fi
}

S="--simulate a100-80gb,rtx4090"
W="--simulate a100-80gb"
R="--simulate rtx4090"
L="--simulate laptop-wsl"
scenario mixed mixed-a100-4090.yml none "$S discover;$S plan -f stack.yml;$S up -f stack.yml;\
$S up -f stack.yml --dry-run --enable-mig;$S up -f stack.yml --enable-mig --yes;$S status -f stack.yml;\
$S up -f stack.yml --yes;$S -v status -f stack.yml;$S down -f stack.yml;$S status -f stack.yml;$S down -f stack.yml;$S discover"
scenario mixed-dry mixed-a100-4090.yml none "$S up -f stack.yml --dry-run;$S -v plan -f stack.yml"
scenario workers four-workers.yml none "$W plan -f stack.yml;$W up -f stack.yml --enable-mig --yes;$W status -f stack.yml;\
$W plan -f stack.yml;$W down -f stack.yml --keep-mig;$W discover;$W up -f stack.yml --yes;$W down -f stack.yml;$W discover"
scenario workers-4090 four-workers.yml none "$R plan -f stack.yml;$R up -f stack.yml --yes;$R status -f stack.yml;$R down -f stack.yml"
scenario laptop laptop.yml none "$L discover;$L plan -f stack.yml;$L up -f stack.yml --yes;$L status -f stack.yml;$L down -f stack.yml"
scenario failure four-workers.yml conflict "$R up -f stack.yml --yes;$R status -f stack.yml;$R down -f stack.yml;$R status -f stack.yml"
scenario errors none none "--simulate h100 discover;$W plan -f missing.yml;$W up -f missing.yml"
cmds=""
for f in "$SPECS"/*.yml; do cmds+="$S plan -f $(basename "$f");"; done
scenario specs specs none "${cmds}$S up -f rich.yml --enable-mig --yes;$S status -f rich.yml;$S down -f rich.yml;\
$S up -f too-big.yml --enable-mig --yes"
scenario no-confirm laptop.yml none "$L up -f stack.yml;$L status -f stack.yml"
scenario no-confirm-mig mixed-a100-4090.yml none "$S up -f stack.yml --enable-mig;$S status -f stack.yml;\
$S up -f stack.yml --enable-mig --yes;$S down -f stack.yml;$S discover"

echo
if [ $fails -eq 0 ]; then
  echo "Mọi kịch bản cho đầu ra giống nhau."
  rm -rf "$WORK"
else
  echo "$fails kịch bản khác nhau, xem $WORK"
fi
exit $fails
