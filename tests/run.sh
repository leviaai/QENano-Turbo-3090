#!/bin/bash
# Every test that needs no card and no model:  bash tests/run.sh   (g++; nvcc for a few, they are skipped without it). About a minute on 16 threads
cd "$(dirname "$(readlink -f "$0")")/.."; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; PY=${PYTHON:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}; export CUDA_VISIBLE_DEVICES= T PY
M=src/models/mistral5; CX=${CXX:-g++}; export M CX
one() { # NAME KIND ...
  n=$1; k=$2; shift 2; l=$T/$n.log
  case $k in
    py) timeout 1200 $PY "$@" > $l 2>&1;;
    sh) timeout 300 bash "$@" > $l 2>&1;;
    cc) $CX -O2 -std=c++20 -w -ffp-contract=off -Isrc -I$M "$@" -lpthread -ldl -o $T/$n > $l 2>&1 && (mkdir -p $T/d_$n; a=; [ $n = mistral5_lora_unit ] && a=$T/d_$n; timeout 1200 $T/$n $a >> $l 2>&1);;
    nv) command -v nvcc > /dev/null || { echo "skip  $n (no nvcc)"; exit 0; }; nvcc -x c++ -O2 -std=c++20 -w -Isrc -I$M "$@" -lpthread -ldl -o $T/$n > $l 2>&1 && (cd $T && timeout 300 ./$n >> $l 2>&1);;
  esac; r=$?
  case $r in 0) echo "ok    $n";; 77) echo "skip  $n ($(tail -1 $l | cut -c1-120))";; *) echo "FAIL  $n"; tail -4 $l | cut -c1-300; exit 1;; esac
}
export -f one
L=(); add() { L+=("$*"); }
for t in tests/test_*.py; do n=$(basename $t .py); case $n in test_portable|test_nanofmt) add $n py -m pytest -q $t;; test_image_overlap|test_mistral_vision) $PY -c 'import torch' 2>/dev/null && add $n py $t || echo "skip  $n (needs torch)";; *) add $n py $t;; esac; done
for n in steering_dial_unit rewind_unit mistral5_cards_lib_test mistral5_ahead_unit mistral5_stats_host_test; do add $n py tests/$n.py; done
for f in tests/*_unit.cpp; do n=$(basename $f .cpp); case $n in
  mistral5_win_host_unit) ;;
  mistral5_admit_room_unit) add $n sh tests/mistral5_admit_room.sh;;
  mistral5_links_cache_unit) add $n nv $f;;
  mistral5_lora_unit) add $n cc $f $M/load_lora.cpp src/common/load_safetensors.cpp;;
  mistral5_lane_step_unit) add $n cc $f $M/moe_lane_step.cpp $M/moe_lane.cpp;;
  mistral5_cpu_lane_unit) add $n cc $f $M/moe_lane.cpp;;
  *) add $n cc $f;; esac; done
for n in cards_at_start_test mistral5_need_test; do add $n py tests/$n.py; done; add mistral5_events_2 py tests/mistral5_events_test.py --cards 2
# minutes each:  LONG=1 bash tests/run.sh
[ "${LONG:-0}" = 1 ] && { add mistral5_events_3 py tests/mistral5_events_test.py; add mistral5_events_4 py tests/mistral5_events_test.py --cards 4; add mistral5_placer_mock cc tests/mistral5_placer_mock.cpp $M/moe_lane_step.cpp $M/moe_lane.cpp; }
printf '%s\n' "${L[@]}" | xargs -P "${JOBS:-$(( $(nproc) < 16 ? $(nproc) : 16 ))}" -I{} bash -c 'one {}'; r=$?
[ $r = 0 ] && echo "all ${#L[@]} passed" || echo "some tests failed"; exit $r
