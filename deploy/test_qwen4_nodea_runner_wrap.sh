#!/usr/bin/env bash
# Hook-point test for deploy/qwen4_nodea_runner_wrap.sh, run with a fake runner (no card).
# Use: test_qwen4_wrap.sh WRAPPER   (prints PASS/FAIL per check, exit 1 on any failure)
# Checks are single-quoted so paths with spaces expand inside their quotes when the check runs.
set -uo pipefail
WRAP="$(readlink -f "$1")"
SCRATCH="${TMPDIR:-/mnt/data2/Deletable Test/qwen4_wrap_test}"
mkdir -p "$SCRATCH"
WORK="$(mktemp -d "$SCRATCH/qwen4_wrap_test.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
FAILS=0
check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; FAILS=$((FAILS + 1)); fi; }

cat > "$WORK/fake_runner.sh" <<'EOF'
#!/usr/bin/env bash
echo "proto args=$# scal=${SCAL_CFG_OVERRIDE_PATH:-none}"
printf '%s\n' "$@" > "${FAKE_ARGS_OUT:-/dev/null}"
echo "[FAKE] early line while the runner is still up" >&2
sleep "${FAKE_HOLD_S:-0}"
for i in $(seq 1 120); do echo "[FAKE] stderr line $i padding padding padding padding" >&2; done
echo "proto done"
EOF
chmod +x "$WORK/fake_runner.sh"
echo '{"gaudi2": {}}' > "$WORK/scal.json"

run_wrap() {
  env -i PATH="$PATH" HOME="$WORK" BANZ_QWEN4_MODULE=9 BANZ_QWEN4_RUNNER_BIN="$WORK/fake_runner.sh" \
    BANZ_QWEN4_RUNNER_LOG="$WORK/runner.log" BANZ_QWEN4_RUNNER_LOG_MAX_BYTES=4000 FAKE_ARGS_OUT="$WORK/args.txt" "$@" \
    bash "$WRAP" --serve-stdio > "$WORK/out.txt" 2> "$WORK/err.txt"
}

run_wrap BANZ_QWEN4_SCAL_CFG="$WORK/scal.json"
rc=$?
sleep 1
check "wrapper exits with the runner status" 'test "$rc" -eq 0'
check "stdout carries only the runner protocol lines" 'test "$(grep -c . "$WORK/out.txt")" -eq 2 && grep -q "^proto done" "$WORK/out.txt"'
check "SCAL override path reaches the runner" 'grep -qF "scal=$WORK/scal.json" "$WORK/out.txt"'
check "server still receives every stderr line" 'test "$(grep -c "^\[FAKE\] stderr line" "$WORK/err.txt")" -eq 120'
check "runner log rotated to .1 at the size cap" 'test -s "$WORK/runner.log.1"'
check "runner log stays under twice the cap" 'test "$(cat "$WORK/runner.log" "$WORK/runner.log.1" | wc -c)" -lt 9000'
check "runner log lines are UTC timestamped" 'grep -qE "^20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9:]{8}Z \[FAKE\] stderr line 120" "$WORK/runner.log"'
check "reads slice to 2048 tokens while chats decode" 'grep -qx "prefill_interleave_slice=2048" "$WORK/args.txt"'

run_wrap BANZ_QWEN4_SCAL_CFG=off BANZ_QWEN4_PREFILL_INTERLEAVE_SLICE=1024
check "the read slice env override reaches the runner" 'grep -qx "prefill_interleave_slice=1024" "$WORK/args.txt"'
check "serves the shortest read first" 'grep -qx "prefill_shortest_first=on" "$WORK/args.txt"'

run_wrap BANZ_QWEN4_SCAL_CFG=off BANZ_QWEN4_PREFILL_SHORTEST_FIRST=off
check "the read order env override reaches the runner" 'grep -qx "prefill_shortest_first=off" "$WORK/args.txt"'

run_wrap BANZ_QWEN4_SCAL_CFG=off
check "a new turn's read rides with writers in 2048-token fused steps" 'grep -qx "mixed_piggyback_tokens=2048" "$WORK/args.txt"'

run_wrap BANZ_QWEN4_SCAL_CFG=off BANZ_QWEN4_MIXED_PIGGYBACK_TOKENS=512
check "the fused step budget env override reaches the runner" 'grep -qx "mixed_piggyback_tokens=512" "$WORK/args.txt"'

rm -f "$WORK/runner.log" "$WORK/runner.log.1"
run_wrap BANZ_QWEN4_SCAL_CFG=off FAKE_HOLD_S=4 &
sleep 2
check "a line reaches the runner log while the runner is still up" 'grep -q "early line" "$WORK/runner.log"'
wait
check "SCAL override is unset when turned off" 'grep -q "scal=none" "$WORK/out.txt"'

run_wrap BANZ_QWEN4_SCAL_CFG="$WORK/missing.json"
rc=$?
check "missing SCAL config stops the start with an actionable error" 'test "$rc" -eq 2 && grep -q "BANZ_QWEN4_SCAL_CFG=off" "$WORK/err.txt"'

run_wrap BANZ_QWEN4_SCAL_CFG=off BANZ_QWEN4_RUNNER_LOG=/proc/no_such_dir/runner.log
rc=$?
check "unwritable log keeps the runner serving" 'test "$rc" -eq 0 && test "$(grep -c "^\[FAKE\] stderr line" "$WORK/err.txt")" -eq 120'

run_wrap BANZ_QWEN4_SCAL_CFG=off
check "WY plan builds keep hbm_shared headroom by default" 'grep -qx "wy_pool_headroom_mib=64" "$WORK/args.txt"'

run_wrap BANZ_QWEN4_SCAL_CFG=off BANZ_QWEN4_WY_POOL_HEADROOM_MIB=0
check "the wy_pool_headroom_mib env override reaches the runner" 'grep -qx "wy_pool_headroom_mib=0" "$WORK/args.txt"'

echo "failures=$FAILS"
[ "$FAILS" -eq 0 ]
