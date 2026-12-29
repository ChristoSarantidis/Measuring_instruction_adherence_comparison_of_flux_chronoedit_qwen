#!/usr/bin/env bash
#
# run_all_experiments.sh
#
# Runs, one after the other:
#   0. Exclusion: originals that already contain a requested class are moved
#      to "excluded" folders                                              (.venv-yolo)
#   1. FLUX.1-Kontext, Qwen-Image-Edit and ChronoEdit in full precision   (.venv-flux)
#   2. YOLO detection and the metrics                                     (.venv-yolo)
# After every step it checks the logs and emails you the result.
#
# First check everything and get a test email (takes a few seconds):
#     chmod 700 run_all_experiments.sh
#     ./run_all_experiments.sh --check
#
# Then start it (keeps running after you disconnect):
#     nohup ./run_all_experiments.sh > /dev/null 2>&1 &
#
# Follow it:
#     tail -f ~/Panos/dataset/run_logs/latest/run_all.log
#
# Stop it (stops the running model and its workers too, and emails you):
#     pkill -f run_all_experiments.sh

# =============================== Settings ===============================
RESEND_API_KEY="[your_api_key_here]"   # get it from https://resend.com/dashboard/api-keys
EMAIL_TO="[your_email_here]"           # your email address, for the test emails and final report
EMAIL_FROM="onboarding@resend.dev"     # Resend's test sender: only sends to your own address

DATASET_DIR="${DATASET_DIR:-$HOME/[your_directory_here]}"  # <-- path to your dataset folder
VENV_GEN="${VENV_GEN:-$HOME/[your_venv_gen_here]}"      # for the generation scripts
VENV_YOLO="${VENV_YOLO:-$HOME/[your_venv_yolo_here]}"    # for the YOLO scripts
YOLO_WEIGHTS="${YOLO_WEIGHTS:-$HOME/[your_yolo_weights_here]}"    # <-- path to your YOLO file

# Models, in the order they run: "script|short name|label". Delete a line to skip a model.
MODELS=(
    "edit_gen_Kontext_BF16.py|kontext|FLUX.1-Kontext [dev]"
    "edit_gen_Qwen_BF16.py|qwen|Qwen-Image-Edit-2511"
    "edit_gen_ChronoEdit_BF16.py|chronoedit|ChronoEdit-14B"
)

RUN_EXCLUSION=1       # 1 = first exclude originals that already contain a requested class
EXCLUSION_CONF=0.25   #     minimum YOLO confidence for an object to count as already there
EXCLUSION_PER_IMAGE=0 #     0 = exclude the whole figure (all resolutions), 1 = only the versions where it was found
EXCLUDE_GENERATED=1   #     1 = also move images already generated from excluded figures out of the YOLO folders
RUN_YOLO=1            # 1 = run yolo_detect.py and yolo_metrics.py at the end
RETRY_INCOMPLETE=1    # 1 = if images are missing after a model's run, retry those once
REQUIRE_EMAIL=1       # 1 = stop at the start if the test email can't be sent
# ========================================================================

set -u
shopt -s nullglob
export RESEND_API_KEY
export FLUX_BASE_DIR="$DATASET_DIR"

RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"     # date, time and process number: unique per run
RUN_DIR="$DATASET_DIR/run_logs/$RUN_ID"
mkdir -p "$RUN_DIR" || { echo "Cannot create $RUN_DIR"; exit 1; }
ln -sfn "$RUN_DIR" "$DATASET_DIR/run_logs/latest"
exec > >(tee -a "$RUN_DIR/run_all.log") 2>&1

RUN_START=$(date +%s)
SUMMARY=()          # one line per step, for the final email
OVERALL="OK"
CURRENT_STEP="starting"

# ---------------- Helpers ----------------
say()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
hms()  { printf '%dh %02dm' $(($1 / 3600)) $(($1 % 3600 / 60)); }
when() { date -d "@$1" '+%Y-%m-%d %H:%M'; }

use_venv() {
    set +u
    if type deactivate >/dev/null 2>&1; then deactivate; fi
    # shellcheck disable=SC1090,SC1091
    source "$1/bin/activate"
    set -u
    say "Activated $(basename "$1") ($(command -v python))"
}

leave_venv() {
    set +u
    if type deactivate >/dev/null 2>&1; then
        say "Deactivated $(basename "${VIRTUAL_ENV:-venv}")"
        deactivate
    fi
    set -u
}

# grep that never waits for keyboard input when there are no files
grep_logs() {
    local pattern="$1"; shift
    (( $# )) || return 0
    grep -h -e "$pattern" "$@" 2>/dev/null
}

CHILD=""
# Runs a command, shows its output and saves it to a log file. The command runs in the
# background while the script waits, so a stop request is handled immediately.
run_logged() {      # log file, command...
    local log="$1"; shift
    { "$@" 2>&1 | tee "$log"; exit "${PIPESTATUS[0]}"; } &
    CHILD=$!
    wait "$CHILD"
    local rc=$?
    CHILD=""
    return "$rc"
}

send_email() {      # subject, body file
    "$VENV_GEN/bin/python" "$DATASET_DIR/send_email.py" \
        --to "$EMAIL_TO" --sender "$EMAIL_FROM" --subject "$1" --body-file "$2" \
        || { say "WARNING: the email could not be sent; continuing."; return 1; }
}

on_stop() {
    trap - INT TERM
    say "Stop requested during: $CURRENT_STEP"
    if [ -n "$CHILD" ]; then
        say "Stopping the running scripts and their workers..."
        pkill -TERM -f "edit_gen_.*_BF16[.]py|yolo_detect[.]py|yolo_metrics[.]py|exclude_originals[.]py" 2>/dev/null
        kill -TERM "$CHILD" 2>/dev/null
        wait "$CHILD" 2>/dev/null
        sleep 2
    fi
    leave_venv
    local body="$RUN_DIR/stopped_email.txt"
    {
        echo "The experiment run was stopped during: $CURRENT_STEP"
        echo
        echo "Finished before it stopped:"
        if (( ${#SUMMARY[@]} )); then printf '  %s\n' "${SUMMARY[@]}"; else echo "  nothing"; fi
        echo
        echo "Run the script again to continue: finished images are skipped."
        echo "Logs: $RUN_DIR"
    } > "$body"
    send_email "Experiments STOPPED during $CURRENT_STEP" "$body"
    exit 143
}
trap on_stop INT TERM

# ---------------- Checks before starting ----------------
preflight() {
    local problems=() entry script short label
    [ -d "$DATASET_DIR" ] || problems+=("Dataset folder not found: $DATASET_DIR")
    [ -f "$DATASET_DIR/prompts_all_objects.txt" ] || problems+=("Prompt file not found: $DATASET_DIR/prompts_all_objects.txt")
    [ -f "$DATASET_DIR/send_email.py" ] || problems+=("send_email.py not found in $DATASET_DIR")
    [ -f "$VENV_GEN/bin/activate" ] || problems+=("Generation environment not found: $VENV_GEN")
    for entry in "${MODELS[@]}"; do
        IFS='|' read -r script short label <<< "$entry"
        [ -f "$DATASET_DIR/$script" ] || problems+=("Script not found: $DATASET_DIR/$script")
    done
    if [ "$RUN_YOLO" = "1" ] || [ "$RUN_EXCLUSION" = "1" ]; then
        [ -f "$VENV_YOLO/bin/activate" ] || problems+=("YOLO environment not found: $VENV_YOLO")
        [ -f "$YOLO_WEIGHTS" ] || problems+=("YOLO weights not found: $YOLO_WEIGHTS (set YOLO_WEIGHTS at the top)")
        [ -x "$VENV_YOLO/bin/python" ] && ! "$VENV_YOLO/bin/python" -c "import ultralytics" 2>/dev/null \
            && problems+=("ultralytics is not installed in $VENV_YOLO")
    fi
    if [ "$RUN_YOLO" = "1" ]; then
        [ -f "$DATASET_DIR/yolo_detect.py" ] || problems+=("yolo_detect.py not found in $DATASET_DIR")
        [ -f "$DATASET_DIR/yolo_metrics.py" ] || problems+=("yolo_metrics.py not found in $DATASET_DIR")
    fi
    if [ "$RUN_EXCLUSION" = "1" ]; then
        [ -f "$DATASET_DIR/exclude_originals.py" ] || problems+=("exclude_originals.py not found in $DATASET_DIR")
    fi
    [ -x "$VENV_GEN/bin/python" ] && ! "$VENV_GEN/bin/python" -c "import resend" 2>/dev/null \
        && problems+=("The resend package is not installed in $VENV_GEN")

    if (( ${#problems[@]} )); then
        say "Cannot start:"
        printf '  - %s\n' "${problems[@]}"
        if [ -x "$VENV_GEN/bin/python" ] && [ -f "$DATASET_DIR/send_email.py" ]; then
            printf 'The experiments could not start:\n\n' > "$RUN_DIR/cannot_start_email.txt"
            printf '  - %s\n' "${problems[@]}" >> "$RUN_DIR/cannot_start_email.txt"
            send_email "Experiments could NOT start" "$RUN_DIR/cannot_start_email.txt"
        fi
        exit 1
    fi
    say "All checks passed."
}

# ---------------- Excluded images ----------------
# Workers report an excluded image as "missing source"; these patterns let the checks
# tell those apart from real problems.
EXCLUDED_PATTERNS="$RUN_DIR/excluded_patterns.txt"
refresh_excluded_patterns() {
    : > "$EXCLUDED_PATTERNS"
    if [ -f "$DATASET_DIR/excluded_images.txt" ]; then
        awk -F/ 'NF >= 3 { print "/" $(NF-2) "/" $(NF-1) "/" $NF }' \
            "$DATASET_DIR/excluded_images.txt" > "$EXCLUDED_PATTERNS"
    fi
}

# Progress of a generation script, counting only the source images still on disk.
# Prints "done kept listed unexplained group". "unexplained" = listed images that are
# missing but NOT excluded (their paths are written to the file given as $2).
gen_progress() {
    python - "$1" "$DATASET_DIR/excluded_images.txt" "$2" <<'PYEOF'
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("gen", sys.argv[1])
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
tail = lambda p: "/".join(os.path.normpath(p).split(os.sep)[-3:])
excluded = set()
if os.path.isfile(sys.argv[2]):
    excluded = {tail(l.strip()) for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
jobs = gen.build_jobs()
kept = [j[0] for j in jobs if os.path.isfile(j[0])]
done = sum(1 for s in kept if os.path.isfile(gen.output_path_for(s, create=False)))
unexplained = [j[0] for j in jobs if not os.path.isfile(j[0]) and tail(j[0]) not in excluded]
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write("".join(p + "\n" for p in unexplained))
print(done, len(kept), len(jobs), len(unexplained), gen.MODEL["group"])
PYEOF
}

# ---------------- One generation model ----------------
run_model() {
    local script="$1" short="$2" label="$3"
    local t0 t1 rc=0 attempt attempts=0 max=1 prog="" done_n="?" kept="?" total="?" unexplained=0 group=""
    local launch_log wdir old
    [ "$RETRY_INCOMPLETE" = "1" ] && max=2
    CURRENT_STEP="$label"
    t0=$(date +%s)

    say "################ $label (full precision) ################"
    use_venv "$VENV_GEN"
    cd "$DATASET_DIR" || return 1

    # Worker logs from earlier runs (e.g. your tests) go aside, so they can't be mixed up with this run.
    old=(worker_"$short"_bf16_gpu*.log)
    if (( ${#old[@]} )); then
        mkdir -p "$RUN_DIR/earlier_worker_logs"
        mv "${old[@]}" "$RUN_DIR/earlier_worker_logs/"
    fi

    for attempt in $(seq 1 "$max"); do
        attempts=$attempt
        launch_log="$RUN_DIR/${short}_attempt${attempt}_launcher.log"
        say "$label: attempt $attempt of $max"
        run_logged "$launch_log" python "$script"
        rc=$?
        (( rc >= 128 )) && rc=130     # stopped or killed

        wdir="$RUN_DIR/${short}_attempt${attempt}_workers"
        mkdir -p "$wdir"
        old=(worker_"$short"_bf16_gpu*.log)
        (( ${#old[@]} )) && mv "${old[@]}" "$wdir/"

        prog=$(gen_progress "$script" "$RUN_DIR/${short}_missing_sources.txt")
        read -r done_n kept total unexplained group <<< "$prog"
        say "$label: exit code $rc, $done_n of $kept images done ($((total - kept)) of $total not on disk)"

        [ "$rc" = "130" ] && break
        [ -n "$prog" ] && [ "$done_n" = "$kept" ] && break
        [ "$attempt" -lt "$max" ] && say "$label: some images are missing; retrying them once."
    done

    # Leave the last worker logs in the dataset folder as well, as before.
    local last_logs=("$RUN_DIR/${short}_attempt${attempts}_workers/"*.log)
    (( ${#last_logs[@]} )) && cp "${last_logs[@]}" "$DATASET_DIR/"
    leave_venv
    t1=$(date +%s)

    # ---- Checks (the same greps as by hand, over this run's logs) ----
    local all_logs=("$RUN_DIR/${short}"_attempt*_workers/*.log)
    local earlier_logs=()
    (( attempts > 1 )) && earlier_logs=("$RUN_DIR/${short}_attempt1_workers/"*.log)
    local launch_logs=("$RUN_DIR/${short}"_attempt*_launcher.log)

    local failed_last failed_earlier quantized precision ok_count crashed=() f
    failed_last=$(grep_logs '\[!\]' "${last_logs[@]}" | grep -vF -f "$EXCLUDED_PATTERNS")
    failed_earlier=$(grep_logs '\[!\]' "${earlier_logs[@]}" | grep -vF -f "$EXCLUDED_PATTERNS")
    quantized=$(grep_logs 'QUANTIZED' "${all_logs[@]}")
    precision=""
    (( ${#last_logs[@]} )) && precision=$(grep_logs 'params,' "${last_logs[0]}" | sed 's/^\[[0-9:]*\] *//')
    ok_count=$(grep_logs '\[OK\]' "${all_logs[@]}" | wc -l)
    for f in "${last_logs[@]}"; do grep -q 'Traceback' "$f" && crashed+=("$f"); done

    local problems=() notes=()
    [ "$rc" = "130" ] && problems+=("The run was interrupted before it finished.")
    local excluded_n=0
    if [ -z "$prog" ]; then
        problems+=("Could not read the progress of $script (see $launch_log).")
    else
        excluded_n=$((total - kept - unexplained))
        [ "$done_n" != "$kept" ] && problems+=("Only $done_n of $kept images exist. Run $script again to generate the missing ones.")
        [ "$unexplained" != "0" ] && problems+=("$unexplained source image(s) are missing and were NOT excluded:" \
                                                "$(head -10 "$RUN_DIR/${short}_missing_sources.txt")")
        (( excluded_n > 0 )) && notes+=("$excluded_n of the $total listed images are excluded (the original already contains a requested class), so they are skipped on purpose. The per-GPU 'failed' counts include them.")
    fi
    grep -q 'No usable GPUs' "${launch_logs[@]}" 2>/dev/null && problems+=("No free GPUs were found, so nothing was launched.")
    grep -q 'Download failed' "${launch_logs[@]}" 2>/dev/null && problems+=("The model files could not be checked or downloaded.")
    grep -q 'Skipping busy GPU' "${launch_logs[@]}" 2>/dev/null && notes+=("Some GPUs were busy (used by someone else) and were skipped.")
    grep -q 'All outputs already exist' "${launch_logs[0]}" 2>/dev/null && notes+=("All images already existed, so nothing new was generated.")
    [ -n "$quantized" ] && problems+=("Compression was detected in the log, which should never happen:" "$quantized")
    [ -n "$failed_last" ] && problems+=("Failed images (last attempt):" "$(head -30 <<< "$failed_last")")
    for f in "${crashed[@]}"; do
        problems+=("A worker crashed ($(basename "$f")). Its last lines:" "$(tail -15 "$f")")
    done
    if [ -n "$failed_earlier" ] && [ "$done_n" = "$kept" ]; then
        notes+=("These failed on the first attempt and were regenerated on the retry:" "$(head -30 <<< "$failed_earlier")")
    fi

    local status="OK"
    (( ${#problems[@]} )) && status="PROBLEMS" && OVERALL="PROBLEMS"
    SUMMARY+=("$label: $status, $done_n/$kept images$( (( excluded_n > 0 )) && echo " ($excluded_n excluded)"), $(hms $((t1 - t0)))")

    local body="$RUN_DIR/${short}_email.txt"
    {
        echo "$label, full precision: $status"
        echo
        echo "Images:    $done_n of $kept in ${group:-the output folders}$( (( excluded_n > 0 )) && echo "   ($excluded_n of $total excluded)")"
        echo "Started:   $(when "$t0")"
        echo "Finished:  $(when "$t1")   ($(hms $((t1 - t0))))"
        echo "Attempts:  $attempts      Images generated in this run: $ok_count"
        echo
        echo "Per GPU (last attempt):"
        if (( ${#last_logs[@]} )); then
            for f in "${last_logs[@]}"; do
                echo "  $(basename "$f" .log): $(grep -h 'done:' "$f" | tail -1 | sed 's/.*done: //')"
            done
        else
            echo "  no worker logs (nothing was launched)"
        fi
        echo
        echo "Precision check (every component, from the first worker's log):"
        if [ -n "$precision" ]; then sed 's/^/  /' <<< "$precision"; else echo "  not available"; fi
        echo
        echo "Problems:"
        if (( ${#problems[@]} )); then printf '%s\n' "${problems[@]}" | sed 's/^/  /'; else echo "  None."; fi
        if (( ${#notes[@]} )); then
            echo
            echo "Notes:"
            printf '%s\n' "${notes[@]}" | sed 's/^/  /'
        fi
        echo
        echo "Logs: $RUN_DIR"
    } > "$body"

    say "$label: $status"
    cat "$body"
    send_email "$label (full precision) finished - $status" "$body"
    return "$rc"
}

# ---------------- Exclusion of originals ----------------
run_exclusion() {
    local t0 t1 rc problems=() summary warnings n_excluded=0
    CURRENT_STEP="Exclusion of original images"
    t0=$(date +%s)

    say "################ Exclusion of originals that already contain a requested class ################"
    use_venv "$VENV_YOLO"
    cd "$DATASET_DIR" || return 1
    local args=(--weights "$YOLO_WEIGHTS" --conf "$EXCLUSION_CONF")
    [ "$EXCLUSION_PER_IMAGE" = "1" ] && args+=(--per-image)
    [ "$EXCLUDE_GENERATED" = "1" ] && args+=(--also-generated)
    run_logged "$RUN_DIR/exclusion.log" python exclude_originals.py "${args[@]}"
    rc=$?
    leave_venv
    t1=$(date +%s)
    (( rc >= 128 )) && return 130
    refresh_excluded_patterns

    summary=$(sed -n '/^=== Exclusion summary ===$/,/^=== End of summary ===$/p' "$RUN_DIR/exclusion.log" | sed '1d;$d')
    [ -f "$DATASET_DIR/excluded_images.txt" ] && n_excluded=$(grep -c . "$DATASET_DIR/excluded_images.txt")
    if [ -z "$summary" ]; then
        problems+=("The exclusion did not finish (exit code $rc). Its last lines:" "$(tail -8 "$RUN_DIR/exclusion.log")")
    else
        [ "$rc" != "0" ] && problems+=("exclude_originals.py finished with exit code $rc.")
        warnings=$(grep -h '^\[!\]' "$RUN_DIR/exclusion.log")
        [ -n "$warnings" ] && problems+=("$warnings")
    fi

    local status="OK"
    (( ${#problems[@]} )) && status="PROBLEMS" && OVERALL="PROBLEMS"
    SUMMARY+=("Exclusion of original images: $status, $n_excluded original image(s) excluded, $(hms $((t1 - t0)))")

    local body="$RUN_DIR/exclusion_email.txt"
    {
        echo "Exclusion of original images: $status"
        echo
        echo "Every version of each figure (full size, 720p, 1080p, 2K, 4K) was checked with YOLO, only for"
        echo "the classes its prompt will add; any other class (a bird, a person...) is ignored. Figures"
        echo "where one of those classes is already present were moved (not copied) into \"excluded\""
        echo "folders, so they are not generated or evaluated."
        echo
        echo "Weights:   $YOLO_WEIGHTS"
        echo "Finished:  $(when "$t1")   ($(hms $((t1 - t0))))"
        echo
        if [ -n "$summary" ]; then echo "$summary"; else echo "No summary (the script did not finish)."; fi
        echo
        echo "Problems:"
        if (( ${#problems[@]} )); then printf '%s\n' "${problems[@]}" | sed 's/^/  /'; else echo "  None."; fi
        echo
        echo "Review pictures (copies showing only the boxes that caused each exclusion):"
        echo "  $DATASET_DIR/exclusion_results/review/"
        echo "Undo everything: python exclude_originals.py --restore   (in .venv-yolo)"
        echo "Logs: $RUN_DIR"
    } > "$body"

    say "Exclusion: $status"
    cat "$body"
    send_email "Exclusion of original images finished - $status" "$body"
    [ -z "$summary" ] && return 1
    return 0
}

# ---------------- YOLO and metrics ----------------
run_yolo() {
    local t0 t1 rc_d rc_m=0 problems=() notes=()
    CURRENT_STEP="YOLO detection and metrics"
    t0=$(date +%s)

    say "################ YOLO detection and metrics ################"
    use_venv "$VENV_YOLO"
    cd "$DATASET_DIR" || return 1

    run_logged "$RUN_DIR/yolo_detect.log" python yolo_detect.py --weights "$YOLO_WEIGHTS"
    rc_d=$?
    if [ "$rc_d" = "0" ] || grep -q '^Done:' "$RUN_DIR/yolo_detect.log"; then
        run_logged "$RUN_DIR/yolo_metrics.log" python yolo_metrics.py
        rc_m=$?
    else
        rc_m=1
        echo "Skipped because yolo_detect.py did not finish." > "$RUN_DIR/yolo_metrics.log"
    fi
    leave_venv
    t1=$(date +%s)

    local warnings
    [ "$rc_d" != "0" ] && problems+=("yolo_detect.py exited with code $rc_d.")
    [ "$rc_m" != "0" ] && problems+=("yolo_metrics.py exited with code $rc_m.")
    warnings=$(grep -h '\[!\]' "$RUN_DIR/yolo_detect.log" "$RUN_DIR/yolo_metrics.log" 2>/dev/null)
    [ -n "$warnings" ] && problems+=("Warnings:" "$(head -30 <<< "$warnings")")
    grep -q 'Traceback' "$RUN_DIR/yolo_detect.log" "$RUN_DIR/yolo_metrics.log" 2>/dev/null \
        && problems+=("A YOLO script crashed. Its last lines:" "$(tail -15 "$RUN_DIR/yolo_metrics.log")")

    local status="OK"
    (( ${#problems[@]} )) && status="PROBLEMS" && OVERALL="PROBLEMS"
    SUMMARY+=("YOLO detection and metrics: $status, $(hms $((t1 - t0)))")

    local body="$RUN_DIR/yolo_email.txt"
    {
        echo "YOLO detection and metrics: $status"
        echo
        echo "Weights:   $YOLO_WEIGHTS"
        echo "Finished:  $(when "$t1")   ($(hms $((t1 - t0))))"
        echo
        sed -n '/^Found [0-9]* images:/,/^$/p' "$RUN_DIR/yolo_detect.log"
        grep -h '^Done:' "$RUN_DIR/yolo_detect.log"
        echo
        sed -n '/^By model$/,/^CSV files written/p' "$RUN_DIR/yolo_metrics.log"
        echo
        echo "Problems:"
        if (( ${#problems[@]} )); then printf '%s\n' "${problems[@]}" | sed 's/^/  /'; else echo "  None."; fi
        echo
        echo "Results: $DATASET_DIR/yolo_results"
        echo "Logs:    $RUN_DIR"
    } > "$body"

    say "YOLO: $status"
    cat "$body"
    send_email "YOLO detection and metrics finished - $status" "$body"
}

# ---------------- Main ----------------
preflight

if [ "${1:-}" = "--check" ]; then
    {
        echo "Test email from run_all_experiments.sh on $(hostname)."
        echo
        echo "All checks passed. These steps will run:"
        [ "$RUN_EXCLUSION" = "1" ] && echo "  - Exclusion of originals that already contain a requested class"
        for entry in "${MODELS[@]}"; do
            IFS='|' read -r script short label <<< "$entry"
            echo "  - $label, full precision ($script)"
        done
        [ "$RUN_YOLO" = "1" ] && echo "  - YOLO detection and metrics ($YOLO_WEIGHTS)"
    } > "$RUN_DIR/check_email.txt"
    if send_email "Test email: experiments are ready to start" "$RUN_DIR/check_email.txt"; then
        say "Check finished: everything is ready, and a test email was sent to $EMAIL_TO."
    else
        say "Check finished: everything is ready, but the test email FAILED (see above)."
    fi
    exit 0
fi

say "Run folder: $RUN_DIR"
START_BODY="$RUN_DIR/start_email.txt"
{
    echo "The experiments have started on $(hostname) at $(when "$RUN_START")."
    echo
    echo "They will run in this order:"
    [ "$RUN_EXCLUSION" = "1" ] && echo "  - Exclusion of originals that already contain a requested class"
    for entry in "${MODELS[@]}"; do
        IFS='|' read -r script short label <<< "$entry"
        echo "  - $label, full precision ($script)"
    done
    [ "$RUN_YOLO" = "1" ] && echo "  - YOLO detection and metrics"
    echo
    echo "You'll get an email after each one."
    echo "Logs: $RUN_DIR"
} > "$START_BODY"

if ! send_email "Experiments started" "$START_BODY"; then
    if [ "$REQUIRE_EMAIL" = "1" ]; then
        say "The test email could not be sent, so nothing was started."
        say "Fix the email settings, or set REQUIRE_EMAIL=0 at the top to run without emails."
        exit 1
    fi
fi

STOPPED=0
ABORTED=0
refresh_excluded_patterns

if [ "$RUN_EXCLUSION" = "1" ]; then
    run_exclusion
    case $? in
        0)   ;;
        130) STOPPED=1 ;;
        *)   ABORTED=1
             OVERALL="PROBLEMS"
             SUMMARY+=("Generation and YOLO: NOT started, because the exclusion did not finish")
             say "The exclusion did not finish, so nothing else is started." ;;
    esac
fi

if [ "$STOPPED" = "0" ] && [ "$ABORTED" = "0" ]; then
    for entry in "${MODELS[@]}"; do
        IFS='|' read -r script short label <<< "$entry"
        run_model "$script" "$short" "$label"
        if [ "$?" = "130" ]; then
            STOPPED=1
            say "The $label run was interrupted, so the remaining steps are skipped."
            break
        fi
    done
fi

if [ "$STOPPED" = "0" ] && [ "$ABORTED" = "0" ] && [ "$RUN_YOLO" = "1" ]; then
    run_yolo
fi

RUN_END=$(date +%s)
FINAL_BODY="$RUN_DIR/final_email.txt"
[ "$STOPPED" = "1" ] && OVERALL="STOPPED"
{
    echo "All steps are done: $OVERALL"
    echo
    printf '  %s\n' "${SUMMARY[@]}"
    echo
    echo "Started:   $(when "$RUN_START")"
    echo "Finished:  $(when "$RUN_END")   ($(hms $((RUN_END - RUN_START))))"
    echo "Logs:      $RUN_DIR"
} > "$FINAL_BODY"
cat "$FINAL_BODY"
send_email "All experiments finished - $OVERALL" "$FINAL_BODY"
