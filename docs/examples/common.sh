# Shared by the Bash examples. Run them from the repository root.
set -euo pipefail

if [[ ! -x .venv/bin/python || ! -f data_recorder.py ]]; then
    echo "Run from the repository root after setup in docs/USER_GUIDE.md." >&2
    exit 1
fi

py() {
    .venv/bin/python "$@"
}

new_run() {
    mkdir -p raw_data || return 1
    local directory
    directory=$(mktemp -d "$PWD/raw_data/$1-XXXXXXXX") || return 1
    echo "Output directory: $directory" >&2
    printf '%s\n' "$directory"
}

# Never fall back to a different run if capture failed or the parent is ambiguous.
take() {
    local matches=("$1"/record_*)
    if [[ ${#matches[@]} != 1 || ! -d ${matches[0]} || -L ${matches[0]} ]]; then
        echo "Expected one recording in $1" >&2
        return 1
    fi
    printf '%s\n' "${matches[0]}"
}

capture() {
    local config=$1 parent=$2 port=$3 run
    py data_recorder.py --config "$config" --output-root "$parent" --port "$port" --launch-server
    run=$(take "$parent")
    py tools/verify_recording.py "$run" --config "$config"
}
