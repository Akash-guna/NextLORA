#!/usr/bin/env bash
# Back up the models, data and run logs to NYU Box, compressed, with checksums and restore steps.
# From the repo root on the cluster:
#   bash scripts/backup_box.sh list      # what will be packed, with sizes
#   sbatch slurm/backup_pack.sbatch      # pack (CPU job); or: bash scripts/backup_box.sh pack
#   bash scripts/backup_box.sh upload    # copy to Box with rclone, then verify every file's hash
#
# pack: one archive per folder, so any model can be restored alone: output/w0, data/fineweb, each run
# in output/stage1/ (final model, dynamics model, snapshots and its CSV metric log) and in
# output/manhattan/ (except its W0, converted from a public checkpoint), and logs/ + artifacts/
# together. Left out, because runs rebuild them: output/merged (W0 + adapter, merged in minutes),
# output/ref_cache and output/analysis. Each archive is tar | zstd (or gzip), split into PART_SIZE
# pieces (default 4G, under Box's per-file limit), into STAGING (default /scratch/$USER/nextlora-backup),
# with SHA256SUMS, MANIFEST.tsv and RESTORE.md. Packed archives are skipped when run again.
# Model weights are float32 and barely compress: expect the backup to be roughly as large as the folders.
#
# upload: rclone copies STAGING to REMOTE (default box:NextLORA-backup) and checks every file's hash
# against Box; run it again to resume. It installs rclone to ~/.local/bin if missing, and needs a
# Box remote once (it prints the steps if there is none).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

STAGING=${STAGING:-/scratch/$USER/nextlora-backup}
REMOTE=${REMOTE:-box:NextLORA-backup}
PART_SIZE=${PART_SIZE:-4G}
CMD=${1:?usage: bash scripts/backup_box.sh list|pack|upload}

if command -v zstd >/dev/null; then
    EXT=tar.zst COMPRESS=(zstd -T0 -3 -q -c) DECOMPRESS="zstd -d -c"
elif command -v pigz >/dev/null; then
    EXT=tar.gz COMPRESS=(pigz -c -p "${SLURM_CPUS_PER_TASK:-8}") DECOMPRESS="gzip -d -c"
else
    EXT=tar.gz COMPRESS=(gzip -1 -c) DECOMPRESS="gzip -d -c"
fi

archives() {  # name <TAB> folders, one archive per line (a trailing / makes du follow a symlinked
    # folder). Runs are named after their folder (stage1-*, pilot-*, manhattan-*).
    if [ -d output/w0 ]; then printf 'w0\toutput/w0/\n'; fi
    if [ -d data/fineweb ]; then printf 'data-fineweb\tdata/fineweb/\n'; fi
    local d extra=""
    for d in output/stage1/*/ output/manhattan/*/; do
        if [ -d "$d" ] && [ "$d" != output/manhattan/w0/ ]; then printf '%s\t%s\n' "$(basename "$d")" "$d"; fi
    done
    for d in logs artifacts; do
        if [ -d "$d" ]; then extra="$extra $d/"; fi
    done
    if [ -n "$extra" ]; then printf 'logs-artifacts\t%s\n' "${extra# }"; fi
}

kbytes() { du -sk "$@" | awk '{s += $1} END {print s + 0}'; }
human() { awk -v k="$1" 'BEGIN {split("K M G T", u); i = 1; while (k >= 1024 && i < 4) {k /= 1024; i++} printf "%.1f%s", k, u[i]}'; }
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

list() {
    local name paths total=0 k
    while IFS=$'\t' read -r name paths; do
        # shellcheck disable=SC2086
        k=$(kbytes $paths)
        total=$((total + k))
        printf '%-48s %8s  %s\n' "$name" "$(human "$k")" "$paths"
    done < <(archives)
    printf '%-48s %8s\n' "total" "$(human "$total")"
}

restore_notes() {
    cat <<EOF
# Restoring the NextLORA backup

Each archive is a tar of folders relative to the repo root, compressed ($EXT) and split into pieces
named <archive>.$EXT.part-000, -001, ... MANIFEST.tsv lists every archive's folders and sizes.

From the repo root, after downloading the pieces of the archives you want into backup/:

    cd backup && sha256sum -c SHA256SUMS --ignore-missing && cd ..      # macOS: shasum -a 256 -c
    cat backup/w0.$EXT.part-* | $DECOMPRESS | tar -xf -                 # -> output/w0

and the same for any other archive (e.g. stage1-nextlat-warm-seed1234 -> output/stage1/stage1-nextlat-warm-seed1234).
The README's commands then run on the restored folders. Not backed up, rebuilt by the runs:
output/merged (scripts/merge_adapter.py), output/ref_cache (built at the start of a run).
EOF
}

pack() {
    mkdir -p "$STAGING"
    local need free name paths k parts packed
    need=$(list | awk '$1 == "total" {print $2}')
    free=$(df -Pk "$STAGING" | awk 'NR == 2 {print $4}')
    echo "packing $need into $STAGING ($(human "$free") free there), $EXT, pieces of $PART_SIZE"
    while IFS=$'\t' read -r name paths; do
        if [ -e "$STAGING/$name.done" ]; then
            echo "$name: packed already"
            continue
        fi
        rm -f "$STAGING/$name.$EXT.part-"*
        # shellcheck disable=SC2086
        k=$(kbytes $paths)
        echo "$name: $(human "$k") from $paths"
        # -h: archive what symlinks point to (data/ and output/ may be symlinks to scratch)
        # shellcheck disable=SC2086
        tar -h -cf - $paths | "${COMPRESS[@]}" | split -b "$PART_SIZE" -d -a 3 - "$STAGING/$name.$EXT.part-"
        (cd "$STAGING" && sha256 "$name.$EXT.part-"* > "$name.sha256")
        parts=$(ls "$STAGING/$name.$EXT.part-"* | wc -l | tr -d ' ')
        packed=$(kbytes "$STAGING/$name.$EXT.part-"*)
        printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$paths" "$((k * 1024))" "$((packed * 1024))" "$parts" > "$STAGING/$name.manifest"
        touch "$STAGING/$name.done"
        echo "$name: $(human "$packed") in $parts piece(s)"
    done < <(archives)
    {
        printf 'archive\tfolders\tbytes\tpacked_bytes\tpieces\n'
        cat "$STAGING"/*.manifest
    } > "$STAGING/MANIFEST.tsv"
    cat "$STAGING"/*.sha256 > "$STAGING/SHA256SUMS"
    restore_notes > "$STAGING/RESTORE.md"
    echo "packed: $(human "$(kbytes "$STAGING"/*.part-*)") in $STAGING"
}

upload() {
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v rclone >/dev/null; then
        echo "installing rclone to ~/.local/bin"
        local tmp
        tmp=$(mktemp -d)
        curl -fsSL -o "$tmp/rclone.zip" https://downloads.rclone.org/rclone-current-linux-amd64.zip
        (cd "$tmp" && unzip -q rclone.zip)
        mkdir -p "$HOME/.local/bin"
        cp "$tmp"/rclone-*-linux-amd64/rclone "$HOME/.local/bin/"
        rm -rf "$tmp"
    fi
    local remote=${REMOTE%%:*}
    if ! rclone listremotes | grep -qx "$remote:"; then
        cat >&2 <<EOF
No rclone remote "$remote" yet. Set it up once (Box login through NYU single sign-on):
  1. On your laptop:   brew install rclone && rclone authorize "box"
     A browser opens; log in to NYU Box. rclone then prints a token ({"access_token": ...}); copy it.
  2. Here:             rclone config
     n (new remote) -> name: $remote -> storage: box -> client_id and client_secret: blank ->
     box_sub_type: user -> advanced config: n -> auto config / web browser: n -> paste the token -> y
Then run this again. If NYU Box refuses rclone, download the pieces from $STAGING (Open OnDemand's
file browser) and upload them in the Box website instead.
EOF
        exit 1
    fi
    local list
    list=$(mktemp)
    (cd "$STAGING" && for done in *.done; do ls "${done%.done}.$EXT.part-"*; done; ls MANIFEST.tsv SHA256SUMS RESTORE.md) > "$list"
    echo "uploading $(wc -l < "$list" | tr -d ' ') files from $STAGING to $REMOTE"
    rclone copy "$STAGING" "$REMOTE" --files-from "$list" --transfers 4 --retries 10 --low-level-retries 20 \
        --stats 1m --stats-one-line
    rclone check "$STAGING" "$REMOTE" --files-from "$list" --one-way
    echo "uploaded and verified: $REMOTE (restore steps in RESTORE.md there). $STAGING can now be deleted."
    rm -f "$list"
}

case $CMD in
    list) list ;;
    pack) pack ;;
    upload) upload ;;
    *) echo "usage: bash scripts/backup_box.sh list|pack|upload" >&2; exit 1 ;;
esac
