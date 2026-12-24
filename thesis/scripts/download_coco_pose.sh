#!/usr/bin/env bash
# Fetches COCO 2017 for the two detectors, into the directory given as the first
# argument (default ~/data/coco):
#   val2017      images, 1 GB    the evaluation split
#   annotations  241 MB          boxes and keypoints of both splits
#   train2017    images, 18 GB   the pool of every calibration and planning draw;
#                                fetched only with --train, since evaluating a
#                                network does not need it
#
#   bash thesis/scripts/download_coco_pose.sh [DIR] [--train]
#
# Parts already on disk are skipped, and an interrupted download resumes.
set -euo pipefail

root=$HOME/data/coco
with_train=no
for arg in "$@"; do
    if [[ $arg == --train ]]; then with_train=yes; else root=$arg; fi
done
mkdir -p "$root" && cd "$root"

# fetch <path under images.cocodataset.org> <file or folder it must produce>
fetch() {
    local archive=${1##*/}
    if [[ -e $2 && ! -e $archive ]]; then      # an archive still here was not fully unpacked
        echo "found $2"
        return
    fi
    wget --continue "http://images.cocodataset.org/$1"
    unzip -nq "$archive"
    rm -- "$archive"
}

fetch zips/val2017.zip val2017
fetch annotations/annotations_trainval2017.zip annotations/person_keypoints_train2017.json
[[ $with_train == yes ]] && fetch zips/train2017.zip train2017
echo "COCO 2017 is in $root"
