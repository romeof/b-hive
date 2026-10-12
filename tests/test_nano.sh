#!/bin/bash

test_version="test_nano"

# Abort on errors
set -e
trap 'echo "An error occurred. Exiting..."; exit 1' ERR

if [ -z "$LXUSERNAME" ]; then
    echo "LXUSERNAME is not set. Please set it in your environment or export manually."
    exit 1
fi
if [ -z "$TESTDIRECTORY" ]; then
    echo "TESTDIRECTORY is not set. Please set it in your environment or export manually."
    exit 1
fi

# Ensure data directory exists
DEST_DIR="$TESTDIRECTORY/data/nano"
mkdir -p "$DEST_DIR"
SOURCE_DIR=/eos/cms/store/group/phys_btag/b-hive/test_files/data/nano

# Copy or download the two nano test files
if [ -z "$(ls -A $DEST_DIR/*.root 2>/dev/null)" ]; then
    echo "Copying test files to: $DEST_DIR"
    if [ -d "$SOURCE_DIR" ]; then
        echo "Files exist locally."
        cp $SOURCE_DIR/*.root $DEST_DIR/
    else
        echo "Files not found locally. Attempting remote download..."
        scp $LXUSERNAME@lxplus.cern.ch:"$SOURCE_DIR/*.root" $DEST_DIR/
        if [ $? -eq 0 ]; then
            echo "Files downloaded successfully."
        else
            echo "Failed to download the files. Aborting."
            exit 1
        fi
    fi
fi

# Create filelist
FILELIST="$DEST_DIR/filelist.txt"
ls $DEST_DIR/*.root > "$FILELIST"

for task in DatasetConstructorTask TrainingTask InferenceTask ROCCurveTask; do
    for config in deepjet_btvnano deepjet_btvnano_lz4; do
        path="$DATA_PATH/$task/$config/debug/$test_version"
        if [ -d "$path" ]; then
            rm -r "$path"
        fi
    done
done

echo "Begining test..."

printf "\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+         Test 1:  deepjet_btvnano (NanoPFCandidateAndVertexProcessor) + DeepJet                                                   +\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n"

time law run ROCCurveTask \
        --debug True \
        --DatasetConstructorTask-chunk-size 1000 \
        --config deepjet_btvnano \
        --training-version $test_version \
        --dataset-version $test_version \
        --filelist $FILELIST \
        --test-dataset-version $test_version \
        --test-filelist $FILELIST \
        --model-name DeepJet \
        --epochs 2 \
        --batch-size 4 \
        --n-threads 1

printf "\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+         Test 2:  deepjet_btvnano_lz4 (LZ4NanoPFCandidateAndVertexProcessor) + DeepJet                                            +\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n"

time law run ROCCurveTask \
        --debug True \
        --DatasetConstructorTask-chunk-size 1000 \
        --config deepjet_btvnano_lz4 \
        --training-version $test_version \
        --dataset-version $test_version \
        --filelist $FILELIST \
        --test-dataset-version $test_version \
        --test-filelist $FILELIST \
        --model-name DeepJet \
        --epochs 2 \
        --batch-size 4 \
        --n-threads 1

printf "\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "++                                GREAT SUCCESS!!!                                           ++\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n"
