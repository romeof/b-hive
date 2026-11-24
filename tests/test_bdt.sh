#!/bin/bash

test_version="test_bdt"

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

mkdir -p "$TESTDIRECTORY/data/BDT"
TEST_FILE="$TESTDIRECTORY/data/BDT/combined_CR_Zee_flav_inclusive.root"

# Copy or download the file
if [ ! -f $TEST_FILE ]; then
    echo "Copying test file to: $TEST_FILE"
    # Define the source file path
    SOURCE_FILE=/eos/cms/store/group/phys_btag/b-hive/test_files/data/BDT/combined_CR_Zee_flav_inclusive.root
    if [ -f "$SOURCE_FILE" ]; then
        echo "File exists locally."
        cp $SOURCE_FILE $TEST_FILE
    else
        echo "File not found locally. Attempting remote download..."
        scp -r $LXUSERNAME@lxplus.cern.ch:$SOURCE_FILE $TEST_FILE
        if [ $? -eq 0 ]; then
            echo "File downloaded successfully."
        else
            echo "Failed to download the file. Aborting."
            exit 1
        fi
    fi
fi

# Create filelist
FILELIST="$TESTDIRECTORY/data/BDT/filelist.txt"
echo "$TEST_FILE" > "$FILELIST"

echo "Deleting old BDT tests."
for task in DatasetConstructorTask TrainingTask InferenceTask ROCCurveTask; do #DatasetConstructorTask
    for config in BDT_ZLL; do
        path="$DATA_PATH/$task/$config/debug/$test_version"
        if [ -d "$path" ]; then
            rm -r "$path"
        fi
    done
done

echo "Begining testing..."

printf "\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+                                                       Test 1:  BDT - No optimization                                                        +\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n"

time law run ROCCurveTask \
        --debug True \
        --DatasetConstructorTask-chunk-size 5000000 \
        --DatasetConstructorTask-coffea-worker 1 \
        --model-type BDT \
        --config BDT_ZLL \
        --training-version $test_version \
        --dataset-version $test_version \
        --filelist $FILELIST \
        --test-dataset-version $test_version \
        --test-filelist $FILELIST  \
        --model-name VHccBDT_multiclass_test \
        --bdt-num-iterations 150 \
        --bdt-learning-rate 0.09 \
        --max-depth 5 \
        --min-data-in-leaf 30 \
        --num-leaves 32 \
        --max-bin 200 \
        --bdt-train-parity even \
        --batch-size 5000 \
        --TrainingTask-loss-weighting True

printf "\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+                                                 Test 2:  BDT - With optuna optimization                                                     +\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n"

time law run ROCCurveTask \
        --debug True \
        --DatasetConstructorTask-chunk-size 5000000 \
        --DatasetConstructorTask-coffea-worker 1 \
        --model-type BDT \
        --config BDT_ZLL \
        --training-version $test_version \
        --dataset-version $test_version \
        --filelist $FILELIST \
        --test-dataset-version $test_version \
        --test-filelist $FILELIST  \
        --model-name VHccBDT_multiclass_test \
        --bdt-num-iterations 150 \
        --max-bin 200 \
        --optuna-metric macro \
        --optuna-n-trials 10 \
        --batch-size 1000 \
        --TrainingTask-loss-weighting True

printf "\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "++                                GREAT SUCCESS!!!                                           ++\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n"
printf "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n"