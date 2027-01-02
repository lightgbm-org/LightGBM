#!/bin/bash

set -e -E -u -o pipefail

# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")"/test-common.sh

conda create -q -y -n test-env numpy

# shellcheck disable=SC1091
source activate test-env

cmake -B build -S . || exit 1
cmake --build build --target lightgbm -j4 || exit 1

cd ./tests/cpp_tests

../../lightgbm config=train.conf convert_model_language=cpp convert_model=../../src/boosting/gbdt_prediction.cpp

# predict using the origin 'lightgbm' CLI
../../lightgbm config=predict.conf output_result=origin.pred

# re-compile, now that prediction code is replaced with the hard-coded output from the pre-trained model,
# then predict again
cmake --build ../../build --target lightgbm -j4
../../lightgbm config=predict.conf output_result=ifelse.pred

# test that the predictions match
python test.py
