#!/bin/sh

set -e -u

DIST_DIR=${1}

# defaults
METHOD=${METHOD:-""}
TASK=${TASK:-""}

echo "checking Python-package distributions in '${DIST_DIR}'"

pip install \
    -qq \
    check-wheel-contents \
    twine || exit 1

echo "twine check..."
twine check --strict "$(echo "${DIST_DIR}"/*)" || exit 1

if { test "${TASK}" = "bdist" || test "${METHOD}" = "wheel"; }; then
    echo "check-wheel-contents..."
    check-wheel-contents "$(echo "${DIST_DIR}"/*.whl)" || exit 1
fi

echo "pydistcheck..."
pip install 'pydistcheck>=0.9.1'
if { test "${TASK}" = "cuda"; }; then
    pydistcheck \
        --inspect \
        --ignore 'compiled-objects-have-debug-symbols' \
        --ignore 'distro-too-large-compressed' \
        --max-allowed-size-uncompressed '550M' \
        --max-allowed-files 808 \
        "$(echo "${DIST_DIR}"/*)" || exit 1
elif { test "${METHOD}" = "wheel"; }; then
    pydistcheck \
        --inspect \
        --ignore 'compiled-objects-have-debug-symbols' \
        --max-allowed-size-compressed '4M' \
        --max-allowed-size-uncompressed '10M' \
        --max-allowed-files 17 \
        "$(echo "${DIST_DIR}"/*)" || exit 1
else
    pydistcheck \
        --inspect \
        --max-allowed-size-compressed '2M' \
        --max-allowed-size-uncompressed '12M' \
        --max-allowed-files 808 \
        "$(echo "${DIST_DIR}"/*)" || exit 1
fi

echo "done checking Python-package distributions"
