# Historical snapshots use source/v1. Require the same files and accept
# only the corresponding path change in the standalone replay script.
check_model_source() {
    local src=$1
    if [[ -e "$src/model" ]]; then
        diff -qr model "$src/model"
    else
        diff -qr -x verify.sh model "$src/v1" || return 1
        sed 's| model/verify.cc | v1/verify.cc |' model/verify.sh | cmp - "$src/v1/verify.sh"
    fi
}
