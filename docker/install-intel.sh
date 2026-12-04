#!/bin/sh
set -eu

# Trixie ships VA-API and the ICD loaders. Use Intel's matched compute-runtime
# and graphics compiler release packages for the OpenCL and Level Zero drivers.
# https://github.com/intel/compute-runtime/releases/tag/26.09.37435.1
temp_dir=$(mktemp -d)
trap 'rm -rf "$temp_dir"' EXIT
install -d -o _apt -m 0755 "$temp_dir"
compute_release=https://github.com/intel/compute-runtime/releases/download/26.09.37435.1
igc_release=https://github.com/intel/intel-graphics-compiler/releases/download/v2.30.1
while read -r sha256 url; do
    /usr/lib/apt/apt-helper download-file "$url" "$temp_dir/${url##*/}" "SHA256:$sha256"
done <<EOF
9d712f71c18baee076de9961dda71e8089291e1bd0deb5d649ab5ba5de114f97 $compute_release/libigdgmm12_22.9.0_amd64.deb
611c758c169a81c91bfc0b089cb6a53949ec2b6aedbf892635a579c529c63e7a $compute_release/intel-opencl-icd_26.09.37435.1-0_amd64.deb
9fb35fbccbb5f85a60283803de961398ec8ae7d23bfd07f1f272307f596972c9 $compute_release/libze-intel-gpu1_26.09.37435.1-0_amd64.deb
0a3114a6f74bf6382d5976633c262ff4c392273828424fce04c7185071f8b2ca $igc_release/intel-igc-core-2_2.30.1+20950_amd64.deb
9b24a5778af3c4a6bd211a21e7b6860fde9c6869b29c7c4423b5b1a949db13fd $igc_release/intel-igc-opencl-2_2.30.1+20950_amd64.deb
EOF

apt-get update
apt-get install -y --no-install-recommends \
    intel-media-va-driver ocl-icd-libopencl1 libva-drm2 libze1 "$temp_dir"/*.deb
rm -rf /var/lib/apt/lists/*

# Both wheels install the same onnxruntime module. Installing .[openvino]
# would also pull in the CPU wheel through Keystone's base dependencies.
python3 - > "$temp_dir/openvino-requirements.txt" <<'PY'
import tomllib

with open("pyproject.toml", "rb") as config:
    requirements = tomllib.load(config)["project"]["optional-dependencies"]["openvino"]
print(*requirements, sep="\n")
PY
pip uninstall -y onnxruntime
pip install --no-cache-dir -r "$temp_dir/openvino-requirements.txt"
