#!/bin/sh
# One-time node setup, run as root on the node by deploy/prepare-node.sh.
# Lets containerd pull images from the plain-HTTP registry on the Mac.
set -e
REGISTRY=192.168.64.1:5002
CFG=/etc/containerd/config.toml
DIR=/etc/containerd/certs.d/$REGISTRY

mkdir -p "$DIR"
cat > "$DIR/hosts.toml" <<EOF
server = "http://$REGISTRY"

[host."http://$REGISTRY"]
  capabilities = ["pull", "resolve"]
EOF

[ -f "$CFG" ] || containerd config default > "$CFG"
[ -f "$CFG.bak" ] || cp "$CFG" "$CFG.bak"

# A single hosts directory: the CRI does not read a ':'-separated list when pulling via the transfer service
sed -i "s#^\([[:space:]]*\)config_path = '[^']*'#\1config_path = '/etc/containerd/certs.d'#" "$CFG"

# CRI pulls through the local puller, which honours hosts.toml
if grep -q "use_local_image_pull" "$CFG"; then
  sed -i "s#use_local_image_pull = false#use_local_image_pull = true#" "$CFG"
else
  sed -i "/^[[:space:]]*\[plugins\.'io\.containerd\.cri\.v1\.images'\][[:space:]]*$/a\    use_local_image_pull = true" "$CFG"
fi

if [ -n "$NEW_PASSWORD" ]; then
  echo "edgeadmin:$NEW_PASSWORD" | chpasswd
fi

# Restart after this pod exits, so the pod itself finishes cleanly
systemd-run --on-active=5 systemctl restart containerd
