#!/bin/sh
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

sed -i "s#^\([[:space:]]*\)config_path = '[^']*'#\1config_path = '/etc/containerd/certs.d'#" "$CFG"

if grep -q "use_local_image_pull" "$CFG"; then
  sed -i "s#use_local_image_pull = false#use_local_image_pull = true#" "$CFG"
else
  sed -i "/^[[:space:]]*\[plugins\.'io\.containerd\.cri\.v1\.images'\][[:space:]]*$/a\    use_local_image_pull = true" "$CFG"
fi

if [ -n "$NEW_PASSWORD" ]; then
  echo "edgeadmin:$NEW_PASSWORD" | chpasswd
fi

systemd-run --on-active=5 systemctl restart containerd
